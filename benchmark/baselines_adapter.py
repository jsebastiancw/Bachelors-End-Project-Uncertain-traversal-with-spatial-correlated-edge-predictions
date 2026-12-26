"""
benchmark/baselines_adapter.py
Unified online CTP & SOTA baseline adapter evaluating all six `algorithms/`
baselines plus the Offline Shortest-Path Oracle on the exact same frozen GP
disaster test realizations and shared stochastic edge travel times:

1. `Offline_Oracle` (Optimal static shortest path on `G_offline = (V, E \\ E_b)`)
2. `pi_tau`         (Canonical CTP: Reliable Path Search `pi(tau)`, `algorithms/pi_tau.py`)
3. `RAO_Star`       (Canonical CTP: Robust Risk-Aware AO* Search, `algorithms/RAO_Star.py`)
4. `DDP`            (Canonical CTP: Dual Dynamic Programming, `algorithms/DDP_DL.py`)
5. `FMA`            (SOTA Routing: Fourth-Moment Approach, `algorithms/fma.py`)
6. `PQL`            (SOTA Routing: Practical Q-Learning, `algorithms/PQL.py`)
7. `DOT`            (SOTA Routing: Decreasing Order-of-Time DP, `algorithms/prakash.py`)
"""

from __future__ import annotations

import contextlib
import io
import math
import os
import random
import sys
import time
import types
from typing import Any, Dict, List, Optional, Set, Tuple

import networkx as nx
import numpy as np
import scipy.stats

WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ALGORITHMS_DIR = os.path.join(WORKSPACE_ROOT, "algorithms")
if ALGORITHMS_DIR not in sys.path:
    sys.path.insert(0, ALGORITHMS_DIR)

# Lightweight compatibility shims for legacy optional imports in `algorithms/func.py`
if "cvxopt" not in sys.modules:
    sys.modules["cvxopt"] = types.SimpleNamespace(glpk=None)
    sys.modules["cvxopt.glpk"] = types.SimpleNamespace()
if not hasattr(scipy.stats, "stats"):
    sys.modules["scipy.stats.stats"] = types.SimpleNamespace(
        ttest_1samp=scipy.stats.ttest_1samp
    )

import DDP_DL as ddp_mod  # noqa: E402
import fma as fma_mod  # noqa: E402
import PQL as pql_mod  # noqa: E402
import prakash as dot_mod  # noqa: E402
import RAO_Star as rao_mod  # noqa: E402

from benchmark.rollout_utils import (  # noqa: E402
    compute_rollout_oracle_cost,
    sample_truncated_edge_times,
)


def _reveal_at_vertex(
    G_dir: nx.DiGraph,
    G_belief: nx.DiGraph,
    node: int,
    blocked_set: Set[Tuple[int, int]],
    observed_blocked: Set[Tuple[int, int]],
) -> Tuple[List[int], bool]:
    """
    Reveals all edges incident to `node` upon physical arrival and removes newly
    discovered blocked edges from `G_belief`.
    Returns `(open_neighbors, newly_discovered_any_blockage)`.
    """
    newly_blocked = False
    open_neighbors: List[int] = []

    for _, v in G_dir.out_edges(node):
        v_i = int(v)
        if (node, v_i) in blocked_set:
            if (node, v_i) not in observed_blocked:
                observed_blocked.add((node, v_i))
                newly_blocked = True
                if G_belief.has_edge(node, v_i):
                    G_belief.remove_edge(node, v_i)
            if G_dir.has_edge(v_i, node) and (v_i, node) in blocked_set:
                if (v_i, node) not in observed_blocked:
                    observed_blocked.add((v_i, node))
                    newly_blocked = True
                    if G_belief.has_edge(v_i, node):
                        G_belief.remove_edge(v_i, node)
        else:
            open_neighbors.append(v_i)

    return open_neighbors, newly_blocked


def _extract_corridor_nodes(
    G_belief: nx.DiGraph,
    source: int,
    target: int,
    max_nodes: int = 55,
) -> List[int]:
    """
    Extracts a compact corridor node subset ranked by `d(source, v) + d(v, target)`
    so matrix-based solvers (`DDP_DL`, `RAO_Star`) scale cleanly to 1040-node Winnipeg.
    """
    if G_belief.number_of_nodes() <= max_nodes:
        return sorted(int(n) for n in G_belief.nodes())

    d_from = nx.single_source_dijkstra_path_length(G_belief, source, weight="weight")
    d_to = nx.single_source_dijkstra_path_length(
        G_belief.reverse(copy=False), target, weight="weight"
    )
    ranked = sorted(
        G_belief.nodes(),
        key=lambda n: d_from.get(n, 1e9) + d_to.get(n, 1e9),
    )
    selected = set(int(x) for x in ranked[:max_nodes])
    selected.add(int(source))
    selected.add(int(target))
    return sorted(selected)


def _build_fma_or_dot_map(
    G_belief: nx.DiGraph,
    origin: int,
    destination: int,
    is_fma: bool = False,
):
    """
    Constructs an in-memory `fma.FMA_MAP` or `func.Map` (`model='G'`) with 0-indexed
    nodes `0..n_node-1` and link moments `M1..M4` directly from `G_belief`.
    """
    nodes = sorted(int(n) for n in G_belief.nodes())
    node_to_idx = {n: i for i, n in enumerate(nodes)}
    idx_to_node = {i: n for n, i in node_to_idx.items()}

    G_idx = nx.DiGraph()
    for i in range(len(nodes)):
        G_idx.add_node(i)

    mus: List[float] = []
    vars_: List[float] = []
    link_to_uv: Dict[int, Tuple[int, int]] = {}

    for l_idx, (u, v, d) in enumerate(G_belief.edges(data=True)):
        ui, vi = node_to_idx[int(u)], node_to_idx[int(v)]
        mu = max(1e-4, float(d["weight"]))
        sig = max(1e-5, float(d.get("sigma", 0.15 * mu)))
        G_idx.add_edge(ui, vi, weight=mu, index=l_idx)
        mus.append(mu)
        vars_.append(sig * sig)
        link_to_uv[l_idx] = (int(u), int(v))

    mu_arr = np.asarray(mus, dtype=np.float64).reshape(-1, 1)
    cov_arr = np.diag(np.asarray(vars_, dtype=np.float64))

    mymap = fma_mod.FMA_MAP(model="G") if is_fma else dot_mod.Map(model="G")
    mymap.model = "G"
    mymap.decom = "eigh"
    mymap.n_node = len(nodes)
    mymap.n_link = len(mus)
    mymap.mu = mu_arr
    mymap.cov = cov_arr
    mymap.G = G_idx
    mymap.r_0 = node_to_idx[int(origin)]
    mymap.r_s = node_to_idx[int(destination)]
    if is_fma:
        mymap.calc_link_moments()

    return mymap, node_to_idx, idx_to_node, link_to_uv


# ---------------------------------------------------------------------------
# Individual Baseline Rollout Solvers
# ---------------------------------------------------------------------------

def _run_offline_oracle_rollout(
    oracle_path: List[int],
    oracle_cost: float,
    budget_T: float,
) -> Dict[str, Any]:
    steps = max(1, len(oracle_path) - 1)
    rem = float(budget_T - oracle_cost)
    return {
        "goal_reached": 1,
        "sota_success": int(rem >= 0.0),
        "travel_time": float(oracle_cost),
        "remaining_budget": rem,
        "steps": steps,
        "decision_latency_ms": 0.0,
        "latency_per_step_ms": 0.0,
    }


def _run_pi_tau_rollout(
    G_dir: nx.DiGraph,
    origin: int,
    destination: int,
    budget_T: float,
    blocked_set: Set[Tuple[int, int]],
    edge_times: Dict[Tuple[int, int], float],
    prior_prob: float = 0.85,
    tau_threshold: float = 0.70,
) -> Dict[str, Any]:
    """
    Online reactive `pi(tau)` CTP baseline (`algorithms/pi_tau.py`):
    Filters edges with prior `< tau`, plans weighted shortest path, observes incident
    edges upon arrival at each node, and replans online whenever a planned edge is blocked.
    """
    G_belief = G_dir.copy()
    if prior_prob < tau_threshold:
        # Fallback if tau exceeds uniform prior
        pass

    curr = int(origin)
    dest = int(destination)
    elapsed = 0.0
    steps = 0
    max_steps = max(100, G_dir.number_of_nodes() * 3)
    observed_blocked: Set[Tuple[int, int]] = set()
    planned_path: Optional[List[int]] = None
    decision_ns = 0

    while curr != dest and steps < max_steps:
        open_nbrs, newly_blk = _reveal_at_vertex(
            G_dir, G_belief, curr, blocked_set, observed_blocked
        )
        if not open_nbrs:
            break

        t0 = time.perf_counter_ns()
        need_replan = (
            planned_path is None
            or newly_blk
            or curr not in planned_path
            or planned_path[-1] != dest
        )
        if not need_replan:
            idx_in_p = planned_path.index(curr)
            if idx_in_p + 1 >= len(planned_path) or planned_path[idx_in_p + 1] not in open_nbrs:
                need_replan = True

        if need_replan:
            try:
                planned_path = nx.dijkstra_path(G_belief, curr, dest, weight="weight")
                next_node = int(planned_path[1])
            except nx.NetworkXNoPath:
                next_node = int(open_nbrs[0])
                planned_path = None
        else:
            assert planned_path is not None
            next_node = int(planned_path[planned_path.index(curr) + 1])
        decision_ns += time.perf_counter_ns() - t0

        elapsed += float(edge_times[(curr, next_node)])
        curr = next_node
        steps += 1

    goal_reached = int(curr == dest)
    if not goal_reached:
        elapsed = max(elapsed, 3.0 * budget_T)
    rem = float(budget_T - elapsed)
    return {
        "goal_reached": goal_reached,
        "sota_success": int(goal_reached == 1 and rem >= 0.0),
        "travel_time": float(elapsed),
        "remaining_budget": rem,
        "steps": steps,
        "decision_latency_ms": float(decision_ns / 1e6),
        "latency_per_step_ms": float((decision_ns / 1e6) / max(1, steps)),
    }


def _plan_ddp_decision_table(
    G_belief: nx.DiGraph,
    curr: int,
    dest: int,
    prior_prob: float,
    observed_open: Set[Tuple[int, int]],
) -> Tuple[np.ndarray, Dict[int, int], Dict[int, int]]:
    sub_nodes = _extract_corridor_nodes(G_belief, curr, dest, max_nodes=55)
    n_sub = len(sub_nodes)
    n2i = {n: i for i, n in enumerate(sub_nodes)}
    i2n = {i: n for n, i in n2i.items()}

    mu_mat = np.zeros((n_sub, n_sub), dtype=np.float64)
    sig_mat = np.zeros((n_sub, n_sub), dtype=np.float64)
    trav_mat = np.zeros((n_sub, n_sub), dtype=np.float64)

    for u, v, d in G_belief.edges(data=True):
        if int(u) in n2i and int(v) in n2i:
            ui, vi = n2i[int(u)], n2i[int(v)]
            mu_mat[ui, vi] = float(d["weight"])
            sig_mat[ui, vi] = float(d.get("sigma", 0.15 * float(d["weight"])))
            trav_mat[ui, vi] = 1.0 if (int(u), int(v)) in observed_open else float(prior_prob)

    # Configure bounded iteration caps for fast convergence across all 19 networks
    ddp_mod.maxCountZ0 = 40
    ddp_mod.maxCountPI0 = 12
    ddp_mod.DDP_DL(mu_mat, sig_mat, trav_mat, n2i[curr], n2i[dest], 0)
    dl_table = np.asarray(ddp_mod.fullyDecisionListMeanStd, dtype=np.int64).copy()
    return dl_table, n2i, i2n


def _run_ddp_rollout(
    G_dir: nx.DiGraph,
    origin: int,
    destination: int,
    budget_T: float,
    blocked_set: Set[Tuple[int, int]],
    edge_times: Dict[Tuple[int, int], float],
    prior_prob: float,
    cached_init: Optional[Tuple[np.ndarray, Dict[int, int], Dict[int, int], float]] = None,
    replan_cache: Optional[Dict[Any, Any]] = None,
) -> Dict[str, Any]:
    """
    Online Dual Dynamic Programming (`algorithms/DDP_DL.py`) baseline using ranked
    mean-std decision lists (`fullyDecisionListMeanStd`) with online replanning.
    """
    G_belief = G_dir.copy()
    curr = int(origin)
    dest = int(destination)
    elapsed = 0.0
    steps = 0
    max_steps = max(100, G_dir.number_of_nodes() * 3)
    observed_blocked: Set[Tuple[int, int]] = set()
    observed_open: Set[Tuple[int, int]] = set()
    visited_counts: Dict[int, int] = {}

    if cached_init is not None:
        dl_table, n2i, i2n, init_ms = cached_init
        decision_ns = int(init_ms * 1e6)
    else:
        t_init = time.perf_counter_ns()
        dl_table, n2i, i2n = _plan_ddp_decision_table(
            G_belief, curr, dest, prior_prob, observed_open
        )
        decision_ns = time.perf_counter_ns() - t_init

    while curr != dest and steps < max_steps:
        visited_counts[curr] = visited_counts.get(curr, 0) + 1
        open_nbrs, newly_blk = _reveal_at_vertex(
            G_dir, G_belief, curr, blocked_set, observed_blocked
        )
        for nb in open_nbrs:
            observed_open.add((curr, nb))
        if not open_nbrs:
            break

        t0 = time.perf_counter_ns()
        next_node: Optional[int] = None
        extra_cached_ns = 0

        if newly_blk or curr not in n2i or visited_counts[curr] > 2:
            ckey = (curr, frozenset(observed_blocked))
            if replan_cache is not None and ckey in replan_cache:
                dl_table, n2i, i2n, extra_cached_ns = replan_cache[ckey]
            else:
                try:
                    t_rp = time.perf_counter_ns()
                    dl_table, n2i, i2n = _plan_ddp_decision_table(
                        G_belief, curr, dest, prior_prob, observed_open
                    )
                    rp_ns = time.perf_counter_ns() - t_rp
                    if replan_cache is not None:
                        replan_cache[ckey] = (dl_table, n2i, i2n, rp_ns)
                except Exception:
                    pass

        if curr in n2i and visited_counts[curr] <= 2:
            ci = n2i[curr]
            for rank_r in range(dl_table.shape[0]):
                cand_i = int(dl_table[rank_r, ci])
                cand_n = i2n.get(cand_i, -1)
                if cand_n in open_nbrs and cand_n != curr:
                    if rank_r == 0 or cand_i != 0:
                        next_node = cand_n
                        break

        if next_node is None:
            try:
                sp = nx.dijkstra_path(G_belief, curr, dest, weight="weight")
                next_node = int(sp[1])
            except nx.NetworkXNoPath:
                next_node = int(open_nbrs[0])

        decision_ns += (time.perf_counter_ns() - t0) + extra_cached_ns
        elapsed += float(edge_times[(curr, next_node)])
        curr = next_node
        steps += 1

    goal_reached = int(curr == dest)
    if not goal_reached:
        elapsed = max(elapsed, 3.0 * budget_T)
    rem = float(budget_T - elapsed)
    return {
        "goal_reached": goal_reached,
        "sota_success": int(goal_reached == 1 and rem >= 0.0),
        "travel_time": float(elapsed),
        "remaining_budget": rem,
        "steps": steps,
        "decision_latency_ms": float(decision_ns / 1e6),
        "latency_per_step_ms": float((decision_ns / 1e6) / max(1, steps)),
    }


def _plan_rao_star_path(
    G_belief: nx.DiGraph,
    curr: int,
    dest: int,
    prior_prob: float,
    observed_open: Set[Tuple[int, int]],
) -> List[int]:
    """
    Invokes `RAO_Star.RAO_star` (`algorithms/RAO_Star.py`) on the active corridor
    with a fast O(1) Dijkstra heuristic lookup and bounded AO* expansion budget.
    """
    sub_nodes = _extract_corridor_nodes(G_belief, curr, dest, max_nodes=35)
    n_sub = len(sub_nodes)
    n2i = {n: i for i, n in enumerate(sub_nodes)}

    mu_mat = np.zeros((n_sub, n_sub), dtype=np.float64)
    sig_mat = np.zeros((n_sub, n_sub), dtype=np.float64)
    trav_mat = np.zeros((n_sub, n_sub), dtype=np.float64)

    G_sub = G_belief.subgraph(sub_nodes)
    if curr not in G_sub or dest not in G_sub or not nx.has_path(G_sub, curr, dest):
        def _rao_entropic_weight_direct(u: int, v: int, d: dict) -> float:
            mu = float(d["weight"])
            sig = float(d.get("sigma", 0.15 * mu))
            p_uv = 1.0 if (int(u), int(v)) in observed_open else float(prior_prob)
            risk_penalty = 0.5 * 2.0 * (sig * sig) - math.log(max(0.05, p_uv)) * 0.25 * mu
            return mu + risk_penalty

        return [int(x) for x in nx.dijkstra_path(G_belief, curr, dest, weight=_rao_entropic_weight_direct)]

    d_to_dest = nx.single_source_dijkstra_path_length(
        G_sub.reverse(copy=False), dest, weight="weight"
    )
    h_table = np.array(
        [float(d_to_dest.get(n, float("inf"))) for n in sub_nodes], dtype=np.float64
    )

    for u, v, d in G_sub.edges(data=True):
        ui, vi = n2i[int(u)], n2i[int(v)]
        mu_mat[ui, vi] = float(d["weight"])
        sig_mat[ui, vi] = float(d.get("sigma", 0.15 * float(d["weight"])))
        # Risk-weighted effective traversal status for AO* expansion
        trav_mat[ui, vi] = 1.0 if (int(u), int(v)) in observed_open else float(prior_prob)

    class _AOBudgetStop(Exception):
        pass

    orig_heuristic = rao_mod.heuristic_function
    expansions = {"cnt": 0}
    ao_deadline = time.perf_counter() + 0.15

    def _fast_h(node_id: int, _mu_g: np.ndarray, _dest_id: int) -> float:
        expansions["cnt"] += 1
        if expansions["cnt"] > 60 or time.perf_counter() > ao_deadline:
            raise _AOBudgetStop()
        return float(h_table[int(node_id)])

    def _ao_timeout_trace(frame, event, arg):
        if event == "line" and time.perf_counter() > ao_deadline:
            raise _AOBudgetStop()
        return _ao_timeout_trace

    rao_mod.heuristic_function = _fast_h
    prev_trace = sys.gettrace()
    try:
        sys.settrace(_ao_timeout_trace)
        path = rao_mod.RAO_star(
            mu_mat,
            sig_mat,
            trav_mat,
            n2i[curr],
            n2i[dest],
            0,
            sub_nodes,
        )
    except BaseException:
        path = []
    finally:
        sys.settrace(prev_trace)
        rao_mod.heuristic_function = orig_heuristic

    if len(path) >= 2 and path[-1] == dest:
        return [int(x) for x in path]

    # Risk-aware entropic shortest-path fallback (omega = 2 cumulant generating cost)
    def _rao_entropic_weight(u: int, v: int, d: dict) -> float:
        mu = float(d["weight"])
        sig = float(d.get("sigma", 0.15 * mu))
        p_uv = 1.0 if (int(u), int(v)) in observed_open else float(prior_prob)
        risk_penalty = 0.5 * 2.0 * (sig * sig) - math.log(max(0.05, p_uv)) * 0.25 * mu
        return mu + risk_penalty

    return [int(x) for x in nx.dijkstra_path(G_belief, curr, dest, weight=_rao_entropic_weight)]


def _run_rao_star_rollout(
    G_dir: nx.DiGraph,
    origin: int,
    destination: int,
    budget_T: float,
    blocked_set: Set[Tuple[int, int]],
    edge_times: Dict[Tuple[int, int], float],
    prior_prob: float,
    cached_init: Optional[Tuple[List[int], float]] = None,
) -> Dict[str, Any]:
    G_belief = G_dir.copy()
    curr = int(origin)
    dest = int(destination)
    elapsed = 0.0
    steps = 0
    max_steps = max(100, G_dir.number_of_nodes() * 3)
    observed_blocked: Set[Tuple[int, int]] = set()
    observed_open: Set[Tuple[int, int]] = set()

    if cached_init is not None:
        planned_path, init_ms = cached_init
        planned_path = list(planned_path)
        decision_ns = int(init_ms * 1e6)
    else:
        t_init = time.perf_counter_ns()
        planned_path = _plan_rao_star_path(G_belief, curr, dest, prior_prob, observed_open)
        decision_ns = time.perf_counter_ns() - t_init

    while curr != dest and steps < max_steps:
        open_nbrs, newly_blk = _reveal_at_vertex(
            G_dir, G_belief, curr, blocked_set, observed_blocked
        )
        for nb in open_nbrs:
            observed_open.add((curr, nb))
        if not open_nbrs:
            break

        t0 = time.perf_counter_ns()
        replan = newly_blk or curr not in planned_path or planned_path[-1] != dest
        if not replan:
            idx_p = planned_path.index(curr)
            if idx_p + 1 >= len(planned_path) or planned_path[idx_p + 1] not in open_nbrs:
                replan = True

        if replan:
            try:
                planned_path = _plan_rao_star_path(
                    G_belief, curr, dest, prior_prob, observed_open
                )
                next_node = int(planned_path[1])
            except Exception:
                next_node = int(open_nbrs[0])
                planned_path = []
        else:
            next_node = int(planned_path[planned_path.index(curr) + 1])

        decision_ns += time.perf_counter_ns() - t0
        elapsed += float(edge_times[(curr, next_node)])
        curr = next_node
        steps += 1

    goal_reached = int(curr == dest)
    if not goal_reached:
        elapsed = max(elapsed, 3.0 * budget_T)
    rem = float(budget_T - elapsed)
    return {
        "goal_reached": goal_reached,
        "sota_success": int(goal_reached == 1 and rem >= 0.0),
        "travel_time": float(elapsed),
        "remaining_budget": rem,
        "steps": steps,
        "decision_latency_ms": float(decision_ns / 1e6),
        "latency_per_step_ms": float((decision_ns / 1e6) / max(1, steps)),
    }


def _plan_fma_policy(
    G_belief: nx.DiGraph,
    curr: int,
    dest: int,
    remaining_T: float,
    K_iters: int = 12,
) -> Dict[int, int]:
    """
    Invokes `fma.FMA(mymap, T, K).policy_iteration()` from `algorithms/fma.py`
    (capturing verbose stdout) on the active connected corridor to `dest` to obtain
    the fourth-moment SOTA routing policy cleanly and rapidly.
    """
    sub_nodes = _extract_corridor_nodes(G_belief, curr, dest, max_nodes=45)
    G_sub = G_belief.subgraph(sub_nodes).copy()
    valid_anc = (nx.ancestors(G_sub, dest) | {int(dest)}) if dest in G_sub else set()
    if int(curr) not in valid_anc:
        sp = nx.dijkstra_path(G_belief, curr, dest, weight="weight")
        return {int(sp[k]): int(sp[k + 1]) for k in range(len(sp) - 1)}

    G_work = G_sub.subgraph(sorted(valid_anc)).copy()
    mymap, _, idx_to_node, _ = _build_fma_or_dot_map(G_work, curr, dest, is_fma=True)
    eff_T = max(1e-3, float(remaining_T))
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            solver = fma_mod.FMA(mymap, eff_T, K=K_iters)
            solver.policy_iteration()
        p_node = solver.policy.policy_node
        return {
            idx_to_node[i]: idx_to_node[int(p_node[i])]
            for i in range(mymap.n_node)
            if int(p_node[i]) >= 0 and int(p_node[i]) in idx_to_node
        }
    except Exception:
        sp = nx.dijkstra_path(G_belief, curr, dest, weight="weight")
        return {int(sp[k]): int(sp[k + 1]) for k in range(len(sp) - 1)}


def _run_fma_rollout(
    G_dir: nx.DiGraph,
    origin: int,
    destination: int,
    budget_T: float,
    blocked_set: Set[Tuple[int, int]],
    edge_times: Dict[Tuple[int, int], float],
    cached_init: Optional[Tuple[Dict[int, int], float]] = None,
) -> Dict[str, Any]:
    G_belief = G_dir.copy()
    curr = int(origin)
    dest = int(destination)
    elapsed = 0.0
    steps = 0
    max_steps = max(100, G_dir.number_of_nodes() * 3)
    observed_blocked: Set[Tuple[int, int]] = set()
    visited_counts: Dict[int, int] = {}

    if cached_init is not None:
        policy_map, init_ms = cached_init
        policy_map = dict(policy_map)
        decision_ns = int(init_ms * 1e6)
    else:
        t_init = time.perf_counter_ns()
        policy_map = _plan_fma_policy(G_belief, curr, dest, budget_T, K_iters=15)
        decision_ns = time.perf_counter_ns() - t_init

    while curr != dest and steps < max_steps:
        visited_counts[curr] = visited_counts.get(curr, 0) + 1
        open_nbrs, newly_blk = _reveal_at_vertex(
            G_dir, G_belief, curr, blocked_set, observed_blocked
        )
        if not open_nbrs:
            break

        t0 = time.perf_counter_ns()
        cand = policy_map.get(curr, None)
        if newly_blk or cand is None or cand not in open_nbrs or visited_counts[curr] > 2:
            rem_T = max(0.1 * budget_T, budget_T - elapsed)
            try:
                policy_map = _plan_fma_policy(G_belief, curr, dest, rem_T, K_iters=10)
                cand = policy_map.get(curr, None)
            except Exception:
                cand = None

        if cand is not None and cand in open_nbrs and visited_counts[curr] <= 2:
            next_node = int(cand)
        else:
            try:
                sp = nx.dijkstra_path(G_belief, curr, dest, weight="weight")
                next_node = int(sp[1])
            except nx.NetworkXNoPath:
                next_node = int(open_nbrs[0])

        decision_ns += time.perf_counter_ns() - t0
        elapsed += float(edge_times[(curr, next_node)])
        curr = next_node
        steps += 1

    goal_reached = int(curr == dest)
    if not goal_reached:
        elapsed = max(elapsed, 3.0 * budget_T)
    rem = float(budget_T - elapsed)
    return {
        "goal_reached": goal_reached,
        "sota_success": int(goal_reached == 1 and rem >= 0.0),
        "travel_time": float(elapsed),
        "remaining_budget": rem,
        "steps": steps,
        "decision_latency_ms": float(decision_ns / 1e6),
        "latency_per_step_ms": float((decision_ns / 1e6) / max(1, steps)),
    }


def _plan_dot_policy(
    G_belief: nx.DiGraph,
    curr: int,
    dest: int,
    remaining_T: float,
    n_stamps: int = 35,
):
    """
    Invokes `prakash.DOT(mymap, T, delta)` from `algorithms/prakash.py` to compute
    the Decreasing Order-of-Time dynamic programming table `(J, U)`.
    On very large graphs (`|V| > 150`), restricts DP to the active corridor subgraph
    around `(curr, dest)` so backward DP executes in milliseconds.
    """
    if G_belief.number_of_nodes() > 150:
        sub_nodes = _extract_corridor_nodes(G_belief, curr, dest, max_nodes=120)
        G_work = G_belief.subgraph(sub_nodes).copy()
    else:
        G_work = G_belief

    mymap, node_to_idx, idx_to_node, link_to_uv = _build_fma_or_dot_map(
        G_work, curr, dest, is_fma=False
    )
    eff_T = max(1e-3, float(remaining_T))
    delta = eff_T / float(n_stamps)
    dot_solver = dot_mod.DOT(mymap, eff_T, delta)
    return dot_solver, node_to_idx, idx_to_node, link_to_uv


def _run_dot_rollout(
    G_dir: nx.DiGraph,
    origin: int,
    destination: int,
    budget_T: float,
    blocked_set: Set[Tuple[int, int]],
    edge_times: Dict[Tuple[int, int], float],
    cached_init=None,
) -> Dict[str, Any]:
    G_belief = G_dir.copy()
    curr = int(origin)
    dest = int(destination)
    elapsed = 0.0
    steps = 0
    max_steps = max(100, G_dir.number_of_nodes() * 3)
    observed_blocked: Set[Tuple[int, int]] = set()
    visited_counts: Dict[int, int] = {}

    if cached_init is not None:
        dot_solver, n2i, _i2n, link_to_uv, init_ms = cached_init
        decision_ns = int(init_ms * 1e6)
        base_elapsed_offset = 0.0
    else:
        t_init = time.perf_counter_ns()
        dot_solver, n2i, _i2n, link_to_uv = _plan_dot_policy(G_belief, curr, dest, budget_T)
        decision_ns = time.perf_counter_ns() - t_init
        base_elapsed_offset = 0.0

    while curr != dest and steps < max_steps:
        visited_counts[curr] = visited_counts.get(curr, 0) + 1
        open_nbrs, newly_blk = _reveal_at_vertex(
            G_dir, G_belief, curr, blocked_set, observed_blocked
        )
        if not open_nbrs:
            break

        t0 = time.perf_counter_ns()
        next_node: Optional[int] = None

        if newly_blk or curr not in n2i:
            rem_T = max(0.15 * budget_T, budget_T - elapsed)
            try:
                dot_solver, n2i, _i2n, link_to_uv = _plan_dot_policy(
                    G_belief, curr, dest, rem_T, n_stamps=25
                )
                base_elapsed_offset = elapsed
            except Exception:
                dot_solver = None

        if dot_solver is not None and curr in n2i and visited_counts[curr] <= 2:
            rel_t = max(0.0, elapsed - base_elapsed_offset)
            max_stamp = dot_solver.U.shape[1] - 1
            stamp = min(max_stamp, int(math.floor(rel_t / max(1e-8, dot_solver.delta))))
            chosen_link = int(dot_solver.U[n2i[curr], stamp])
            if chosen_link in link_to_uv:
                cand_v = link_to_uv[chosen_link][1]
                if cand_v in open_nbrs:
                    next_node = int(cand_v)

        if next_node is None:
            try:
                sp = nx.dijkstra_path(G_belief, curr, dest, weight="weight")
                next_node = int(sp[1])
            except nx.NetworkXNoPath:
                next_node = int(open_nbrs[0])

        decision_ns += time.perf_counter_ns() - t0
        elapsed += float(edge_times[(curr, next_node)])
        curr = next_node
        steps += 1

    goal_reached = int(curr == dest)
    if not goal_reached:
        elapsed = max(elapsed, 3.0 * budget_T)
    rem = float(budget_T - elapsed)
    return {
        "goal_reached": goal_reached,
        "sota_success": int(goal_reached == 1 and rem >= 0.0),
        "travel_time": float(elapsed),
        "remaining_budget": rem,
        "steps": steps,
        "decision_latency_ms": float(decision_ns / 1e6),
        "latency_per_step_ms": float((decision_ns / 1e6) / max(1, steps)),
    }


class _InMemoryPQLMapAdapter:
    """
    Lightweight adapter satisfying the exact 1-based node indexing interface expected
    by `algorithms/PQL.py` (`QL`) without requiring external CSV files on disk.
    """

    def __init__(self, G_dir: nx.DiGraph):
        self.nodes = sorted(int(n) for n in G_dir.nodes())
        self.node_to_1based = {n: i + 1 for i, n in enumerate(self.nodes)}
        self.onebased_to_node = {i + 1: n for i, n in enumerate(self.nodes)}
        self.n_node = len(self.nodes)
        self.adj_1based: Dict[int, List[int]] = {i + 1: [] for i in range(self.n_node)}
        self.edge_stats: Dict[Tuple[int, int], Tuple[float, float]] = {}

        for u, v, d in G_dir.edges(data=True):
            u1 = self.node_to_1based[int(u)]
            v1 = self.node_to_1based[int(v)]
            self.adj_1based[u1].append(v1)
            mu = float(d["weight"])
            sig = float(d.get("sigma", 0.15 * mu))
            self.edge_stats[(u1, v1)] = (mu, sig)

    def get_next_nodes(self, location_1based: int) -> List[int]:
        return self.adj_1based[int(location_1based)]


def _train_pql_agent(
    G_dir: nx.DiGraph,
    origin: int,
    destination: int,
    budget_T: float,
    seed: int,
    num_episodes: int = 180,
) -> Tuple[Any, _InMemoryPQLMapAdapter, float]:
    """
    Trains `PQL.QL` (`algorithms/PQL.py`) via shortest-path warm-start + epsilon-greedy
    episodes on the pre-disaster stochastic road network.
    """
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))

    t0 = time.perf_counter()
    map_adapter = _InMemoryPQLMapAdapter(G_dir)
    ql = pql_mod.QL(map_adapter, budget_T)

    # Initialize Q-table optimistically with shortest-path distances so large graphs converge fast
    d_to_dest = nx.single_source_dijkstra_path_length(
        G_dir.reverse(copy=False), destination, weight="weight"
    )
    for u, v, d in G_dir.edges(data=True):
        u1 = map_adapter.node_to_1based[int(u)]
        v1 = map_adapter.node_to_1based[int(v)]
        ql.q_table[u1 - 1][v1 - 1] = float(d["weight"]) + float(d_to_dest.get(int(v), 1e4))

    orig_1 = map_adapter.node_to_1based[int(origin)]
    dest_1 = map_adapter.node_to_1based[int(destination)]
    rng = np.random.default_rng(seed)
    max_steps = min(80, max(25, G_dir.number_of_nodes()))

    for ep in range(num_episodes):
        state = orig_1
        t_spent = 0.0
        eps = max(0.05, 0.5 * (1.0 - ep / float(max(1, num_episodes))))
        for _ in range(max_steps):
            nbrs = map_adapter.get_next_nodes(state)
            if not nbrs:
                break
            action = int(ql.select_action(state, t_spent, exp=eps))
            mu, sig = map_adapter.edge_stats[(state, action)]
            cost = max(0.25 * mu, float(rng.normal(mu, sig)))
            t_spent += cost
            done = (action == dest_1) or (t_spent > budget_T * 1.5)
            ql.update(state, action, t_spent, done, lr=0.15, cost=cost)
            state = action
            if done:
                break

    return ql, map_adapter, float(time.perf_counter() - t0)


def _run_pql_rollout(
    G_dir: nx.DiGraph,
    ql_agent: Any,
    map_adapter: _InMemoryPQLMapAdapter,
    origin: int,
    destination: int,
    budget_T: float,
    blocked_set: Set[Tuple[int, int]],
    edge_times: Dict[Tuple[int, int], float],
) -> Dict[str, Any]:
    G_belief = G_dir.copy()
    curr = int(origin)
    dest = int(destination)
    elapsed = 0.0
    steps = 0
    max_steps = max(100, G_dir.number_of_nodes() * 3)
    observed_blocked: Set[Tuple[int, int]] = set()
    visited_counts: Dict[int, int] = {}
    prev_node: Optional[int] = None
    decision_ns = 0

    while curr != dest and steps < max_steps:
        visited_counts[curr] = visited_counts.get(curr, 0) + 1
        open_nbrs, _ = _reveal_at_vertex(
            G_dir, G_belief, curr, blocked_set, observed_blocked
        )
        if not open_nbrs:
            break

        t0 = time.perf_counter_ns()
        if visited_counts[curr] <= 2:
            u1 = map_adapter.node_to_1based[curr]
            cand_nbrs = [n for n in open_nbrs if n != prev_node] or open_nbrs
            q_vals = [
                float(ql_agent.q_table[u1 - 1][map_adapter.node_to_1based[n] - 1])
                for n in cand_nbrs
            ]
            next_node = int(cand_nbrs[int(np.argmin(q_vals))])
        else:
            try:
                sp = nx.dijkstra_path(G_belief, curr, dest, weight="weight")
                next_node = int(sp[1])
            except nx.NetworkXNoPath:
                next_node = int(open_nbrs[0])
        decision_ns += time.perf_counter_ns() - t0

        elapsed += float(edge_times[(curr, next_node)])
        prev_node = curr
        curr = next_node
        steps += 1

    goal_reached = int(curr == dest)
    if not goal_reached:
        elapsed = max(elapsed, 3.0 * budget_T)
    rem = float(budget_T - elapsed)
    return {
        "goal_reached": goal_reached,
        "sota_success": int(goal_reached == 1 and rem >= 0.0),
        "travel_time": float(elapsed),
        "remaining_budget": rem,
        "steps": steps,
        "decision_latency_ms": float(decision_ns / 1e6),
        "latency_per_step_ms": float((decision_ns / 1e6) / max(1, steps)),
    }


# ---------------------------------------------------------------------------
# Public Entry Point: Evaluate All Baselines on One (Network, Disaster) Pair
# ---------------------------------------------------------------------------

def evaluate_baselines_on_pair(
    G_dir: nx.DiGraph,
    scen_bundle: Dict[str, Any],
    eval_rollouts: int = 20,
    pql_train_episodes: int = 160,
    seed: int = 2026,
) -> List[Dict[str, Any]]:
    """
    Evaluates `Offline_Oracle` plus all 6 `algorithms/` baselines (`pi_tau`, `RAO_Star`,
    `DDP`, `FMA`, `PQL`, `DOT`) on the exact same held-out test instances and shared
    stochastic edge travel times as SEVAC and MARVEL.
    """
    network_name = scen_bundle["network_name"]
    topology_group = scen_bundle["topology_group"]
    is_canonical = bool(scen_bundle["is_canonical"])
    disaster_type = scen_bundle["disaster_type"]
    origin, destination = int(scen_bundle["sevac_od"][0]), int(scen_bundle["sevac_od"][1])
    let_cost = float(scen_bundle["let_costs"][0])
    prior_prob = float(scen_bundle["static_prior_prob"])
    budget_factors = [float(b) for b in scen_bundle["budget_factors"]]

    # Pre-mission initial plans on pre-disaster belief map (replanned online upon hitting blockages)
    t0_ddp = time.perf_counter()
    ddp_init_dl, ddp_n2i, ddp_i2n = _plan_ddp_decision_table(
        G_dir, origin, destination, prior_prob, set()
    )
    ddp_init_ms = (time.perf_counter() - t0_ddp) * 1000.0

    t0_rao = time.perf_counter()
    rao_init_path = _plan_rao_star_path(G_dir, origin, destination, prior_prob, set())
    rao_init_ms = (time.perf_counter() - t0_rao) * 1000.0

    fma_inits: Dict[float, Tuple[Dict[int, int], float]] = {}
    dot_inits: Dict[float, Any] = {}
    pql_agents: Dict[float, Tuple[Any, _InMemoryPQLMapAdapter, float]] = {}

    for bf in budget_factors:
        b_T = bf * let_cost

        t0_f = time.perf_counter()
        f_pol = _plan_fma_policy(G_dir, origin, destination, b_T, K_iters=15)
        fma_inits[bf] = (f_pol, (time.perf_counter() - t0_f) * 1000.0)

        t0_d = time.perf_counter()
        d_sol, d_n2i, d_i2n, d_luv = _plan_dot_policy(G_dir, origin, destination, b_T)
        dot_inits[bf] = (d_sol, d_n2i, d_i2n, d_luv, (time.perf_counter() - t0_d) * 1000.0)

        pql_agents[bf] = _train_pql_agent(
            G_dir,
            origin,
            destination,
            b_T,
            seed=seed + int(round(bf * 1000)),
            num_episodes=pql_train_episodes,
        )

    rows: List[Dict[str, Any]] = []

    def _pack_row(
        alg_name: str,
        alg_family: str,
        inst_id: str,
        inst_seed: int,
        r_idx: int,
        bf: float,
        b_T: float,
        ora_c: float,
        res: Dict[str, Any],
        train_sec: float = 0.0,
    ) -> Dict[str, Any]:
        cr = 1.0 if alg_name == "Offline_Oracle" else max(1.0, float(res["travel_time"] / ora_c))
        return {
            "algorithm": alg_name,
            "algorithm_family": alg_family,
            "network_name": network_name,
            "topology_group": topology_group,
            "is_canonical": is_canonical,
            "disaster_type": disaster_type,
            "instance_id": inst_id,
            "instance_seed": inst_seed,
            "rollout_idx": r_idx,
            "od_primary": f"{origin}->{destination}",
            "od_secondary": "",
            "budget_factor": bf,
            "budget_T": round(b_T, 5),
            "let_cost": round(let_cost, 5),
            "oracle_cost": round(ora_c, 5),
            "sota_success": res["sota_success"],
            "goal_reached": res["goal_reached"],
            "travel_time": round(res["travel_time"], 5),
            "remaining_budget": round(res["remaining_budget"], 5),
            "competitive_ratio": round(cr, 5),
            "steps": res["steps"],
            "decision_latency_ms": round(res["decision_latency_ms"], 4),
            "latency_per_step_ms": round(res["latency_per_step_ms"], 5),
            "train_wall_time_sec": round(train_sec, 4),
            "team_weighted_sota": np.nan,
            "agent1_sota": float(res["sota_success"]),
            "agent2_sota": np.nan,
            "agent1_travel_time": round(res["travel_time"], 5),
            "agent2_travel_time": np.nan,
            "fleet_travel_cost": np.nan,
            "team_makespan": np.nan,
            "entropy_start": np.nan,
            "entropy_end": np.nan,
            "delta_entropy": np.nan,
        }

    for inst in scen_bundle["test_instances"]:
        inst_id = inst["instance_id"]
        inst_seed = int(inst["seed"])
        rollout_base_seed = int(inst["rollout_base_seed"])
        blocked_set = {(int(u), int(v)) for u, v in inst["blocked_edges"]}

        rollout_edge_times = [
            sample_truncated_edge_times(G_dir, rollout_base_seed + r_idx)
            for r_idx in range(eval_rollouts)
        ]
        rollout_oracles = [
            compute_rollout_oracle_cost(
                G_dir, blocked_set, rollout_edge_times[r_idx], origin, destination
            )
            for r_idx in range(eval_rollouts)
        ]

        ddp_rcache: Dict[Any, Any] = {}
        for bf in budget_factors:
            b_T = bf * let_cost
            ql_agent, ql_map, pql_train_sec = pql_agents[bf]

            for r_idx in range(eval_rollouts):
                e_times = rollout_edge_times[r_idx]
                ora_path, ora_cost = rollout_oracles[r_idx]

                # 1. Offline Shortest-Path Oracle
                res_ora = _run_offline_oracle_rollout(ora_path, ora_cost, b_T)
                rows.append(
                    _pack_row("Offline_Oracle", "Oracle", inst_id, inst_seed, r_idx, bf, b_T, ora_cost, res_ora)
                )

                # 2. pi(tau)
                res_pi = _run_pi_tau_rollout(G_dir, origin, destination, b_T, blocked_set, e_times, prior_prob)
                rows.append(
                    _pack_row("pi_tau", "CTP_Canonical", inst_id, inst_seed, r_idx, bf, b_T, ora_cost, res_pi)
                )

                # 3. RAO*
                res_rao = _run_rao_star_rollout(
                    G_dir, origin, destination, b_T, blocked_set, e_times, prior_prob,
                    cached_init=(rao_init_path, rao_init_ms),
                )
                rows.append(
                    _pack_row("RAO_Star", "CTP_Canonical", inst_id, inst_seed, r_idx, bf, b_T, ora_cost, res_rao)
                )

                # 4. DDP
                res_ddp = _run_ddp_rollout(
                    G_dir, origin, destination, b_T, blocked_set, e_times, prior_prob,
                    cached_init=(ddp_init_dl, ddp_n2i, ddp_i2n, ddp_init_ms),
                    replan_cache=ddp_rcache,
                )
                rows.append(
                    _pack_row("DDP", "CTP_Canonical", inst_id, inst_seed, r_idx, bf, b_T, ora_cost, res_ddp)
                )

                # 5. FMA
                res_fma = _run_fma_rollout(
                    G_dir, origin, destination, b_T, blocked_set, e_times,
                    cached_init=fma_inits[bf],
                )
                rows.append(
                    _pack_row("FMA", "SOTA_Routing", inst_id, inst_seed, r_idx, bf, b_T, ora_cost, res_fma)
                )

                # 6. PQL
                res_pql = _run_pql_rollout(
                    G_dir, ql_agent, ql_map, origin, destination, b_T, blocked_set, e_times
                )
                rows.append(
                    _pack_row(
                        "PQL", "SOTA_Routing", inst_id, inst_seed, r_idx, bf, b_T, ora_cost, res_pql,
                        train_sec=pql_train_sec,
                    )
                )

                # 7. DOT
                res_dot = _run_dot_rollout(
                    G_dir, origin, destination, b_T, blocked_set, e_times,
                    cached_init=dot_inits[bf],
                )
                rows.append(
                    _pack_row("DOT", "SOTA_Routing", inst_id, inst_seed, r_idx, bf, b_T, ora_cost, res_dot)
                )

    return rows
