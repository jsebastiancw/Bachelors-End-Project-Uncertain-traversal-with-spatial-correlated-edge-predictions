"""
benchmark/sevac_adapter.py
Non-intrusive adapter for training and evaluating SEVAC (`sevac/code/SEVAC/`)
with `predictor=None` (no SEAL blockage predictions) across synthetic procedural
graphs and canonical transportation networks under GP disaster regimes.

Strict non-modification guarantee:
Imports SEVAC's exact trajectory sampler, score accumulator, warm-start initializer,
and off-policy importance-sampled Variational Actor-Critic replay directly from
`sevac/code/SEVAC/` without editing any file inside `sevac/`.
"""

from __future__ import annotations

from itertools import islice
import math
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import networkx as nx
import numpy as np
import torch

WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SEVAC_CODE_DIR = os.path.join(WORKSPACE_ROOT, "sevac", "code", "SEVAC")
if SEVAC_CODE_DIR not in sys.path:
    sys.path.insert(0, SEVAC_CODE_DIR)

# Import unmodified SEVAC components directly from sevac/code/SEVAC/
from functions import _compute_tau_score, _to_device_grad, _zeros  # noqa: E402
from initialize_theta import initialize_theta  # noqa: E402
from run_pi import run_pi  # noqa: E402
from travel_simulate import travel_simulate_VAC  # noqa: E402

from benchmark.rollout_utils import (  # noqa: E402
    apply_realization_to_sevac_digraph,
    compute_rollout_oracle_cost,
    sample_truncated_edge_times,
)


def train_sevac_on_pair(
    G_dir: nx.DiGraph,
    scen_bundle: Dict[str, Any],
    checkpoint_dir: str,
    num_episodes: int = 120,
    rollouts_per_episode: int = 50,
    alpha: float = 0.01,
    device: Optional[torch.device] = None,
    seed: int = 2026,
) -> Dict[str, Any]:
    """
    Trains a standalone SEVAC policy vector `theta in R^{2m}` on a single
    `(network_name, disaster_type)` pair across training GP disaster realizations.
    Cycles across `T in {0.95, 1.0, 1.05} * t_LET` during training so both
    `theta_time` and `theta_base` adapt across deadline tightness schedules.
    """
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)

    network_name = scen_bundle["network_name"]
    disaster_type = scen_bundle["disaster_type"]
    topology_group = scen_bundle["topology_group"]
    origin, destination = int(scen_bundle["sevac_od"][0]), int(scen_bundle["sevac_od"][1])
    shortest_path = [int(n) for n in scen_bundle["let_paths"][0]]
    let_cost = float(scen_bundle["let_costs"][0])
    budget_factors = [float(b) for b in scen_bundle["budget_factors"]]
    train_reals = scen_bundle["train_realizations"]

    # Pre-materialize training episode graphs (sharing identical edge_to_idx)
    train_graphs = [
        apply_realization_to_sevac_digraph(G_dir, tr["blocked_edges"])
        for tr in train_reals
    ]

    num_edges = G_dir.number_of_edges()
    thetas = _zeros(2 * num_edges, device=device)

    # Warm-start `thetas` using unmodified `initialize_theta` across top pre-disaster
    # corridors (purely topological on G_dir, zero disaster knowledge) so SEVAC explores
    # viable bridges on large graphs when the primary LET corridor is severed
    try:
        cand_paths = list(
            islice(nx.shortest_simple_paths(G_dir, origin, destination, weight="weight"), 6)
        )
    except Exception:
        cand_paths = [shortest_path]
    for cp in cand_paths:
        thetas = initialize_theta(train_graphs[0], thetas, [int(x) for x in cp])

    best_theta_np = (
        thetas.detach().cpu().numpy().copy()
        if isinstance(thetas, torch.Tensor)
        else np.asarray(thetas, dtype=np.float64).copy()
    )
    best_window_sota = -1.0

    training_curve: List[Dict[str, Any]] = []
    recent_ep_rates: List[float] = []
    cum_success_count = 0
    taus_last = None

    t_start = time.perf_counter()

    for ep in range(num_episodes):
        ep_t0 = time.perf_counter()
        G_ep = train_graphs[ep % len(train_graphs)]
        tf = budget_factors[ep % len(budget_factors)]
        time_limit = max(1e-4, tf * let_cost)

        if cum_success_count == 0 and ep > 0:
            thetas = initialize_theta(G_ep, thetas, shortest_path)

        # Collect M rollouts using unmodified `run_pi` from sevac/code/SEVAC/run_pi.py
        taus = run_pi(
            G_ep,
            origin,
            destination,
            thetas,
            time_limit,
            rollouts_per_episode,
            ep,
            device=device,
        )

        grad_np = np.zeros(2 * num_edges, dtype=np.float64)
        ep_success = 0
        ep_rem_budgets: List[float] = []

        for tau in taus:
            terminal = tau[-1][0]
            tau_score = _compute_tau_score(tau, num_edges)
            if terminal[1] >= 0.0 and terminal[0] == destination:
                ep_success += 1
                cum_success_count += 1
                ep_rem_budgets.append(float(terminal[1]))
                grad_np += 0.5 * tau_score
            else:
                grad_np -= 0.5 * tau_score

        # Exact verbatim SEVAC update from `sevac/code/SEVAC/functions.py` (lines 191-199)
        gradient = _to_device_grad(grad_np, thetas)
        thetas = thetas + 2.0 * alpha * gradient

        if ep >= 10 and taus_last is not None:
            gradient = gradient + travel_simulate_VAC(
                G_ep, taus_last, thetas, time_limit, origin, destination
            )

        taus_last = taus
        gradient = gradient / float(rollouts_per_episode)
        thetas = thetas + 2.0 * alpha * gradient

        ep_sota_rate = ep_success / float(rollouts_per_episode)
        cum_sota_rate = cum_success_count / float(rollouts_per_episode * (ep + 1))
        recent_ep_rates.append(ep_sota_rate)
        if len(recent_ep_rates) > 20:
            recent_ep_rates.pop(0)
        window_sota = float(np.mean(recent_ep_rates))

        if ep >= max(5, num_episodes // 4) and window_sota >= best_window_sota:
            best_window_sota = window_sota
            best_theta_np = (
                thetas.detach().cpu().numpy().copy()
                if isinstance(thetas, torch.Tensor)
                else np.asarray(thetas, dtype=np.float64).copy()
            )

        training_curve.append({
            "algorithm": "SEVAC",
            "network_name": network_name,
            "topology_group": topology_group,
            "disaster_type": disaster_type,
            "episode": ep + 1,
            "budget_factor_train": tf,
            "episode_sota_rate": round(ep_sota_rate, 4),
            "window_sota_rate": round(window_sota, 4),
            "cumulative_sota_rate": round(cum_sota_rate, 4),
            "mean_remaining_budget_on_success": round(
                float(np.mean(ep_rem_budgets)) if ep_rem_budgets else 0.0, 4
            ),
            "episode_wall_time_ms": round((time.perf_counter() - ep_t0) * 1000.0, 3),
        })

    train_wall_sec = time.perf_counter() - t_start
    final_theta_np = (
        best_theta_np
        if best_window_sota >= 0.0
        else (
            thetas.detach().cpu().numpy().copy()
            if isinstance(thetas, torch.Tensor)
            else np.asarray(thetas, dtype=np.float64).copy()
        )
    )

    os.makedirs(checkpoint_dir, exist_ok=True)
    ckpt_path = os.path.join(checkpoint_dir, f"sevac_{network_name}__{disaster_type}.npy")
    np.save(ckpt_path, final_theta_np)

    return {
        "theta": final_theta_np,
        "checkpoint_path": ckpt_path,
        "train_wall_time_sec": float(train_wall_sec),
        "training_curve": training_curve,
    }


def _rollout_sevac_single(
    G_dir: nx.DiGraph,
    theta_np: np.ndarray,
    origin: int,
    destination: int,
    time_limit: float,
    blocked_set: Set[Tuple[int, int]],
    edge_times: Dict[Tuple[int, int], float],
    action_rng: np.random.Generator,
) -> Dict[str, Any]:
    """
    Executes a single online SEVAC test rollout on a frozen held-out GP disaster instance:
      - While `remaining_time >= 0`, uses SEVAC's exact variational linear softmax policy
        `logits = remaining_time * theta_time[avail] + theta_base[avail]` over currently
        revealed open outgoing edges `A(s)` (`run_pi_one` math).
      - Records whether the agent arrived on time (`sota_success` with `remaining_time >= 0`).
      - If deadline expires before arrival (`remaining_time < 0`), `sota_success = 0` is
        already fixed, and the vehicle completes physical navigation to `destination` using
        its revealed belief map `G_belief` so end-to-end traversal cost and competitive ratio
        are measured accurately without truncation bias.
    """
    edge_to_idx = G_dir.graph["edge_to_idx"]
    num_edges = len(edge_to_idx)
    theta_time = theta_np[:num_edges]
    theta_base = theta_np[num_edges:]

    current_node = int(origin)
    remaining_time = float(time_limit)
    elapsed_time = 0.0
    max_steps = max(120, G_dir.number_of_nodes() * 3)
    steps = 0
    decision_time_ns = 0

    observed_blocked: Set[Tuple[int, int]] = set()
    G_belief = G_dir.copy()
    prev_node: Optional[int] = None

    while current_node != destination and steps < max_steps:
        # Reveal incident edges upon arriving at current_node
        open_neighbors: List[int] = []
        open_edge_indices: List[int] = []
        for _, v in G_dir.out_edges(current_node):
            if (current_node, v) in blocked_set:
                if (current_node, v) not in observed_blocked:
                    observed_blocked.add((current_node, v))
                    if G_belief.has_edge(current_node, v):
                        G_belief.remove_edge(current_node, v)
                    if G_dir.has_edge(v, current_node) and (v, current_node) in blocked_set:
                        observed_blocked.add((v, current_node))
                        if G_belief.has_edge(v, current_node):
                            G_belief.remove_edge(v, current_node)
            else:
                open_neighbors.append(int(v))
                open_edge_indices.append(edge_to_idx[(current_node, v)])

        if not open_neighbors:
            break

        t_dec0 = time.perf_counter_ns()
        if remaining_time >= 0.0:
            # Exact SEVAC variational softmax policy from `sevac/code/SEVAC/run_pi.py`
            # Filter immediate reverse U-turn only when multiple open roads exist
            if len(open_neighbors) > 1 and prev_node in open_neighbors:
                filt_pairs = [
                    (nb, ei)
                    for nb, ei in zip(open_neighbors, open_edge_indices)
                    if nb != prev_node
                ]
                cand_nbrs = [p[0] for p in filt_pairs]
                cand_eidx = [p[1] for p in filt_pairs]
            else:
                cand_nbrs = open_neighbors
                cand_eidx = open_edge_indices

            idx_arr = np.asarray(cand_eidx, dtype=np.int64)
            logits = remaining_time * theta_time[idx_arr] + theta_base[idx_arr]
            logits_shifted = logits - np.max(logits)
            exp_logits = np.exp(logits_shifted)
            probs = exp_logits / np.sum(exp_logits)
            chosen_idx = int(action_rng.choice(len(cand_nbrs), p=probs))
            next_node = cand_nbrs[chosen_idx]
        else:
            # Post-deadline completion for true traversal time & competitive ratio measurement
            try:
                sp = nx.shortest_path(G_belief, current_node, destination, weight="weight")
                next_node = int(sp[1])
            except Exception:
                idx_arr = np.asarray(open_edge_indices, dtype=np.int64)
                chosen_idx = int(np.argmax(theta_base[idx_arr]))
                next_node = open_neighbors[chosen_idx]
        decision_time_ns += time.perf_counter_ns() - t_dec0

        step_cost = float(edge_times[(current_node, next_node)])
        elapsed_time += step_cost
        remaining_time -= step_cost
        prev_node = current_node
        current_node = next_node
        steps += 1

    goal_reached = int(current_node == destination)
    sota_success = int(goal_reached == 1 and remaining_time >= 0.0)
    if not goal_reached:
        # Penalize incomplete walks conservatively for travel-time / competitive-ratio stats
        elapsed_time = max(elapsed_time, 3.0 * time_limit)
        remaining_time = time_limit - elapsed_time

    return {
        "goal_reached": goal_reached,
        "sota_success": sota_success,
        "travel_time": float(elapsed_time),
        "remaining_budget": float(remaining_time),
        "steps": int(steps),
        "decision_latency_ms": float(decision_time_ns / 1e6),
        "latency_per_step_ms": float((decision_time_ns / 1e6) / max(1, steps)),
    }


def evaluate_sevac_on_pair(
    G_dir: nx.DiGraph,
    scen_bundle: Dict[str, Any],
    theta_np: np.ndarray,
    train_wall_time_sec: float,
    eval_rollouts: int = 20,
) -> List[Dict[str, Any]]:
    """
    Evaluates a frozen SEVAC policy `theta_np` across all held-out unseen GP test
    instances and budget tightness schedules `T in {0.95, 1.0, 1.05} * t_LET`.
    """
    network_name = scen_bundle["network_name"]
    topology_group = scen_bundle["topology_group"]
    disaster_type = scen_bundle["disaster_type"]
    origin, destination = int(scen_bundle["sevac_od"][0]), int(scen_bundle["sevac_od"][1])
    let_cost = float(scen_bundle["let_costs"][0])
    budget_factors = [float(b) for b in scen_bundle["budget_factors"]]

    rollout_rows: List[Dict[str, Any]] = []

    for inst in scen_bundle["test_instances"]:
        inst_id = inst["instance_id"]
        inst_seed = int(inst["seed"])
        rollout_base_seed = int(inst["rollout_base_seed"])
        blocked_set = {(int(u), int(v)) for u, v in inst["blocked_edges"]}
        oracle_cost = max(1e-6, float(inst["oracle_costs"][0]))

        # Pre-generate shared stochastic edge travel times & exact rollout oracle costs
        rollout_edge_times = [
            sample_truncated_edge_times(G_dir, rollout_base_seed + r_idx)
            for r_idx in range(eval_rollouts)
        ]
        rollout_oracle_costs = [
            compute_rollout_oracle_cost(
                G_dir, blocked_set, rollout_edge_times[r_idx], origin, destination
            )[1]
            for r_idx in range(eval_rollouts)
        ]

        for bf in budget_factors:
            budget_T = bf * let_cost
            for r_idx in range(eval_rollouts):
                act_rng = np.random.default_rng(
                    rollout_base_seed + 10_000 * int(round(bf * 100)) + r_idx
                )
                res = _rollout_sevac_single(
                    G_dir=G_dir,
                    theta_np=theta_np,
                    origin=origin,
                    destination=destination,
                    time_limit=budget_T,
                    blocked_set=blocked_set,
                    edge_times=rollout_edge_times[r_idx],
                    action_rng=act_rng,
                )
                ora_c = rollout_oracle_costs[r_idx]
                comp_ratio = max(1.0, float(res["travel_time"] / ora_c))

                rollout_rows.append({
                    "algorithm": "SEVAC",
                    "algorithm_family": "DRL_SingleAgent",
                    "network_name": network_name,
                    "topology_group": topology_group,
                    "is_canonical": bool(scen_bundle["is_canonical"]),
                    "disaster_type": disaster_type,
                    "instance_id": inst_id,
                    "instance_seed": inst_seed,
                    "rollout_idx": r_idx,
                    "od_primary": f"{origin}->{destination}",
                    "od_secondary": "",
                    "budget_factor": bf,
                    "budget_T": round(budget_T, 5),
                    "let_cost": round(let_cost, 5),
                    "oracle_cost": round(ora_c, 5),
                    "sota_success": res["sota_success"],
                    "goal_reached": res["goal_reached"],
                    "travel_time": round(res["travel_time"], 5),
                    "remaining_budget": round(res["remaining_budget"], 5),
                    "competitive_ratio": round(comp_ratio, 5),
                    "steps": res["steps"],
                    "decision_latency_ms": round(res["decision_latency_ms"], 4),
                    "latency_per_step_ms": round(res["latency_per_step_ms"], 5),
                    "train_wall_time_sec": round(train_wall_time_sec, 4),
                    # MARVEL-specific fields populated as NaN for single-agent rows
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
                })

    return rollout_rows
