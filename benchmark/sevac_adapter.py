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
from network_operations import get_travel_time  # noqa: E402
from run_pi import run_pi  # noqa: E402
from travel_simulate import travel_simulate_VAC  # noqa: E402

from benchmark.rollout_utils import (  # noqa: E402
    apply_realization_to_sevac_digraph,
    compute_rollout_oracle_cost,
    sample_truncated_edge_times,
)
from benchmark.scenario_bank import reconstruct_realization_gp_probs  # noqa: E402


def _compute_downstream_lookahead_risk(
    G_dir: nx.DiGraph,
    next_node: int,
    current_node: int,
    destination: int,
    observed_status: Dict[Tuple[int, int], int],
    q_belief: Dict[Tuple[int, int], float],
    default_q_prior: float = 0.15,
    eps: float = 1e-3,
) -> float:
    """
    Computes the bounded local downstream blockage risk `r_a(s) in [0, 1]` upon taking
    revealed open incident edge `a = (current_node, next_node)`:
      1. If `next_node == destination`, downstream risk is `0.0` (immediate safe arrival).
      2. Inspects outgoing edges `(next_node, w)` (`w != current_node` if alternatives exist):
         - Directly observed clear (`status == 0`)   -> `q = 0.0`
         - Directly observed blocked (`status == 1`) -> `q = 1.0`
         - Unobserved within local `k_hop` subgraph  -> `q = q_hat_{(next_node, w)}`
         - Far-field unobserved                      -> `q = default_q_prior`
      3. Combines immediate 1-step best-continuation blockage risk with expected
         risk-scaled corridor detour overhead `c_e / (1 - q_hat_e + eps)` toward
         `destination` on the current belief graph, squashed smoothly into `[0, 1]`.

    This preserves SEVAC's exact linear variational softmax family:
        phi(s, a) in R^{3m}:
          - slot `e_idx`         = `remaining_time`
          - slot `m + e_idx`     = `1.0`
          - slot `2m + e_idx`    = `r_a(s)` (downstream local blockage risk)
        theta^T phi(s, a) = remaining_time * theta_time[e_idx]
                          + theta_base[e_idx]
                          + r_a(s) * theta_risk[e_idx]
    """
    if next_node == destination:
        return 0.0

    out_neighbors = [int(w) for _, w in G_dir.out_edges(next_node)]
    if not out_neighbors:
        return 1.0

    forward_nbrs = [w for w in out_neighbors if w != current_node]
    active_nbrs = forward_nbrs if forward_nbrs else out_neighbors

    nbr_risks: List[float] = []
    for w in active_nbrs:
        edge_nw = (next_node, w)
        st = observed_status.get(edge_nw, 2)
        if st == 0:
            nbr_risks.append(0.0)
        elif st == 1:
            nbr_risks.append(1.0)
        else:
            nbr_risks.append(float(q_belief.get(edge_nw, default_q_prior)))

    # Minimum blockage probability among forward continuations from next_node
    min_one_hop_q = float(min(nbr_risks))
    mean_one_hop_q = float(sum(nbr_risks) / len(nbr_risks))

    # Risk-scaled shortest-path lookahead cost `c_e / (1 - q_hat_e + eps)` vs nominal cost
    def _risk_scaled_w(u: int, v: int, d: dict) -> Optional[float]:
        st_uv = observed_status.get((int(u), int(v)), 2)
        if st_uv == 1:
            return None
        c_e = float(d["weight"])
        if st_uv == 0:
            return c_e
        q_uv = float(q_belief.get((int(u), int(v)), default_q_prior))
        return c_e / max(eps, 1.0 - min(1.0 - eps, max(0.0, q_uv)))

    def _nominal_open_w(u: int, v: int, d: dict) -> Optional[float]:
        if observed_status.get((int(u), int(v)), 2) == 1:
            return None
        return float(d["weight"])

    try:
        risk_cost = float(
            nx.dijkstra_path_length(G_dir, next_node, destination, weight=_risk_scaled_w)
        )
        nom_cost = max(
            1e-6,
            float(
                nx.dijkstra_path_length(G_dir, next_node, destination, weight=_nominal_open_w)
            ),
        )
        # Overhead ratio = (risk_cost / nom_cost - 1) >= 0 -> map smoothly to [0, 1)
        overhead = max(0.0, (risk_cost / nom_cost) - 1.0)
        corridor_risk = float(overhead / (1.0 + overhead))
    except nx.NetworkXNoPath:
        corridor_risk = 1.0

    combined_risk = 0.45 * min_one_hop_q + 0.20 * mean_one_hop_q + 0.35 * corridor_risk
    return float(min(1.0, max(0.0, combined_risk)))


def _run_pi_with_predictor(
    G_ep: nx.DiGraph,
    G_spatial_ref: nx.DiGraph,
    origin: int,
    destination: int,
    theta_tensor_or_np: Any,
    time_limit: float,
    trajectory_number: int,
    predictor: Any,
    k_hop: int = 2,
    disaster_type: Optional[str] = None,
    default_q_prior: float = 0.15,
) -> List[List[Any]]:
    """
    Predictor-augmented online trajectory collector matching `sevac/code/SEVAC/run_pi.py`:
      - Keeps immediate action masking `A(s)` 100% identical (only revealing and masking
        directly incident blocked edges at `current_node`).
      - Queries `predictor.predict_local_subgraph(...)` ONLY when `observed_status` changes.
      - Appends downstream local blockage risk `r_a(s)` to `phi(s, a) in R^{3m}`.
    """
    edge_to_idx = G_ep.graph["edge_to_idx"]
    num_edges = len(edge_to_idx)
    theta_np = (
        theta_tensor_or_np.detach().cpu().numpy()
        if isinstance(theta_tensor_or_np, torch.Tensor)
        else np.asarray(theta_tensor_or_np, dtype=np.float64)
    )
    theta_time = theta_np[:num_edges]
    theta_base = theta_np[num_edges : 2 * num_edges]
    theta_risk = theta_np[2 * num_edges : 3 * num_edges]

    max_steps = max(200, G_ep.number_of_nodes() * 4)
    taus: List[List[Any]] = []

    for _ in range(trajectory_number):
        if hasattr(predictor, "reset_episode_cache"):
            predictor.reset_episode_cache()

        current_node = int(origin)
        time_budget = float(time_limit)
        visited_steps = 0
        tau_one: List[Any] = []

        observed_status: Dict[Tuple[int, int], int] = {}
        discovered_blockage_nodes: Set[int] = set()
        q_belief: Dict[Tuple[int, int], float] = {}

        while current_node != destination and visited_steps < max_steps:
            if time_budget < 0.0:
                break

            available_edges: List[int] = []
            available_edge_indices: List[int] = []
            newly_observed = False

            for u, v, data in G_ep.out_edges(current_node, data=True):
                u_i, v_i = int(u), int(v)
                is_open = data["edge_type"] == "edge1" or (
                    data["edge_type"] == "edge2" and random.random() < data["p"]
                )
                if is_open:
                    available_edges.append(v_i)
                    available_edge_indices.append(edge_to_idx[(u_i, v_i)])
                    if (u_i, v_i) not in observed_status:
                        observed_status[(u_i, v_i)] = 0
                        newly_observed = True
                    if G_ep.has_edge(v_i, u_i) and (v_i, u_i) not in observed_status:
                        rev_d = G_ep[v_i][u_i]
                        if rev_d["edge_type"] == "edge1":
                            observed_status[(v_i, u_i)] = 0
                            newly_observed = True
                else:
                    if (u_i, v_i) not in observed_status:
                        observed_status[(u_i, v_i)] = 1
                        discovered_blockage_nodes.add(u_i)
                        discovered_blockage_nodes.add(v_i)
                        newly_observed = True
                    if G_ep.has_edge(v_i, u_i) and (v_i, u_i) not in observed_status:
                        rev_d = G_ep[v_i][u_i]
                        if rev_d["edge_type"] == "edge2" and rev_d["p"] <= 0.0:
                            observed_status[(v_i, u_i)] = 1
                            newly_observed = True

            if not available_edges:
                break

            if newly_observed:
                anchors = {current_node} | discovered_blockage_nodes
                local_preds = predictor.predict_local_subgraph(
                    nx_graph=G_spatial_ref,
                    edge_status_dict=observed_status,
                    anchor_nodes=anchors,
                    k_hop=k_hop,
                    disaster_type=disaster_type,
                )
                for e_uv, q_val in local_preds.items():
                    if e_uv not in observed_status:
                        q_belief[e_uv] = float(q_val)

            idx_arr = np.asarray(available_edge_indices, dtype=np.int64)
            risk_arr = np.asarray(
                [
                    _compute_downstream_lookahead_risk(
                        G_dir=G_spatial_ref,
                        next_node=v_cand,
                        current_node=current_node,
                        destination=destination,
                        observed_status=observed_status,
                        q_belief=q_belief,
                        default_q_prior=default_q_prior,
                    )
                    for v_cand in available_edges
                ],
                dtype=np.float64,
            )

            logits = (
                time_budget * theta_time[idx_arr]
                + theta_base[idx_arr]
                + risk_arr * theta_risk[idx_arr]
            )
            logits_shifted = logits - np.max(logits)
            exp_logits = np.exp(logits_shifted)
            probabilities = exp_logits / np.sum(exp_logits)

            chosen_index = int(np.random.choice(len(available_edges), p=probabilities))
            next_node = available_edges[chosen_index]
            chosen_edge_idx = available_edge_indices[chosen_index]

            edge_data = G_ep[current_node][next_node]
            travel_time = get_travel_time(edge_data["weight"], edge_data["sigma"])

            # Store step tuple compatible with VPG score + off-policy VAC replay (element[10] = risk_arr)
            tau_one.append([
                [current_node, time_budget],
                edge_data,
                travel_time,
                available_edges,
                None,
                None,
                probabilities,
                chosen_index,
                available_edge_indices,
                chosen_edge_idx,
                risk_arr,
            ])

            time_budget -= travel_time
            current_node = next_node
            visited_steps += 1

        tau_one.append([[current_node, time_budget], 0, 0, 0, 0, 0, 0, 0, [], -1, None])
        taus.append(tau_one)

    return taus


def _compute_tau_score_3m(tau: List[Any], num_edges: int) -> np.ndarray:
    """
    Exact policy score `sum_t (phi(s_t, a_t) - E_{a~pi}[phi(s_t, a)])` in `R^{3m}`
    for `[theta_time, theta_base, theta_risk]`.
    """
    grad_time = np.zeros(num_edges, dtype=np.float64)
    grad_base = np.zeros(num_edges, dtype=np.float64)
    grad_risk = np.zeros(num_edges, dtype=np.float64)

    for state in tau[:-1]:
        time_budget = float(state[0][1])
        probabilities = state[6]
        chosen_index = int(state[7])
        avail_indices = state[8]
        chosen_edge_idx = int(state[9])
        risk_arr = state[10]
        chosen_risk = float(risk_arr[chosen_index])

        grad_time[chosen_edge_idx] += time_budget
        grad_base[chosen_edge_idx] += 1.0
        grad_risk[chosen_edge_idx] += chosen_risk

        grad_time[avail_indices] -= probabilities * time_budget
        grad_base[avail_indices] -= probabilities
        grad_risk[avail_indices] -= probabilities * risk_arr

    return np.concatenate([grad_time, grad_base, grad_risk])


def _travel_simulate_vac_3m(
    G_ep: nx.DiGraph,
    taus: List[List[Any]],
    theta: Any,
    time_limit: float,
    destination: int,
) -> Any:
    """
    Exact off-policy importance-sampled VAC replay in `R^{3m}` matching
    `sevac/code/SEVAC/travel_simulate.py::travel_simulate_VAC`.
    """
    edge_to_idx = G_ep.graph["edge_to_idx"]
    num_edges = len(edge_to_idx)
    is_tensor = isinstance(theta, torch.Tensor)
    theta_np = theta.detach().cpu().numpy() if is_tensor else np.asarray(theta, dtype=np.float64)

    theta_time = theta_np[:num_edges]
    theta_base = theta_np[num_edges : 2 * num_edges]
    theta_risk = theta_np[2 * num_edges : 3 * num_edges]

    target_time = np.zeros(num_edges, dtype=np.float64)
    target_base = np.zeros(num_edges, dtype=np.float64)
    target_risk = np.zeros(num_edges, dtype=np.float64)

    for tau in taus:
        log_prob_mu = 0.0
        for element in tau[:-1]:
            p_mu = max(float(element[6][element[7]]), 1e-12)
            log_prob_mu += math.log(p_mu)

        log_prob_pi = 0.0
        time_budget = float(time_limit)
        step_time = np.zeros(num_edges, dtype=np.float64)
        step_base = np.zeros(num_edges, dtype=np.float64)
        step_risk = np.zeros(num_edges, dtype=np.float64)

        for element in tau[:-1]:
            current_node = int(element[0][0])
            avail_edges = element[3]
            chosen_index = int(element[7])
            next_node = int(avail_edges[chosen_index])
            if time_budget < 0.0:
                break
            if not G_ep.has_edge(current_node, next_node):
                break

            avail_indices = np.asarray(element[8], dtype=np.int64)
            risk_arr = np.asarray(element[10], dtype=np.float64)
            logits = (
                time_budget * theta_time[avail_indices]
                + theta_base[avail_indices]
                + risk_arr * theta_risk[avail_indices]
            )
            logits -= np.max(logits)
            exp_logits = np.exp(logits)
            probabilities = exp_logits / np.sum(exp_logits)

            chosen_edge_idx = int(avail_indices[chosen_index])
            chosen_risk = float(risk_arr[chosen_index])
            log_prob_pi += math.log(max(float(probabilities[chosen_index]), 1e-12))

            step_time.fill(0.0)
            step_base.fill(0.0)
            step_risk.fill(0.0)
            step_time[chosen_edge_idx] += time_budget
            step_base[chosen_edge_idx] += 1.0
            step_risk[chosen_edge_idx] += chosen_risk
            step_time[avail_indices] -= probabilities * time_budget
            step_base[avail_indices] -= probabilities
            step_risk[avail_indices] -= probabilities * risk_arr

            time_budget -= float(G_ep[current_node][next_node]["weight"])

        bz = math.exp(max(-20.0, min(2.3, log_prob_pi - log_prob_mu)))
        terminal = tau[-1][0]
        if terminal[1] >= 0.0 and terminal[0] == destination:
            target_time += 0.5 * bz * step_time
            target_base += 0.5 * bz * step_base
            target_risk += 0.5 * bz * step_risk
        else:
            target_time -= 0.5 * bz * step_time
            target_base -= 0.5 * bz * step_base
            target_risk -= 0.5 * bz * step_risk

    target = np.concatenate([target_time, target_base, target_risk])
    if is_tensor:
        return torch.as_tensor(target, dtype=theta.dtype, device=theta.device)
    return target


def train_sevac_on_pair(
    G_dir: nx.DiGraph,
    scen_bundle: Dict[str, Any],
    checkpoint_dir: str,
    num_episodes: int = 120,
    rollouts_per_episode: int = 50,
    alpha: float = 0.01,
    device: Optional[torch.device] = None,
    seed: int = 2026,
    predictor: Any = None,
    k_hop: int = 2,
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
    default_q_prior = max(0.01, 1.0 - float(scen_bundle.get("static_prior_prob", 0.85)))
    theta_dim = (3 * num_edges) if predictor is not None else (2 * num_edges)
    thetas = _zeros(theta_dim, device=device)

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

    if predictor is not None:
        # Mild negative prior on downstream blockage risk slots [2m : 3m] so risk-aware
        # lookahead immediately breaks ties away from predicted downstream dead-ends
        # while remaining fully trainable via SEVAC's VPG + off-policy VAC updates
        if isinstance(thetas, torch.Tensor):
            thetas[2 * num_edges : 3 * num_edges] = -1.25
        else:
            thetas[2 * num_edges : 3 * num_edges] = -1.25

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
        tr_idx = ep % len(train_graphs)
        G_ep = train_graphs[tr_idx]
        tr_real = train_reals[tr_idx]
        tf = budget_factors[ep % len(budget_factors)]
        time_limit = max(1e-4, tf * let_cost)

        if cum_success_count == 0 and ep > 0:
            thetas = initialize_theta(G_ep, thetas, shortest_path)

        if predictor is not None:
            if getattr(predictor, "name", None) == "gp_oracle":
                gp_map = reconstruct_realization_gp_probs(
                    G_dir=G_dir,
                    disaster_type=disaster_type,
                    od_pairs=scen_bundle["od_pairs"],
                    realization=tr_real,
                )
                predictor.set_oracle_gp_probs(
                    gp_map,
                    realization_id=f"{network_name}_{disaster_type}_train_{tr_real['seed']}",
                )
            taus = _run_pi_with_predictor(
                G_ep=G_ep,
                G_spatial_ref=G_dir,
                origin=origin,
                destination=destination,
                theta_tensor_or_np=thetas,
                time_limit=time_limit,
                trajectory_number=rollouts_per_episode,
                predictor=predictor,
                k_hop=k_hop,
                disaster_type=disaster_type,
                default_q_prior=default_q_prior,
            )
        else:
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

        grad_np = np.zeros(theta_dim, dtype=np.float64)
        ep_success = 0
        ep_rem_budgets: List[float] = []

        for tau in taus:
            terminal = tau[-1][0]
            if predictor is not None:
                tau_score = _compute_tau_score_3m(tau, num_edges)
            else:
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
            if predictor is not None:
                gradient = gradient + _travel_simulate_vac_3m(
                    G_ep, taus_last, thetas, time_limit, destination
                )
            else:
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

        warmup_ep = min(num_episodes - 1, max(1, num_episodes // 4))
        if ep >= warmup_ep and window_sota >= best_window_sota:
            best_window_sota = window_sota
            best_theta_np = (
                thetas.detach().cpu().numpy().copy()
                if isinstance(thetas, torch.Tensor)
                else np.asarray(thetas, dtype=np.float64).copy()
            )

        training_curve.append({
            "predictor": getattr(predictor, "name", "none") if predictor is not None else "none",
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


def load_sevac_checkpoint_for_eval(
    G_dir: nx.DiGraph,
    scen_bundle: Dict[str, Any],
    checkpoint_dir: str,
    predictor: Any = None,
) -> Dict[str, Any]:
    """
    Loads a previously saved SEVAC `theta` vector from `checkpoint_dir` for `--mode eval`
    (or initializes a warm-started fallback if no saved checkpoint exists yet).
    """
    network_name = scen_bundle["network_name"]
    disaster_type = scen_bundle["disaster_type"]
    ckpt_path = os.path.join(checkpoint_dir, f"sevac_{network_name}__{disaster_type}.npy")
    num_edges = G_dir.number_of_edges()
    expected_dim = (3 * num_edges) if predictor is not None else (2 * num_edges)

    if os.path.exists(ckpt_path):
        theta_np = np.load(ckpt_path).astype(np.float64)
        if theta_np.shape[0] < expected_dim:
            pad = np.full(expected_dim - theta_np.shape[0], -1.25, dtype=np.float64)
            theta_np = np.concatenate([theta_np, pad])
    else:
        theta_np = np.zeros(expected_dim, dtype=np.float64)
        shortest_path = [int(n) for n in scen_bundle["let_paths"][0]]
        theta_np = initialize_theta(G_dir, theta_np, shortest_path)
        if predictor is not None:
            theta_np[2 * num_edges : 3 * num_edges] = -1.25

    return {
        "theta": theta_np,
        "checkpoint_path": ckpt_path,
        "train_wall_time_sec": 0.0,
        "training_curve": [],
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
    predictor: Any = None,
    k_hop: int = 2,
    disaster_type: Optional[str] = None,
    default_q_prior: float = 0.15,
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
    theta_base = theta_np[num_edges : 2 * num_edges]
    theta_risk = (
        theta_np[2 * num_edges : 3 * num_edges]
        if (predictor is not None and theta_np.shape[0] >= 3 * num_edges)
        else None
    )

    if predictor is not None and hasattr(predictor, "reset_episode_cache"):
        predictor.reset_episode_cache()

    current_node = int(origin)
    remaining_time = float(time_limit)
    elapsed_time = 0.0
    max_steps = max(120, G_dir.number_of_nodes() * 3)
    steps = 0
    decision_time_ns = 0

    observed_blocked: Set[Tuple[int, int]] = set()
    observed_status: Dict[Tuple[int, int], int] = {}
    discovered_blockage_nodes: Set[int] = set()
    q_belief: Dict[Tuple[int, int], float] = {}
    G_belief = G_dir.copy()
    prev_node: Optional[int] = None

    while current_node != destination and steps < max_steps:
        # Reveal incident edges upon arriving at current_node
        open_neighbors: List[int] = []
        open_edge_indices: List[int] = []
        newly_observed = False
        for _, v in G_dir.out_edges(current_node):
            v_i = int(v)
            if (current_node, v_i) in blocked_set:
                if (current_node, v_i) not in observed_blocked:
                    observed_blocked.add((current_node, v_i))
                    if G_belief.has_edge(current_node, v_i):
                        G_belief.remove_edge(current_node, v_i)
                    if predictor is not None:
                        observed_status[(current_node, v_i)] = 1
                        discovered_blockage_nodes.add(current_node)
                        discovered_blockage_nodes.add(v_i)
                        newly_observed = True
                    if G_dir.has_edge(v_i, current_node) and (v_i, current_node) in blocked_set:
                        observed_blocked.add((v_i, current_node))
                        if G_belief.has_edge(v_i, current_node):
                            G_belief.remove_edge(v_i, current_node)
                        if predictor is not None:
                            observed_status[(v_i, current_node)] = 1
                            newly_observed = True
            else:
                open_neighbors.append(v_i)
                open_edge_indices.append(edge_to_idx[(current_node, v_i)])
                if predictor is not None:
                    if (current_node, v_i) not in observed_status:
                        observed_status[(current_node, v_i)] = 0
                        newly_observed = True
                    if (
                        G_dir.has_edge(v_i, current_node)
                        and (v_i, current_node) not in blocked_set
                        and (v_i, current_node) not in observed_status
                    ):
                        observed_status[(v_i, current_node)] = 0
                        newly_observed = True

        if not open_neighbors:
            break

        t_dec0 = time.perf_counter_ns()
        if predictor is not None and newly_observed:
            anchors = {current_node} | discovered_blockage_nodes
            local_preds = predictor.predict_local_subgraph(
                nx_graph=G_dir,
                edge_status_dict=observed_status,
                anchor_nodes=anchors,
                k_hop=k_hop,
                disaster_type=disaster_type,
            )
            for e_uv, q_val in local_preds.items():
                if e_uv not in observed_status:
                    q_belief[e_uv] = float(q_val)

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
            if predictor is not None and theta_risk is not None:
                risk_arr = np.asarray(
                    [
                        _compute_downstream_lookahead_risk(
                            G_dir=G_dir,
                            next_node=v_cand,
                            current_node=current_node,
                            destination=destination,
                            observed_status=observed_status,
                            q_belief=q_belief,
                            default_q_prior=default_q_prior,
                        )
                        for v_cand in cand_nbrs
                    ],
                    dtype=np.float64,
                )
                logits = logits + risk_arr * theta_risk[idx_arr]
            logits_shifted = logits - np.max(logits)
            exp_logits = np.exp(logits_shifted)
            probs = exp_logits / np.sum(exp_logits)
            chosen_idx = int(action_rng.choice(len(cand_nbrs), p=probs))
            next_node = cand_nbrs[chosen_idx]
        else:
            # Post-deadline completion for true traversal time & competitive ratio measurement
            try:
                if predictor is not None:
                    def _post_w(u: int, v: int, d: dict) -> float:
                        c_e = float(d["weight"])
                        if observed_status.get((int(u), int(v)), 2) == 0:
                            return c_e
                        q_uv = float(q_belief.get((int(u), int(v)), default_q_prior))
                        return c_e / max(1e-3, 1.0 - min(0.999, max(0.0, q_uv)))
                    sp = nx.shortest_path(G_belief, current_node, destination, weight=_post_w)
                else:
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
    predictor: Any = None,
    k_hop: int = 2,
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
    default_q_prior = max(0.01, 1.0 - float(scen_bundle.get("static_prior_prob", 0.85)))

    rollout_rows: List[Dict[str, Any]] = []

    for inst in scen_bundle["test_instances"]:
        inst_id = inst["instance_id"]
        inst_seed = int(inst["seed"])
        if predictor is not None and getattr(predictor, "name", None) == "gp_oracle":
            gp_map = reconstruct_realization_gp_probs(
                G_dir=G_dir,
                disaster_type=disaster_type,
                od_pairs=scen_bundle["od_pairs"],
                realization=inst,
            )
            predictor.set_oracle_gp_probs(gp_map, realization_id=inst_id)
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
                    predictor=predictor,
                    k_hop=k_hop,
                    disaster_type=disaster_type,
                    default_q_prior=default_q_prior,
                )
                ora_c = rollout_oracle_costs[r_idx]
                comp_ratio = max(1.0, float(res["travel_time"] / ora_c))

                rollout_rows.append({
                    "predictor": getattr(predictor, "name", "none") if predictor is not None else "none",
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
