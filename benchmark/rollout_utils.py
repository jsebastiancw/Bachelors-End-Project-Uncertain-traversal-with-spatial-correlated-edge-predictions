"""
benchmark/rollout_utils.py
Shared deterministic stochastic travel-time sampler and entropy utilities so that
SEVAC, MARVEL, Offline_Oracle, and all `algorithms/` baselines experience identical
realized edge travel times on every frozen test instance and rollout index.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, Set, Tuple

import networkx as nx
import numpy as np


def sample_truncated_edge_times(
    G_dir: nx.DiGraph,
    rollout_seed: int,
    min_ratio: float = 0.25,
) -> Dict[Tuple[int, int], float]:
    """
    Draws a positive travel time `c_tilde_e ~ max(min_ratio * mu_e, N(mu_e, sigma_e^2))`
    for every directed edge in `G_dir` using a deterministic seed per `(instance, rollout_idx)`.
    For symmetric undirected road pairs `(u, v)` and `(v, u)` with equal mean/sigma,
    assigns a consistent physical road segment travel time per rollout.
    """
    rng = np.random.default_rng(rollout_seed)
    edge_times: Dict[Tuple[int, int], float] = {}
    undir_cache: Dict[Tuple[int, int], float] = {}

    for u, v, d in G_dir.edges(data=True):
        mu = float(d["weight"])
        sigma = float(d.get("sigma", 0.15 * mu))
        key = (min(int(u), int(v)), max(int(u), int(v)))

        # Check if reverse edge has identical nominal weight (undirected road segment)
        is_sym = (
            G_dir.has_edge(v, u)
            and abs(float(G_dir[v][u]["weight"]) - mu) < 1e-9
        )
        if is_sym and key in undir_cache:
            edge_times[(int(u), int(v))] = undir_cache[key]
            continue

        if sigma <= 1e-9:
            val = mu
        else:
            raw = float(rng.normal(mu, sigma))
            val = max(min_ratio * mu, raw)

        edge_times[(int(u), int(v))] = val
        if is_sym:
            undir_cache[key] = val

    return edge_times


def compute_rollout_oracle_cost(
    G_dir: nx.DiGraph,
    blocked_set: Set[Tuple[int, int]],
    edge_times: Dict[Tuple[int, int], float],
    origin: int,
    destination: int,
) -> Tuple[List[int], float]:
    """
    Computes the exact offline shortest-path oracle path and cost on `G_offline = (V, E \\ E_b)`
    evaluated under the realized rollout edge travel times `edge_times`, ensuring
    `Offline_Oracle` achieves Competitive Ratio = 1.0000 and all online policies have CR >= 1.0.
    """
    def _off_w(u: int, v: int, _d: dict):
        if (int(u), int(v)) in blocked_set:
            return None
        return float(edge_times[(int(u), int(v))])

    path = nx.dijkstra_path(G_dir, int(origin), int(destination), weight=_off_w)
    cost = sum(float(edge_times[(int(a), int(b))]) for a, b in zip(path[:-1], path[1:]))
    return [int(x) for x in path], max(1e-6, float(cost))


def compute_graph_entropy(
    num_unobserved_directed_edges: int,
    prior_prob: float,
) -> float:
    """
    Computes MARVEL map information entropy `H(G) = -sum_{e in E} p_e log(p_e)`
    (Thesis Eq. 21 & Eq. 31), where observed edges have `p_e in {0, 1}` (`0 log 0 = 0`,
    `1 log 1 = 0`) and unobserved edges carry static prior `p_0 in (0, 1)`.
    """
    if num_unobserved_directed_edges <= 0 or prior_prob <= 0.0 or prior_prob >= 1.0:
        return 0.0
    return float(-num_unobserved_directed_edges * prior_prob * math.log(prior_prob))


def compute_dynamic_adj_entropy(
    adj_matrix,
    edge_index_pairs: Iterable[Tuple[int, int]],
) -> float:
    """
    Computes Shannon / MARVEL graph entropy over dynamic edge traversal probabilities
    `p_e = adj_matrix[u_idx, v_idx] in [0, 1]`:
        H(G) = -sum_{e in E} p_e * ln(p_e)
    Observed edges have `p_e in {0.0, 1.0}` contributing `0.0`, while unobserved edges
    with static prior `p_0` or predictor-updated `1 - q_hat_e in [eps, 1 - eps]`
    contribute `-p_e * ln(p_e) > 0`. When all unobserved edges equal `p_0`, this
    reduces identically to `compute_graph_entropy(|E_unobs|, p_0)`.
    """
    if hasattr(adj_matrix, "detach"):
        arr = adj_matrix.detach().cpu().numpy()
    else:
        arr = np.asarray(adj_matrix, dtype=np.float64)

    total_h = 0.0
    for ui, vi in edge_index_pairs:
        p = float(arr[ui, vi])
        if 1e-12 < p < 1.0 - 1e-12:
            total_h -= p * math.log(p)
    return float(total_h)


def apply_realization_to_sevac_digraph(
    G_base: nx.DiGraph,
    blocked_edges: Iterable[Tuple[int, int]],
) -> nx.DiGraph:
    """
    Constructs a shallow edge-status view of `G_base` compatible with unmodified
    `sevac/code/SEVAC/run_pi.py` and `travel_simulate.py`:
      - Preserves the exact `G.edges()` ordering, `num_edges`, and `edge_to_idx`
        so `theta in R^{2m}` indices remain 100% invariant across realizations.
      - Open edges: `edge_type = 'edge1'`, `p = 1.0`
      - Permanently blocked edges in this realization: `edge_type = 'edge2'`, `p = 0.0`
        (so `random.random() < 0.0` in `run_pi.py` is strictly False upon arrival).
    """
    blocked_set: Set[Tuple[int, int]] = {(int(u), int(v)) for u, v in blocked_edges}
    G_ep = nx.DiGraph()
    G_ep.add_nodes_from(G_base.nodes(data=True))

    for u, v, d in G_base.edges(data=True):
        is_blk = (int(u), int(v)) in blocked_set
        G_ep.add_edge(
            int(u),
            int(v),
            weight=float(d["weight"]),
            sigma=float(d["sigma"]),
            p=0.0 if is_blk else 1.0,
            edge_type="edge2" if is_blk else "edge1",
        )

    G_ep.graph["all_edges"] = list(G_base.graph["all_edges"])
    G_ep.graph["edge_to_idx"] = dict(G_base.graph["edge_to_idx"])
    return G_ep
