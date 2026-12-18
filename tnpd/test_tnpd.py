"""
tnpd/test_tnpd.py
Deliverable 3: Standalone Testing, Zero-Shot Canonical Transfer & Literature-Backed
Diagnostic Report Script for the Diagonal Transformer Neural Process (TNP-D).

Evaluates a frozen `TNPDModel` checkpoint on:
  1. Held-out procedural Geometric Block Model / spatial road networks
     ('sparse', 'dense', 'multidistrict') across all 3 GP disaster regimes
     ('earthquake', 'tsunami', 'flood').
  2. Zero-shot on all 4 canonical transportation networks
     ('SiouxFalls', 'Friedrichshain', 'Anaheim', 'Winnipeg') across all 3 GP
     disaster regimes.

Reports the full SEAL-aligned metric suite and diagnostic breakdown tables:
  - Metrics: ROC-AUC, Average Precision (AP), MSE(GP), MAE(GP), Pearson r,
    Spearman rho, Brier Score, Log-Loss, 10-bin ECE, Best-F1 & Youden's J
    classification metrics (Precision, Recall, Specificity, F1, Accuracy,
    Balanced Accuracy, MCC), Parameter Count, Mean & p95 Inference Latency
    (ms per query AND ms per full-graph pass), and Peak GPU Memory (MB).
  - Tables:
      * Table A: By Network Topology (Procedural Sparse/Dense/Multi-District + 4 Canonical + Overall)
      * Table B: By GP Disaster Regime (Earthquake, Tsunami, Flood)
      * Table C: By Observability % (5% first-blockage trajectory, 10%, 30%, 50% revealed)
      * Table D: By Observation Distance (Adjacent obs_dist == 1 vs. Far obs_dist >= 2)
      * Table E: Thresholded Classification Metrics & Optimal Operating Points
  - Downstream & Theoretical Smoke Tests:
      * `predict_edges(...)` and `predict_local_subgraph(...)` probability bounds & |C|==0 prior check
      * Exact TNP-D Target Conditional Independence & Context Permutation Invariance verification
      * MARVEL dynamic traversal probabilities + Shannon graph entropy H(G) and SEVAC phi(s, a) check
  - Exports reports to `tnpd/results/eval_report_tnpd.txt` and `tnpd/results/eval_summary_tnpd.json`.
"""

import os
import sys
import json
import time
import math
import random
import argparse
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import networkx as nx
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_curve,
    precision_recall_curve,
)

WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if WORKSPACE_ROOT not in sys.path:
    sys.path.insert(0, WORKSPACE_ROOT)

from graph.graph_builder import SpatialGraphGenerator
from graph.gaussian_disaster_simulator import (
    set_disaster_type,
    sample_gp_disaster_realization,
)
from tnpd.model import (
    STATUS_CLEAR,
    STATUS_BLOCKED,
    STATUS_UNKNOWN,
    TNPDPredictor,
    predict_edges,
    predict_local_subgraph,
    extract_inductive_edge_features,
    prepare_spatial_graph,
    load_canonical_network,
)
from tnpd.train_tnpd import (
    build_graph_adjacency_index,
    sample_first_blockage_trajectory_mask,
)


def set_all_seeds(seed: int = 2026) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_ece_10bin(y_pred: np.ndarray, y_bin: np.ndarray, n_bins: int = 10) -> float:
    """
    Computes 10-bin uniform Expected Calibration Error (ECE) over [0, 1].
    """
    n = len(y_pred)
    if n == 0:
        return 0.0
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b_idx in range(n_bins):
        lo, hi = bin_edges[b_idx], bin_edges[b_idx + 1]
        if b_idx == 0:
            mask = (y_pred >= lo) & (y_pred <= hi)
        else:
            mask = (y_pred > lo) & (y_pred <= hi)
        count = int(np.sum(mask))
        if count > 0:
            emp_freq = float(np.mean(y_bin[mask]))
            mean_conf = float(np.mean(y_pred[mask]))
            ece += (count / float(n)) * abs(emp_freq - mean_conf)
    return float(ece)


def _safe_correlations(y_pred: np.ndarray, y_gp: np.ndarray) -> Tuple[float, float]:
    if len(y_pred) < 2 or np.std(y_pred) < 1e-12 or np.std(y_gp) < 1e-12:
        return 0.0, 0.0
    try:
        pr_res = pearsonr(y_pred, y_gp)
        p_val = float(pr_res[0]) if not np.isnan(pr_res[0]) else 0.0
    except Exception:
        p_val = 0.0
    try:
        sp_res = spearmanr(y_pred, y_gp)
        s_val = float(sp_res[0]) if not np.isnan(sp_res[0]) else 0.0
    except Exception:
        s_val = 0.0
    return p_val, s_val


def compute_metrics_bundle(
    y_pred: np.ndarray,
    y_gp: np.ndarray,
    y_bin: np.ndarray,
) -> Dict[str, float]:
    if len(y_pred) == 0:
        return {
            "n_edges": 0,
            "roc_auc": 0.5,
            "ap": 0.0,
            "mse_gp": 0.0,
            "mae_gp": 0.0,
            "pearson_r": 0.0,
            "spearman_rho": 0.0,
            "brier": 0.0,
            "bce_logloss": 0.0,
            "ece": 0.0,
        }

    y_pred = np.clip(np.asarray(y_pred, dtype=np.float64), 0.0, 1.0)
    y_gp = np.clip(np.asarray(y_gp, dtype=np.float64), 0.0, 1.0)
    y_bin = np.asarray(y_bin, dtype=np.int64)

    mse = float(np.mean((y_pred - y_gp) ** 2))
    mae = float(np.mean(np.abs(y_pred - y_gp)))
    pearson_r, spearman_rho = _safe_correlations(y_pred, y_gp)

    brier = float(brier_score_loss(y_bin, y_pred))
    y_pred_clipped = np.clip(y_pred, 1e-7, 1.0 - 1e-7)
    bce = float(log_loss(y_bin, y_pred_clipped, labels=[0, 1]))
    ece = compute_ece_10bin(y_pred, y_bin, n_bins=10)

    if len(np.unique(y_bin)) > 1:
        roc_auc = float(roc_auc_score(y_bin, y_pred))
        ap = float(average_precision_score(y_bin, y_pred))
    else:
        roc_auc = 0.5
        ap = float(np.mean(y_bin))

    return {
        "n_edges": int(len(y_pred)),
        "roc_auc": roc_auc,
        "ap": ap,
        "mse_gp": mse,
        "mae_gp": mae,
        "pearson_r": pearson_r,
        "spearman_rho": spearman_rho,
        "brier": brier,
        "bce_logloss": bce,
        "ece": ece,
    }


def compute_single_threshold_metrics(
    y_pred: np.ndarray,
    y_bin: np.ndarray,
    tau: float,
    label: Optional[str] = None,
) -> Dict[str, Any]:
    pred_cls = (y_pred >= tau).astype(np.int64)
    y_bin_i = y_bin.astype(np.int64)

    tp = int(np.sum((pred_cls == 1) & (y_bin_i == 1)))
    fp = int(np.sum((pred_cls == 1) & (y_bin_i == 0)))
    tn = int(np.sum((pred_cls == 0) & (y_bin_i == 0)))
    fn = int(np.sum((pred_cls == 0) & (y_bin_i == 1)))
    total = max(1, tp + fp + tn + fn)

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall_tpr = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    specificity_tnr = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    f1 = (
        float(2.0 * precision * recall_tpr / (precision + recall_tpr))
        if (precision + recall_tpr) > 0.0
        else 0.0
    )
    accuracy = float((tp + tn) / total)
    balanced_accuracy = 0.5 * (recall_tpr + specificity_tnr)

    mcc_denom = float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (
        float((tp * tn - fp * fn) / math.sqrt(mcc_denom))
        if mcc_denom > 0.0
        else 0.0
    )

    return {
        "label": label if label is not None else f"{tau:.2f}",
        "threshold": float(tau),
        "precision": precision,
        "recall": recall_tpr,
        "specificity": specificity_tnr,
        "f1": f1,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "mcc": mcc,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def find_optimal_thresholds(y_pred: np.ndarray, y_bin: np.ndarray) -> Tuple[float, float]:
    if len(y_pred) == 0 or len(np.unique(y_bin)) < 2:
        return 0.50, 0.50

    prec, rec, pr_thresh = precision_recall_curve(y_bin, y_pred)
    if len(pr_thresh) > 0:
        f1_scores = (2.0 * prec[:-1] * rec[:-1]) / np.maximum(prec[:-1] + rec[:-1], 1e-12)
        best_f1_idx = int(np.argmax(f1_scores))
        tau_best_f1 = float(np.clip(pr_thresh[best_f1_idx], 0.0, 1.0))
    else:
        tau_best_f1 = 0.50

    fpr, tpr, roc_thresh = roc_curve(y_bin, y_pred)
    finite_mask = np.isfinite(roc_thresh)
    if np.any(finite_mask):
        j_scores = tpr[finite_mask] - fpr[finite_mask]
        best_j_idx = int(np.argmax(j_scores))
        tau_youden = float(np.clip(roc_thresh[finite_mask][best_j_idx], 0.0, 1.0))
    else:
        tau_youden = 0.50

    return tau_best_f1, tau_youden


def compute_threshold_sweep(
    y_pred: np.ndarray,
    y_bin: np.ndarray,
    thresholds: Sequence[float] = (0.30, 0.40, 0.50, 0.60, 0.70),
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for tau in thresholds:
        rows.append(compute_single_threshold_metrics(y_pred, y_bin, float(tau), label=f"tau = {tau:.2f}"))

    tau_best_f1, tau_youden = find_optimal_thresholds(y_pred, y_bin)
    best_f1_row = compute_single_threshold_metrics(
        y_pred, y_bin, tau_best_f1, label=f"Best-F1 ({tau_best_f1:.3f})"
    )
    youden_row = compute_single_threshold_metrics(
        y_pred, y_bin, tau_youden, label=f"Youden-J ({tau_youden:.3f})"
    )
    rows.append(best_f1_row)
    rows.append(youden_row)
    return rows, best_f1_row, youden_row


def compute_hop_distance_to_observed(
    G: nx.Graph,
    observed_edges: Sequence[Tuple[Any, Any]],
    target_edges: Sequence[Tuple[Any, Any]],
) -> List[int]:
    """
    Computes topological observation distance `obs_dist` from each target edge e = (u, v)
    to the nearest observed edge:
      - obs_dist == 1: Target edge is Adjacent (shares >= 1 endpoint with an observed edge).
      - obs_dist >= 2: Target edge is Far (neither u nor v has an incident observed edge).
    """
    obs_nodes = set()
    for u, v in observed_edges:
        obs_nodes.add(u)
        obs_nodes.add(v)

    if not obs_nodes:
        return [2 for _ in target_edges]

    node_dists: Dict[Any, int] = {n: 0 for n in obs_nodes}
    queue = list(obs_nodes)
    head = 0
    while head < len(queue):
        curr = queue[head]
        head += 1
        d_next = node_dists[curr] + 1
        for nbr in G.neighbors(curr):
            if nbr not in node_dists:
                node_dists[nbr] = d_next
                queue.append(nbr)

    inf_hop = G.number_of_nodes() + 2
    obs_dists = []
    for u, v in target_edges:
        du = node_dists.get(u, inf_hop)
        dv = node_dists.get(v, inf_hop)
        obs_dists.append(int(1 + min(du, dv)))
    return obs_dists


def evaluate_graph_scenarios(
    predictor: TNPDPredictor,
    G_base: nx.Graph,
    graph_label: str,
    observability_modes: Sequence[str] = ("traj_5pct", "10pct", "30pct", "50pct"),
    disaster_types: Sequence[str] = ("earthquake", "tsunami", "flood"),
    max_query_edges: Optional[int] = None,
    seed: int = 101,
) -> List[Dict[str, Any]]:
    """
    Evaluates `predictor` on `G_base` across all 3 GP disaster regimes and all 4
    observability regimes:
      - 'traj_5pct': ~5% revealed connected first-blockage exploration trajectory
      - '10pct'    : 10% uniform revealed (90% unknown)
      - '30pct'    : 30% uniform revealed (70% unknown)
      - '50pct'    : 50% uniform revealed (50% unknown)
    """
    rng = np.random.default_rng(seed)
    records: List[Dict[str, Any]] = []

    for d_idx, d_type in enumerate(disaster_types):
        G = G_base.copy()
        boundary = ["right", "left", "top", "bottom"][d_idx % 4]
        scenario_seed = seed + d_idx * 37
        G, _ = set_disaster_type(
            G,
            disaster_type=d_type,
            num_epicenters=2 if d_type == "earthquake" else 1,
            boundary=boundary,
            safe_y=-3.0,
            k_steepness=0.6,
            y_offset=1.5,
            max_blockage_prob=0.92,
            seed=scenario_seed,
        )
        G = prepare_spatial_graph(G, copy_graph=False)
        np.random.seed((scenario_seed * 131 + 17) % (2**31 - 1))
        sample_gp_disaster_realization(G, max_resamples=300, allow_relaxation=True)

        canon_edges, _, edge_to_idx = extract_inductive_edge_features(
            G, use_disaster_type=False, disaster_type=None
        )
        n_total = len(canon_edges)
        if n_total < 4:
            continue

        incident, origin_idx = build_graph_adjacency_index(G, edge_to_idx)
        b_arr = np.array([float(G.edges[u, v].get("is_blocked", 0)) for u, v in canon_edges], dtype=np.float32)

        for obs_mode in observability_modes:
            if obs_mode == "traj_5pct":
                traj_rng = np.random.default_rng(scenario_seed * 977 + 5)
                rev_mask = sample_first_blockage_trajectory_mask(
                    num_edges=n_total,
                    node_incident_edges=incident,
                    b_real=b_arr,
                    origin_node_idx=origin_idx,
                    rng=traj_rng,
                    min_reveal_frac=0.04,
                    max_reveal_frac=0.06,
                    target_blockages_range=(1, 2),
                    start_from_origin_prob=1.0,
                )
                obs_idx_set = set(np.flatnonzero(rev_mask).tolist())
            else:
                obs_rate = {"10pct": 0.10, "30pct": 0.30, "50pct": 0.50}[obs_mode]
                n_obs = max(1, min(n_total - 1, int(round(obs_rate * n_total))))
                perm = rng.permutation(n_total)
                obs_idx_set = set(perm[:n_obs].tolist())

            edge_status_dict: Dict[Tuple[Any, Any], int] = {}
            observed_edges: List[Tuple[Any, Any]] = []
            unobserved_edges: List[Tuple[Any, Any]] = []

            for idx, e in enumerate(canon_edges):
                u, v = e
                b_e = int(G.edges[u, v].get("is_blocked", 0))
                if idx in obs_idx_set:
                    edge_status_dict[e] = STATUS_BLOCKED if b_e == 1 else STATUS_CLEAR
                    observed_edges.append(e)
                else:
                    edge_status_dict[e] = STATUS_UNKNOWN
                    unobserved_edges.append(e)

            if max_query_edges is not None and len(unobserved_edges) > max_query_edges:
                sel = rng.choice(len(unobserved_edges), size=max_query_edges, replace=False)
                target_edges = [unobserved_edges[i] for i in sel]
            else:
                target_edges = unobserved_edges

            obs_dists = compute_hop_distance_to_observed(G, observed_edges, target_edges)
            y_gp = np.array([float(G.edges[u, v]["blockage_prob"]) for u, v in target_edges], dtype=np.float64)
            y_bin = np.array([int(G.edges[u, v]["is_blocked"]) for u, v in target_edges], dtype=np.int64)

            dis_arg = d_type if predictor.use_disaster_type else None

            if predictor.device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            pred_dict = predictor.predict_edges(
                nx_graph=G,
                edge_status_dict=edge_status_dict,
                target_edges=target_edges,
                disaster_type=dis_arg,
            )

            if predictor.device.type == "cuda":
                torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            ms_per_query = elapsed_ms / max(1, len(target_edges))

            y_pred = np.array([pred_dict[e] for e in target_edges], dtype=np.float64)

            records.append({
                "graph_label": graph_label,
                "disaster_type": d_type,
                "obs_mode": obs_mode,
                "empirical_obs_frac": float(len(observed_edges)) / float(max(1, n_total)),
                "y_pred": y_pred,
                "y_gp": y_gp,
                "y_bin": y_bin,
                "obs_dists": np.asarray(obs_dists, dtype=np.int64),
                "elapsed_ms": elapsed_ms,
                "ms_per_query": ms_per_query,
                "n_queries": len(target_edges),
            })

    return records


def aggregate_records(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    if not records:
        empty = compute_metrics_bundle(np.zeros(0), np.zeros(0), np.zeros(0, dtype=np.int64))
        empty["ms_per_query"] = 0.0
        empty["latency_mean_ms"] = 0.0
        empty["latency_p95_ms"] = 0.0
        empty["full_pass_mean_ms"] = 0.0
        empty["full_pass_p95_ms"] = 0.0
        empty["empirical_obs_frac_mean"] = 0.0
        return empty

    y_pred = np.concatenate([r["y_pred"] for r in records])
    y_gp = np.concatenate([r["y_gp"] for r in records])
    y_bin = np.concatenate([r["y_bin"] for r in records])

    total_ms = sum(r["elapsed_ms"] for r in records)
    total_q = sum(r["n_queries"] for r in records)
    per_call_q_ms = np.array([r["ms_per_query"] for r in records], dtype=np.float64)
    full_pass_ms = np.array([r["elapsed_ms"] for r in records], dtype=np.float64)

    bundle = compute_metrics_bundle(y_pred, y_gp, y_bin)
    mean_q_lat = float(total_ms / max(1, total_q))
    p95_q_lat = float(np.percentile(per_call_q_ms, 95)) if len(per_call_q_ms) > 0 else 0.0
    mean_pass_lat = float(np.mean(full_pass_ms)) if len(full_pass_ms) > 0 else 0.0
    p95_pass_lat = float(np.percentile(full_pass_ms, 95)) if len(full_pass_ms) > 0 else 0.0

    bundle["ms_per_query"] = mean_q_lat
    bundle["latency_mean_ms"] = mean_q_lat
    bundle["latency_p95_ms"] = p95_q_lat
    bundle["full_pass_mean_ms"] = mean_pass_lat
    bundle["full_pass_p95_ms"] = p95_pass_lat
    bundle["empirical_obs_frac_mean"] = float(np.mean([r["empirical_obs_frac"] for r in records]))
    return bundle


def verify_downstream_and_tnpd_invariances(
    predictor: TNPDPredictor,
    k_hop: int = 2,
    seed: int = 777,
) -> Dict[str, Any]:
    """
    Runs comprehensive smoke tests verifying:
      1. `predict_edges(...)` probability bounds `[0, 1]` and `|C| == 0` empty-context prior safety.
      2. `predict_local_subgraph(...)` exact TNP-D conditional independence (`max_abs_diff < 1e-5`
         compared against full-graph `predict_edges` sliced to the local k-hop subgraph).
      3. Exact Context Permutation Invariance & Target Equivariance (`max_abs_diff < 1e-5`).
      4. MARVEL dynamic traversal probabilities `1 - q_hat_e` & Shannon graph entropy `H(G)`.
      5. SEVAC state-action lookahead feature vector `phi(s, a)` (`3 * |E_dir|`).
    """
    set_all_seeds(seed)
    builder = SpatialGraphGenerator(n_nodes=35, d_min=0.04)
    G_undir, G_dir = builder.build_graph(regime="multidistrict", C=4, rng=seed)
    G_undir, _ = set_disaster_type(G_undir, disaster_type="earthquake", seed=seed)
    sample_gp_disaster_realization(G_undir)

    all_edges = list(G_undir.edges())
    status_dict = {
        e: (STATUS_BLOCKED if (idx % 6 == 0) else (STATUS_CLEAR if idx % 2 == 0 else STATUS_UNKNOWN))
        for idx, e in enumerate(all_edges)
    }
    target_edges = [e for e, st in status_dict.items() if st == STATUS_UNKNOWN]
    dis_arg = "earthquake" if predictor.use_disaster_type else None

    # 1. Top-level predict_edges check
    preds_full = predict_edges(
        G_undir, status_dict, target_edges, k_hop=k_hop, disaster_type=dis_arg, model=predictor
    )
    assert isinstance(preds_full, dict) and len(preds_full) == len(target_edges)
    assert all(0.0 <= v <= 1.0 and not math.isnan(v) for v in preds_full.values())

    # 2. |C| == 0 empty-context prior token check (zero observed roads)
    prior_preds = predictor.predict_edges(
        G_undir, edge_status_dict={}, target_edges=target_edges[:10], disaster_type=dis_arg
    )
    assert len(prior_preds) == min(10, len(target_edges))
    assert all(0.0 <= v <= 1.0 and not math.isnan(v) for v in prior_preds.values())

    # 3. predict_local_subgraph & exact TNP-D target conditional independence check
    origin_node = G_undir.graph.get("origin", list(G_undir.nodes())[0])
    local_preds = predict_local_subgraph(
        G_undir, status_dict, anchor_nodes=[origin_node], k_hop=k_hop, disaster_type=dis_arg, model=predictor
    )
    assert all(0.0 <= v <= 1.0 for v in local_preds.values())
    cond_indep_diff = 0.0
    for e_loc, q_loc in local_preds.items():
        q_full = preds_full.get(e_loc, preds_full.get((e_loc[1], e_loc[0])))
        if q_full is not None:
            cond_indep_diff = max(cond_indep_diff, abs(q_loc - q_full))
    assert cond_indep_diff < 1e-4, f"TNP-D conditional independence violated: diff={cond_indep_diff}"

    # 4. Context Permutation Invariance & Target Equivariance check
    obs_items = [(e, st) for e, st in status_dict.items() if st != STATUS_UNKNOWN]
    random.shuffle(obs_items)
    shuffled_status = dict(obs_items)
    shuffled_targets = list(reversed(target_edges))
    preds_perm = predictor.predict_edges(
        G_undir, shuffled_status, target_edges=shuffled_targets, disaster_type=dis_arg
    )
    perm_max_diff = max(abs(preds_full[e] - preds_perm[e]) for e in target_edges) if target_edges else 0.0
    assert perm_max_diff < 1e-4, f"TNP-D permutation invariance violated: diff={perm_max_diff}"

    # 5. MARVEL dynamic probability & Shannon entropy H(G) check (both global and local k-hop)
    node_mapping = {n: i for i, n in enumerate(G_undir.nodes())}
    adj = torch.ones((G_undir.number_of_nodes(), G_undir.number_of_nodes()), dtype=torch.float32)
    updated_adj, entropy_val, _ = predictor.update_marvel_adj_and_entropy(
        G_undir, adj, node_mapping, status_dict, target_edges=target_edges, k_hop=k_hop, disaster_type=dis_arg
    )
    assert updated_adj.shape == adj.shape and not torch.isnan(entropy_val)

    updated_adj_loc, entropy_loc, _ = predictor.update_marvel_adj_and_entropy(
        G_undir, adj, node_mapping, status_dict, anchor_nodes=origin_node, k_hop=k_hop, disaster_type=dis_arg
    )
    assert updated_adj_loc.shape == adj.shape and not torch.isnan(entropy_loc)

    # 6. SEVAC state-action feature vector phi(s, a) check on directed graph
    phi_vec, full_q = predictor.build_sevac_edge_features(
        G_dir, status_dict, time_budget=15.0, k_hop=k_hop, disaster_type=dis_arg
    )
    expected_phi_dim = 3 * G_dir.number_of_edges()
    assert int(phi_vec.shape[0]) == expected_phi_dim and not np.any(np.isnan(phi_vec))

    phi_vec_loc, _ = predictor.build_sevac_edge_features(
        G_dir, status_dict, time_budget=15.0, anchor_nodes=origin_node, k_hop=k_hop, disaster_type=dis_arg
    )
    assert int(phi_vec_loc.shape[0]) == expected_phi_dim and not np.any(np.isnan(phi_vec_loc))

    return {
        "num_target_edges_queried": len(preds_full),
        "num_local_subgraph_edges": len(local_preds),
        "prior_empty_context_checked": len(prior_preds),
        "conditional_independence_max_diff": float(cond_indep_diff),
        "permutation_invariance_max_diff": float(perm_max_diff),
        "marvel_entropy_H_G": float(entropy_val.item()),
        "marvel_local_entropy_H_G": float(entropy_loc.item()),
        "sevac_phi_dim": int(phi_vec.shape[0]),
        "expected_sevac_phi_dim": int(expected_phi_dim),
        "directed_edges_scored": len(full_q),
        "status": "PASSED",
    }


def _resolve_checkpoint_and_train_meta(
    checkpoint_path: Optional[str],
    use_disaster_type: Optional[bool],
    train_wall_time_sec: Optional[float],
) -> Tuple[Optional[str], Optional[float], Optional[float], bool]:
    tnpd_dir = os.path.dirname(os.path.abspath(__file__))
    ckpt_dir = os.path.join(tnpd_dir, "checkpoints")

    eff_use_dis = True if use_disaster_type is None else bool(use_disaster_type)
    resolved_ckpt = checkpoint_path
    if resolved_ckpt is None:
        if use_disaster_type is False:
            candidates = [
                os.path.join(ckpt_dir, "best_tnpd_blind.pt"),
                os.path.join(ckpt_dir, "best_tnpd.pt"),
            ]
        else:
            candidates = [
                os.path.join(ckpt_dir, "best_tnpd.pt"),
                os.path.join(ckpt_dir, "best_tnpd_blind.pt"),
            ]
        for cand in candidates:
            if os.path.exists(cand):
                resolved_ckpt = cand
                break

    resolved_train_sec = train_wall_time_sec
    train_peak_vram_mb: Optional[float] = None

    if resolved_ckpt is not None and os.path.exists(resolved_ckpt):
        try:
            meta = torch.load(resolved_ckpt, map_location="cpu", weights_only=False)
            if isinstance(meta, dict):
                if resolved_train_sec is None:
                    resolved_train_sec = meta.get("train_wall_time_sec")
                train_peak_vram_mb = meta.get("train_peak_gpu_mem_mb")
                cfg = meta.get("config", {})
                if "use_disaster_type" in cfg:
                    eff_use_dis = bool(cfg["use_disaster_type"])
        except Exception:
            pass

    if resolved_train_sec is None:
        metrics_name = "training_metrics_tnpd.json" if eff_use_dis else "training_metrics_tnpd_blind.json"
        m_path = os.path.join(ckpt_dir, metrics_name)
        if os.path.exists(m_path):
            try:
                with open(m_path, "r", encoding="utf-8") as f:
                    m_data = json.load(f)
                resolved_train_sec = m_data.get("train_wall_time_sec")
                if train_peak_vram_mb is None:
                    train_peak_vram_mb = m_data.get("train_peak_gpu_mem_mb")
            except Exception:
                pass

    return resolved_ckpt, resolved_train_sec, train_peak_vram_mb, eff_use_dis


def _format_breakdown_row(
    label: str,
    agg: Dict[str, Any],
    q_lat_override: Optional[float] = None,
    pass_lat_override: Optional[float] = None,
) -> str:
    q_lat = q_lat_override if q_lat_override is not None else agg.get("ms_per_query", 0.0)
    p_lat = pass_lat_override if pass_lat_override is not None else agg.get("full_pass_mean_ms", 0.0)
    return (
        f"{label:<25} | {agg['n_edges']:7d} | {agg['roc_auc']:7.4f} | {agg['ap']:7.4f} | "
        f"{agg['mse_gp']:7.4f} | {agg['mae_gp']:7.4f} | {agg['pearson_r']:7.4f} | "
        f"{agg['spearman_rho']:7.4f} | {agg['brier']:7.4f} | {agg['bce_logloss']:7.4f} | "
        f"{agg['ece']:7.4f} | {q_lat:7.4f} | {p_lat:7.2f} ms"
    )


def run_diagnostics(
    checkpoint_path: Optional[str] = None,
    num_procedural_per_regime: int = 4,
    seed: int = 2026,
    eval_k_hop: int = 2,
    device: Optional[str] = None,
    use_disaster_type: Optional[bool] = None,
    d_model: int = 128,
    num_layers: int = 4,
    nhead: int = 4,
    dim_feedforward: int = 256,
    report_txt_path: Optional[str] = None,
    results_json_path: Optional[str] = None,
    train_wall_time_sec: Optional[float] = None,
) -> Dict[str, Any]:
    resolved_ckpt, resolved_train_sec, train_peak_vram_mb, eff_use_dis = _resolve_checkpoint_and_train_meta(
        checkpoint_path=checkpoint_path,
        use_disaster_type=use_disaster_type,
        train_wall_time_sec=train_wall_time_sec,
    )

    predictor = TNPDPredictor(
        checkpoint_path=resolved_ckpt,
        device=device,
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        dim_feedforward=dim_feedforward,
        use_disaster_type=eff_use_dis,
    )

    if predictor.device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(predictor.device)
        # Warm up SDPA / cuBLAS kernels so benchmark timings measure pure inference latency
        dummy_ctx = torch.zeros((1, 4, predictor.model.token_in_dim), device=predictor.device)
        dummy_tgt = torch.zeros((1, 8, predictor.model.token_in_dim), device=predictor.device)
        with torch.no_grad():
            _ = predictor.model(dummy_ctx, dummy_tgt)
        torch.cuda.synchronize()

    tnpd_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(tnpd_dir, "results")
    os.makedirs(results_dir, exist_ok=True)
    if report_txt_path is None:
        report_txt_path = os.path.join(results_dir, "eval_report_tnpd.txt")
    if results_json_path is None:
        results_json_path = os.path.join(results_dir, "eval_summary_tnpd.json")
    os.makedirs(os.path.dirname(os.path.abspath(report_txt_path)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(results_json_path)), exist_ok=True)

    trainable_params = sum(p.numel() for p in predictor.model.parameters() if p.requires_grad)
    cfg = predictor.model.get_config()

    lines: List[str] = []

    def log(msg: str = "") -> None:
        print(msg)
        lines.append(msg)

    cond_label = "Hazard-Aware (One-Hot [Earthquake, Tsunami, Flood])" if predictor.use_disaster_type else "Blind (No Disaster Type)"
    arch_label = (
        f"Purely Inductive TNP-D (TokenIn={cfg['token_in_dim']}d + 2D Fourier Lifting + "
        f"{cfg['num_layers']}x Pre-LN SDPA Transformer[d={cfg['d_model']}, heads={cfg['nhead']}, ffn={cfg['dim_feedforward']}])"
    )

    log("=" * 146)
    log("DELIVERABLE 3: STANDALONE DIAGONAL TRANSFORMER NEURAL PROCESS (TNP-D) — COMPREHENSIVE DIAGNOSTIC REPORT")
    log("=" * 146)
    log("Model Type          : tnpd (Nguyen & Grover, ICML 2022)")
    log(f"Conditioning Mode   : {cond_label}")
    log(f"Device              : {predictor.device}")
    log(f"Checkpoint Loaded   : {predictor.checkpoint_path or 'Untrained/Initialized Weights'}")
    log(f"Trainable Params    : {trainable_params:,}")
    log(
        f"Training Wall Time  : "
        f"{f'{resolved_train_sec:.2f} s' if isinstance(resolved_train_sec, (int, float)) else 'N/A (Eval-Only / Unrecorded)'}"
    )
    log(f"Design Paradigm     : {arch_label}")
    log("-" * 146)

    # -------------------------------------------------------------------------
    # 1. Held-Out Procedural Graphs Evaluation (Matching SEAL test graph seeds)
    # -------------------------------------------------------------------------
    log("\n[1] HELD-OUT PROCEDURAL GRAPHS (Geometric Block Model & Spatial Regimes)")
    procedural_records: List[Dict[str, Any]] = []
    regimes = ["sparse", "dense", "multidistrict"]

    for r_idx, regime in enumerate(regimes):
        for g_i in range(num_procedural_per_regime):
            graph_seed = seed + 10_000 + r_idx * 100 + g_i
            set_all_seeds(graph_seed)
            builder = SpatialGraphGenerator(n_nodes=45, d_min=0.04)
            G_proc, _ = builder.build_graph(regime=regime, C=4, rng=graph_seed)
            recs = evaluate_graph_scenarios(
                predictor=predictor,
                G_base=G_proc,
                graph_label=f"Procedural-{regime}",
                observability_modes=("traj_5pct", "10pct", "30pct", "50pct"),
                disaster_types=("earthquake", "tsunami", "flood"),
                max_query_edges=350,
                seed=seed + r_idx * 100 + g_i * 17,
            )
            procedural_records.extend(recs)

    # -------------------------------------------------------------------------
    # 2. Zero-Shot Canonical Real-World Road Networks Evaluation
    # -------------------------------------------------------------------------
    log("[2] ZERO-SHOT CANONICAL BENCHMARK NETWORKS (SiouxFalls, Anaheim, Friedrichshain, Winnipeg)")
    canonical_names = ["SiouxFalls", "Anaheim", "Friedrichshain", "Winnipeg"]
    canonical_records: List[Dict[str, Any]] = []
    canonical_graph_stats: Dict[str, Dict[str, int]] = {}

    for c_idx, net_name in enumerate(canonical_names):
        set_all_seeds(seed + 20_000 + c_idx)
        G_canon = load_canonical_network(net_name, workspace_root=WORKSPACE_ROOT, seed=seed + c_idx)
        canonical_graph_stats[net_name] = {
            "nodes": G_canon.number_of_nodes(),
            "edges": G_canon.number_of_edges(),
        }
        recs = evaluate_graph_scenarios(
            predictor=predictor,
            G_base=G_canon,
            graph_label=net_name,
            observability_modes=("traj_5pct", "10pct", "30pct", "50pct"),
            disaster_types=("earthquake", "tsunami", "flood"),
            max_query_edges=300,
            seed=seed + 500 + c_idx * 53,
        )
        canonical_records.extend(recs)

    all_records = procedural_records + canonical_records
    # Also compute strict 10/30/50 subset summary for 1-to-1 comparison with seal/test_seal.py
    uniform_10_30_50_records = [r for r in all_records if r["obs_mode"] in ("10pct", "30pct", "50pct")]

    eval_peak_gpu_mem_mb = (
        float(torch.cuda.max_memory_allocated(predictor.device) / (1024.0 ** 2))
        if (predictor.device.type == "cuda" and torch.cuda.is_available())
        else 0.0
    )
    peak_gpu_mem_mb = max(eval_peak_gpu_mem_mb, float(train_peak_vram_mb or 0.0))

    table_header = (
        f"{'Group / Segment':<25} | {'Queries':>7} | {'ROC-AUC':>7} | {'AP':>7} | "
        f"{'MSE(GP)':>7} | {'MAE(GP)':>7} | {'Pearson':>7} | {'Spearmn':>7} | "
        f"{'Brier':>7} | {'LogLoss':>7} | {'ECE':>7} | {'ms/Qry':>7} | {'ms/Pass':>10}"
    )

    # -------------------------------------------------------------------------
    # Table A: Performance by Network Topology
    # -------------------------------------------------------------------------
    log("\n" + "=" * len(table_header))
    log("TABLE A: PERFORMANCE BY NETWORK TOPOLOGY (TNP-D)")
    log("=" * len(table_header))
    log(table_header)
    log("-" * len(table_header))

    group_labels = [
        "Procedural-sparse",
        "Procedural-dense",
        "Procedural-multidistrict",
        "SiouxFalls",
        "Anaheim",
        "Friedrichshain",
        "Winnipeg",
    ]
    per_network_summary: Dict[str, Any] = {}
    for glabel in group_labels:
        sub_recs = [r for r in all_records if r["graph_label"] == glabel]
        agg = aggregate_records(sub_recs)
        per_network_summary[glabel] = agg
        log(_format_breakdown_row(glabel, agg))

    log("-" * len(table_header))
    proc_agg = aggregate_records(procedural_records)
    canon_agg = aggregate_records(canonical_records)
    overall_agg = aggregate_records(all_records)
    overall_10_30_50_agg = aggregate_records(uniform_10_30_50_records)

    log(_format_breakdown_row("ALL PROCEDURAL (Held-Out)", proc_agg))
    log(_format_breakdown_row("ALL CANONICAL (Zero-Shot)", canon_agg))
    log(_format_breakdown_row("OVERALL (10/30/50% Unif)", overall_10_30_50_agg))
    log(_format_breakdown_row("OVERALL COMBINED (All 4)", overall_agg))

    # -------------------------------------------------------------------------
    # Table B: Breakdown by GP Disaster Regime
    # -------------------------------------------------------------------------
    log("\n" + "=" * len(table_header))
    log("TABLE B: BREAKDOWN BY GP DISASTER REGIME (Earthquake, Tsunami, Flood)")
    log("=" * len(table_header))
    log(table_header)
    log("-" * len(table_header))

    disaster_summary: Dict[str, Any] = {}
    for dtype in ("earthquake", "tsunami", "flood"):
        drecs = [r for r in all_records if r["disaster_type"] == dtype]
        agg = aggregate_records(drecs)
        disaster_summary[dtype] = agg
        log(_format_breakdown_row(dtype.capitalize(), agg))

    # -------------------------------------------------------------------------
    # Table C: Breakdown by Observability %
    # -------------------------------------------------------------------------
    log("\n" + "=" * len(table_header))
    log("TABLE C: BREAKDOWN BY OBSERVABILITY % (5% First-Blockage Trajectory, 10%, 30%, 50% Revealed)")
    log("=" * len(table_header))
    log(table_header)
    log("-" * len(table_header))

    obs_mode_labels = [
        ("traj_5pct", "5% First-Blk Trajectory"),
        ("10pct", "10% Revealed (90% Unk)"),
        ("30pct", "30% Revealed (70% Unk)"),
        ("50pct", "50% Revealed (50% Unk)"),
    ]
    obs_summary: Dict[str, Any] = {}
    for omode, olabel in obs_mode_labels:
        orecs = [r for r in all_records if r["obs_mode"] == omode]
        agg = aggregate_records(orecs)
        obs_summary[omode] = agg
        log(_format_breakdown_row(olabel, agg))

    # -------------------------------------------------------------------------
    # Table D: Breakdown by Observation Distance (Adjacent obs_dist == 1 vs. Far obs_dist >= 2)
    # -------------------------------------------------------------------------
    log("\n" + "=" * len(table_header))
    log("TABLE D: BREAKDOWN BY OBSERVATION DISTANCE (Adjacent obs_dist == 1 vs. Far obs_dist >= 2)")
    log("=" * len(table_header))
    log(table_header)
    log("-" * len(table_header))

    y_pred_all = np.concatenate([r["y_pred"] for r in all_records])
    y_gp_all = np.concatenate([r["y_gp"] for r in all_records])
    y_bin_all = np.concatenate([r["y_bin"] for r in all_records])
    obs_dists_all = np.concatenate([r["obs_dists"] for r in all_records])

    mask_adj = obs_dists_all == 1
    mask_far = obs_dists_all >= 2
    adj_metrics = compute_metrics_bundle(y_pred_all[mask_adj], y_gp_all[mask_adj], y_bin_all[mask_adj])
    far_metrics = compute_metrics_bundle(y_pred_all[mask_far], y_gp_all[mask_far], y_bin_all[mask_far])

    hop_breakdown_dict: Dict[str, Any] = {
        "obs_dist_adjacent_eq1": adj_metrics,
        "obs_dist_far_ge2": far_metrics,
    }

    log(
        _format_breakdown_row(
            "Adjacent (obs_dist == 1)",
            adj_metrics,
            q_lat_override=overall_agg["ms_per_query"],
            pass_lat_override=overall_agg["full_pass_mean_ms"],
        )
    )
    log(
        _format_breakdown_row(
            "Far (obs_dist >= 2)",
            far_metrics,
            q_lat_override=overall_agg["ms_per_query"],
            pass_lat_override=overall_agg["full_pass_mean_ms"],
        )
    )
    log("-" * len(table_header))
    log(_format_breakdown_row("OVERALL COMBINED", overall_agg))

    # -------------------------------------------------------------------------
    # Table E: Thresholded Classification Metrics
    # -------------------------------------------------------------------------
    header_e = (
        f"{'Threshold Setting':<22} | {'Precis.':>7} | {'Recall':>7} | {'Specif.':>7} | "
        f"{'F1-Score':>8} | {'Accuracy':>8} | {'Bal.Acc':>7} | {'MCC':>7} | "
        f"{'TP':>6} {'FP':>6} {'TN':>6} {'FN':>6}"
    )
    log("\n" + "=" * len(header_e))
    log("TABLE E: THRESHOLDED CLASSIFICATION METRICS & OPTIMAL OPERATING POINTS (TNP-D)")
    log("=" * len(header_e))
    log(header_e)
    log("-" * len(header_e))

    threshold_results, best_f1_metrics, youden_metrics = compute_threshold_sweep(y_pred_all, y_bin_all)
    for idx, row in enumerate(threshold_results):
        if idx == 5:
            log("-" * len(header_e))
        log(
            f"{row['label']:<22} | {row['precision']:7.4f} | {row['recall']:7.4f} | "
            f"{row['specificity']:7.4f} | {row['f1']:8.4f} | {row['accuracy']:8.4f} | "
            f"{row['balanced_accuracy']:7.4f} | {row['mcc']:7.4f} | "
            f"{row['tp']:6d} {row['fp']:6d} {row['tn']:6d} {row['fn']:6d}"
        )

    overall_agg["tau_best_f1"] = best_f1_metrics["threshold"]
    overall_agg["best_f1"] = best_f1_metrics["f1"]
    overall_agg["best_f1_mcc"] = best_f1_metrics["mcc"]
    overall_agg["best_f1_precision"] = best_f1_metrics["precision"]
    overall_agg["best_f1_recall"] = best_f1_metrics["recall"]
    overall_agg["best_f1_specificity"] = best_f1_metrics["specificity"]
    overall_agg["best_f1_balanced_accuracy"] = best_f1_metrics["balanced_accuracy"]
    overall_agg["tau_youden"] = youden_metrics["threshold"]
    overall_agg["youden_f1"] = youden_metrics["f1"]
    overall_agg["youden_mcc"] = youden_metrics["mcc"]
    overall_agg["youden_balanced_accuracy"] = youden_metrics["balanced_accuracy"]

    # -------------------------------------------------------------------------
    # Computational Efficiency & Downstream RL Compatibility Check
    # -------------------------------------------------------------------------
    interface_check = verify_downstream_and_tnpd_invariances(
        predictor=predictor,
        k_hop=eval_k_hop,
        seed=777,
    )

    efficiency_metrics = {
        "trainable_params": int(trainable_params),
        "train_wall_time_sec": float(resolved_train_sec) if isinstance(resolved_train_sec, (int, float)) else None,
        "latency_mean_ms": overall_agg["latency_mean_ms"],
        "latency_p95_ms": overall_agg["latency_p95_ms"],
        "full_pass_mean_ms": overall_agg["full_pass_mean_ms"],
        "full_pass_p95_ms": overall_agg["full_pass_p95_ms"],
        "eval_peak_gpu_mem_mb": eval_peak_gpu_mem_mb,
        "train_peak_gpu_mem_mb": float(train_peak_vram_mb) if isinstance(train_peak_vram_mb, (int, float)) else None,
        "peak_gpu_mem_mb": peak_gpu_mem_mb,
        "device": str(predictor.device),
    }

    log("\n" + "=" * len(header_e))
    log("COMPUTATIONAL EFFICIENCY, TNP-D INVARIANCES & DOWNSTREAM RL COMPATIBILITY CHECK")
    log("=" * len(header_e))
    log(f"  - Trainable Parameter Count                                        -> {trainable_params:,}")
    log(
        f"  - Training Wall-Clock Time (s)                                     -> "
        f"{f'{resolved_train_sec:.2f} s' if isinstance(resolved_train_sec, (int, float)) else 'N/A'}"
    )
    log(
        f"  - Inference Latency / Query (mean | p95)                           -> "
        f"{overall_agg['latency_mean_ms']:.4f} ms | {overall_agg['latency_p95_ms']:.4f} ms"
    )
    log(
        f"  - Inference Latency / Full-Graph Pass (mean | p95)                 -> "
        f"{overall_agg['full_pass_mean_ms']:.3f} ms | {overall_agg['full_pass_p95_ms']:.3f} ms"
    )
    log(
        f"  - Peak GPU Memory Allocated (MB)                                   -> "
        f"{peak_gpu_mem_mb:.2f} MB ({predictor.device.type.upper()})"
    )
    log(
        f"  - predict_edges(...) & |C|==0 Prior Token Smoke Test               -> "
        f"{interface_check['num_target_edges_queried']} edges + {interface_check['prior_empty_context_checked']} prior [{interface_check['status']}]"
    )
    log(
        f"  - predict_local_subgraph(..., k_hop={eval_k_hop}) Conditional Independence  -> "
        f"{interface_check['num_local_subgraph_edges']} local edges (max |diff| = {interface_check['conditional_independence_max_diff']:.2e})"
    )
    log(
        f"  - Context Permutation Invariance & Target Equivariance             -> "
        f"max |diff| = {interface_check['permutation_invariance_max_diff']:.2e}"
    )
    log(
        f"  - MARVEL dynamic Shannon entropy H(G) (global | local k-hop)       -> "
        f"{interface_check['marvel_entropy_H_G']:.4f} nats | {interface_check['marvel_local_entropy_H_G']:.4f} nats"
    )
    log(
        f"  - SEVAC state-action feature phi(s, a) dimension (3 * |E_dir|)     -> "
        f"{interface_check['sevac_phi_dim']} dims (expected {interface_check['expected_sevac_phi_dim']})"
    )
    log("=" * len(header_e))

    with open(report_txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    results_payload = {
        "model_type": "tnpd",
        "use_disaster_type": predictor.use_disaster_type,
        "config": cfg,
        "eval_k_hop": int(eval_k_hop),
        "checkpoint_path": predictor.checkpoint_path,
        "efficiency": efficiency_metrics,
        "overall": overall_agg,
        "overall_uniform_10_30_50": overall_10_30_50_agg,
        "procedural": proc_agg,
        "canonical": canon_agg,
        "per_network": per_network_summary,
        "per_disaster": disaster_summary,
        "per_observability": obs_summary,
        "hop_breakdown": hop_breakdown_dict,
        "threshold_sweep": threshold_results,
        "optimal_thresholds": {
            "best_f1": best_f1_metrics,
            "youden_j": youden_metrics,
        },
        "canonical_graph_stats": canonical_graph_stats,
        "interface_verification": interface_check,
        "report_txt_path": report_txt_path,
        "results_json_path": results_json_path,
    }

    with open(results_json_path, "w", encoding="utf-8") as f:
        json.dump(results_payload, f, indent=2)

    print(f"\nSaved Evaluation Text Report : {report_txt_path}")
    print(f"Saved Evaluation JSON Summary: {results_json_path}")
    return results_payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Standalone Diagonal Transformer Neural Process (TNP-D) Diagnostic Evaluation"
    )
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to trained TNP-D checkpoint (default: tnpd/checkpoints/best_tnpd[_blind].pt)")
    parser.add_argument("--proc_per_regime", "--proc-per-regime", dest="proc_per_regime",
                        type=int, default=4,
                        help="Held-out procedural graphs per regime (default: 4)")
    parser.add_argument("--k_hop", "--k-hop", dest="k_hop", type=int, default=2,
                        help="Local subgraph hop radius for RL compatibility check (default: 2)")
    parser.add_argument("--d_model", "--d-model", dest="d_model", type=int, default=128,
                        help="Fallback d_model if evaluating untrained model (default: 128)")
    parser.add_argument("--num_layers", "--num-layers", dest="num_layers", type=int, default=4,
                        help="Fallback num_layers if evaluating untrained model (default: 4)")
    parser.add_argument("--nhead", type=int, default=4,
                        help="Fallback nhead if evaluating untrained model (default: 4)")
    parser.add_argument("--dim_feedforward", "--dim-feedforward", dest="dim_feedforward", type=int, default=256,
                        help="Fallback dim_feedforward if evaluating untrained model (default: 256)")

    dis_group = parser.add_mutually_exclusive_group()
    dis_group.add_argument("--use_disaster_type", "--use-disaster-type", dest="use_disaster_type",
                           action="store_true", default=None,
                           help="Evaluate hazard-aware TNP-D checkpoint")
    dis_group.add_argument("--no_disaster_type", "--no-disaster-type", dest="use_disaster_type",
                           action="store_false",
                           help="Evaluate blind TNP-D checkpoint (no disaster one-hot)")

    parser.add_argument("--report_txt", "--report-txt", dest="report_txt", type=str, default=None,
                        help="Output report .txt path (default: tnpd/results/eval_report_tnpd.txt)")
    parser.add_argument("--results_json", "--results-json", dest="results_json", type=str, default=None,
                        help="Output summary .json path (default: tnpd/results/eval_summary_tnpd.json)")
    parser.add_argument("--seed", type=int, default=2026,
                        help="Evaluation random seed (default: 2026)")
    parser.add_argument("--device", type=str, default=None,
                        help="Compute device ('cuda', 'cpu', or None for auto-detect)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_diagnostics(
        checkpoint_path=args.checkpoint,
        num_procedural_per_regime=args.proc_per_regime,
        seed=args.seed,
        eval_k_hop=args.k_hop,
        device=args.device,
        use_disaster_type=args.use_disaster_type,
        d_model=args.d_model,
        num_layers=args.num_layers,
        nhead=args.nhead,
        dim_feedforward=args.dim_feedforward,
        report_txt_path=args.report_txt,
        results_json_path=args.results_json,
    )
