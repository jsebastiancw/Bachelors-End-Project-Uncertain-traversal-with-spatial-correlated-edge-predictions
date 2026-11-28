"""
seal/test_seal.py
Deliverable 2: Standalone Testing & Comprehensive Literature-Backed Diagnostic Script
for Inductive SEAL (`seal`, GINEConv) and Edge-Aware GATv2 (`gatv2`, GATv2Conv).

Evaluates the frozen inductive spatial blockage model zero-shot on:
  1. Held-out procedural GBM/spatial graphs ('sparse', 'dense', 'multidistrict')
     across 'earthquake', 'tsunami', and 'flood' GP hazard fields.
  2. Canonical transportation benchmark networks ('SiouxFalls', 'Anaheim',
     'Friedrichshain', 'Winnipeg') under simulated GP disasters.

Computes and reports comprehensive literature metrics:
  1. Ranking & Discrimination: ROC-AUC, Average Precision (AP / PR-AUC).
  2. Continuous Risk & Calibration: MSE(GP), MAE(GP), Pearson r, Spearman rho,
     Brier Score, Binary Cross-Entropy (Log-Loss), and 10-bin ECE.
  3. Thresholded Classification (Table E): Precision, Recall (TPR), Specificity (TNR),
     F1-Score, Accuracy, Balanced Accuracy, MCC, and Confusion Matrix (TP, FP, TN, FN)
     at tau in {0.30, 0.40, 0.50, 0.60, 0.70} plus tau_best_F1 and tau_youden.
  4. Diagnostic Breakdown Tables: Table A (Network Topology), Table B (GP Disaster Regime),
     Table C (Observability %), Table D (Observation Distance: Adjacent vs. Far).
  5. Computational Efficiency & Downstream Verification: Trainable Parameters,
     Training Wall-Clock Time (s), Latency/Query mean & p95 (ms), Peak GPU Memory (MB),
     and MARVEL / SEVAC interface checks.
"""

import os
import sys
import json
import time
import math
import random
import argparse
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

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
from seal.model import (
    STATUS_CLEAR,
    STATUS_BLOCKED,
    STATUS_UNKNOWN,
    SEALPredictor,
    predict_edges as predict_edges_seal,
    prepare_spatial_graph,
    load_canonical_network,
    normalize_edge_status_dict,
)
from seal.model_gatv2 import (
    SEALGatv2Predictor,
    predict_edges as predict_edges_gatv2,
)


def set_all_seeds(seed: int = 2026):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_ece_10bin(y_pred: np.ndarray, y_bin: np.ndarray, n_bins: int = 10) -> float:
    """
    Computes 10-bin uniform Expected Calibration Error (ECE) over [0, 1]
    comparing mean predicted blockage probability q_hat_e against empirical
    blockage frequency B_e in each uniform bin (Guo et al., ICML 2017;
    Niculescu-Mizil & Caruana, ICML 2005).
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
    """
    Computes Pearson r and Spearman rho between predicted probabilities q_hat_e
    and true continuous GP probabilities q_e^GP, safely handling degenerate variance.
    """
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
    """
    Computes comprehensive threshold-free ranking, continuous GP surrogate,
    and binary probability calibration metrics.
    """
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
    """
    Computes full confusion matrix and classification metrics at threshold `tau`.
    """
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
    """
    Finds:
      1. `tau_best_F1`: threshold maximizing binary F1-score.
      2. `tau_youden`: threshold maximizing Youden's J = Sensitivity (TPR) + Specificity (TNR) - 1.
    """
    if len(y_pred) == 0 or len(np.unique(y_bin)) < 2:
        return 0.50, 0.50

    # Optimal F1 threshold via exact precision-recall curve breakpoints
    prec, rec, pr_thresh = precision_recall_curve(y_bin, y_pred)
    if len(pr_thresh) > 0:
        f1_scores = (2.0 * prec[:-1] * rec[:-1]) / np.maximum(prec[:-1] + rec[:-1], 1e-12)
        best_f1_idx = int(np.argmax(f1_scores))
        tau_best_f1 = float(np.clip(pr_thresh[best_f1_idx], 0.0, 1.0))
    else:
        tau_best_f1 = 0.50

    # Optimal Youden's J threshold via exact ROC curve breakpoints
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
    """
    Evaluates fixed thresholds tau in {0.30, 0.40, 0.50, 0.60, 0.70} plus
    `tau_best_F1` and `tau_youden`.
    """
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
    observed_edges: Sequence[Tuple[int, int]],
    target_edges: Sequence[Tuple[int, int]],
) -> List[int]:
    """
    Computes topological observation distance `obs_dist` from each target edge e = (u, v)
    to the nearest observed edge in `observed_edges`:
      - obs_dist == 1: Target edge is Adjacent (shares at least one endpoint with an observed edge).
      - obs_dist >= 2: Target edge is Far (neither u nor v has an incident observed edge).
    """
    obs_nodes = set()
    for u, v in observed_edges:
        obs_nodes.add(u)
        obs_nodes.add(v)

    if not obs_nodes:
        return [2 for _ in target_edges]

    # Exact multi-source BFS from all observed-edge endpoints
    node_dists: Dict[int, int] = {n: 0 for n in obs_nodes}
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
    predictor: Union[SEALPredictor, SEALGatv2Predictor],
    G_base: nx.Graph,
    graph_label: str,
    observability_rates: Sequence[float] = (0.10, 0.30, 0.50),
    disaster_types: Sequence[str] = ("earthquake", "tsunami", "flood"),
    eval_k_hop: int = 2,
    max_query_edges: int = 350,
    seed: int = 101,
    batch_size: int = 256,
    max_sub_nodes: Optional[int] = 150,
) -> List[Dict[str, Any]]:
    """
    Runs simulated GP disasters on `G_base`, masks edges according to
    `observability_rates` (10%, 30%, 50% revealed -> 90%, 70%, 50% unknown),
    and evaluates `predictor.predict_edges(..., k_hop=eval_k_hop)` deterministically.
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
        # Seed global np.random right before Bernoulli realization so every model sees identical B_e
        np.random.seed((scenario_seed * 131 + 17) % (2**31 - 1))
        sample_gp_disaster_realization(G, max_resamples=300, allow_relaxation=True)

        all_edges = list(G.edges())
        n_total = len(all_edges)
        if n_total < 4:
            continue

        for obs_rate in observability_rates:
            n_obs = max(1, min(n_total - 1, int(round(obs_rate * n_total))))
            perm = rng.permutation(n_total)
            obs_idx_set = set(perm[:n_obs].tolist())

            edge_status_dict: Dict[Tuple[int, int], int] = {}
            observed_edges: List[Tuple[int, int]] = []
            unobserved_edges: List[Tuple[int, int]] = []

            for idx, e in enumerate(all_edges):
                u, v = e
                b_e = int(G.edges[u, v].get("is_blocked", 0))
                if idx in obs_idx_set:
                    edge_status_dict[e] = STATUS_BLOCKED if b_e == 1 else STATUS_CLEAR
                    observed_edges.append(e)
                else:
                    edge_status_dict[e] = STATUS_UNKNOWN
                    unobserved_edges.append(e)

            if len(unobserved_edges) > max_query_edges:
                sel = rng.choice(len(unobserved_edges), size=max_query_edges, replace=False)
                target_edges = [unobserved_edges[i] for i in sel]
            else:
                target_edges = unobserved_edges

            obs_dists = compute_hop_distance_to_observed(G, observed_edges, target_edges)
            y_gp = np.array([float(G.edges[u, v]["blockage_prob"]) for u, v in target_edges], dtype=np.float64)
            y_bin = np.array([int(G.edges[u, v]["is_blocked"]) for u, v in target_edges], dtype=np.int64)

            if predictor.device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            pred_dict = predictor.predict_edges(
                nx_graph=G,
                edge_status_dict=edge_status_dict,
                target_edges=target_edges,
                k_hop=eval_k_hop,
                batch_size=batch_size,
                max_sub_nodes=max_sub_nodes,
            )

            if predictor.device.type == "cuda":
                torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            ms_per_query = elapsed_ms / max(1, len(target_edges))

            y_pred = np.array([pred_dict[e] for e in target_edges], dtype=np.float64)

            records.append({
                "graph_label": graph_label,
                "disaster_type": d_type,
                "obs_rate": float(obs_rate),
                "k_hop": int(eval_k_hop),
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
        empty["avg_batch_ms"] = 0.0
        return empty

    y_pred = np.concatenate([r["y_pred"] for r in records])
    y_gp = np.concatenate([r["y_gp"] for r in records])
    y_bin = np.concatenate([r["y_bin"] for r in records])
    total_ms = sum(r["elapsed_ms"] for r in records)
    total_q = sum(r["n_queries"] for r in records)
    per_call_q_ms = np.array([r["ms_per_query"] for r in records], dtype=np.float64)

    bundle = compute_metrics_bundle(y_pred, y_gp, y_bin)
    mean_lat = float(total_ms / max(1, total_q))
    p95_lat = float(np.percentile(per_call_q_ms, 95)) if len(per_call_q_ms) > 0 else 0.0

    bundle["ms_per_query"] = mean_lat
    bundle["latency_mean_ms"] = mean_lat
    bundle["latency_p95_ms"] = p95_lat
    bundle["avg_batch_ms"] = float(np.mean([r["elapsed_ms"] for r in records]))
    return bundle


def verify_downstream_interfaces(
    predictor: Union[SEALPredictor, SEALGatv2Predictor],
    model_type: str = "seal",
    k_hop: int = 2,
    seed: int = 777,
) -> Dict[str, Any]:
    """
    Verifies zero-friction API compatibility with:
      1. Top-level `predict_edges(nx_graph, edge_status_dict, target_edges, k_hop=...)`
      2. MARVEL dynamic adjacency matrix & graph entropy H(G) update
      3. SEVAC state-action feature vector phi(s, a) builder
    """
    set_all_seeds(seed)
    builder = SpatialGraphGenerator(n_nodes=35, d_min=0.04)
    G_undir, G_dir = builder.build_graph(regime="multidistrict", C=4)
    G_undir, _ = set_disaster_type(G_undir, disaster_type="earthquake", seed=seed)
    sample_gp_disaster_realization(G_undir)

    all_edges = list(G_undir.edges())
    status_dict = {
        e: (STATUS_CLEAR if idx % 2 == 0 else STATUS_UNKNOWN)
        for idx, e in enumerate(all_edges)
    }
    target_edges = [e for e, st in status_dict.items() if st == STATUS_UNKNOWN]

    # 1. Top-level functional call (both module-specific and unified)
    top_fn = predict_edges_gatv2 if model_type == "gatv2" else predict_edges_seal
    preds = top_fn(G_undir, status_dict, target_edges, k_hop=k_hop, model=predictor)
    assert isinstance(preds, dict) and len(preds) == len(target_edges)
    assert all(0.0 <= v <= 1.0 for v in preds.values())

    # Also verify `seal.model.predict_edges` accepts `SEALGatv2Predictor` interchangeably via `model=predictor`
    preds_interchangeable = predict_edges_seal(
        G_undir, status_dict, target_edges, k_hop=k_hop, model=predictor
    )
    assert len(preds_interchangeable) == len(target_edges)

    # 2. MARVEL dynamic probability & entropy H(G) update check
    node_mapping = {n: i for i, n in enumerate(G_undir.nodes())}
    adj = torch.ones((G_undir.number_of_nodes(), G_undir.number_of_nodes()), dtype=torch.float32)
    updated_adj, entropy_val, _ = predictor.update_marvel_adj_and_entropy(
        G_undir, adj, node_mapping, status_dict, target_edges=target_edges, k_hop=k_hop
    )
    assert updated_adj.shape == adj.shape

    # 3. SEVAC feature vector phi(s, a) check on directed graph
    phi_vec, full_q = predictor.build_sevac_edge_features(
        G_dir, status_dict, time_budget=15.0, k_hop=k_hop
    )
    expected_phi_dim = 3 * G_dir.number_of_edges()
    assert int(phi_vec.shape[0]) == expected_phi_dim

    return {
        "model_type": model_type,
        "k_hop": int(k_hop),
        "num_target_edges_queried": len(preds),
        "marvel_entropy_H_G": float(entropy_val.item()),
        "sevac_phi_dim": int(phi_vec.shape[0]),
        "expected_sevac_phi_dim": int(expected_phi_dim),
        "directed_edges_scored": len(full_q),
        "status": "PASSED",
    }


def _resolve_checkpoint_and_train_time(
    model_type: str,
    eval_k_hop: int,
    checkpoint_path: Optional[str],
    train_wall_time_sec: Optional[float],
) -> Tuple[Optional[str], Optional[float], Optional[float]]:
    seal_dir = os.path.dirname(os.path.abspath(__file__))
    ckpt_dir = os.path.join(seal_dir, "checkpoints")

    resolved_ckpt = checkpoint_path
    if resolved_ckpt is None:
        candidates = [
            os.path.join(ckpt_dir, f"best_{model_type}_k{eval_k_hop}.pt"),
            os.path.join(ckpt_dir, f"best_{model_type}_model.pt"),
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
        except Exception:
            pass

    if resolved_train_sec is None:
        metrics_candidates = [
            os.path.join(ckpt_dir, f"training_metrics_{model_type}_k{eval_k_hop}.json"),
            os.path.join(ckpt_dir, f"training_metrics_k{eval_k_hop}.json") if model_type == "seal" else "",
        ]
        for m_path in metrics_candidates:
            if m_path and os.path.exists(m_path):
                try:
                    with open(m_path, "r", encoding="utf-8") as f:
                        m_data = json.load(f)
                    resolved_train_sec = m_data.get("train_wall_time_sec")
                    if train_peak_vram_mb is None:
                        train_peak_vram_mb = m_data.get("train_peak_gpu_mem_mb")
                    break
                except Exception:
                    pass

    return resolved_ckpt, resolved_train_sec, train_peak_vram_mb


def _format_breakdown_row(label: str, agg: Dict[str, Any], lat_override: Optional[float] = None) -> str:
    lat_val = lat_override if lat_override is not None else agg.get("ms_per_query", 0.0)
    return (
        f"{label:<25} | {agg['n_edges']:7d} | {agg['roc_auc']:7.4f} | {agg['ap']:7.4f} | "
        f"{agg['mse_gp']:7.4f} | {agg['mae_gp']:7.4f} | {agg['pearson_r']:7.4f} | "
        f"{agg['spearman_rho']:7.4f} | {agg['brier']:7.4f} | {agg['bce_logloss']:7.4f} | "
        f"{agg['ece']:7.4f} | {lat_val:8.3f} ms"
    )


def run_diagnostics(
    checkpoint_path: Optional[str] = None,
    num_procedural_per_regime: int = 4,
    seed: int = 2026,
    eval_k_hop: int = 2,
    device: Optional[str] = None,
    batch_size: int = 256,
    max_sub_nodes: Optional[int] = 150,
    report_txt_path: Optional[str] = None,
    results_json_path: Optional[str] = None,
    model_type: str = "seal",
    heads: int = 4,
    attn_dropout: float = 0.1,
    train_wall_time_sec: Optional[float] = None,
) -> Dict[str, Any]:
    model_type = model_type.strip().lower()
    if model_type not in ("seal", "gatv2"):
        raise ValueError(f"model_type must be 'seal' or 'gatv2', got '{model_type}'.")

    eff_max_nodes = max_sub_nodes if (max_sub_nodes is not None and max_sub_nodes > 0) else None
    resolved_ckpt, resolved_train_sec, train_peak_vram_mb = _resolve_checkpoint_and_train_time(
        model_type=model_type,
        eval_k_hop=eval_k_hop,
        checkpoint_path=checkpoint_path,
        train_wall_time_sec=train_wall_time_sec,
    )

    if model_type == "seal":
        predictor: Union[SEALPredictor, SEALGatv2Predictor] = SEALPredictor(
            checkpoint_path=resolved_ckpt,
            device=device,
        )
    else:
        predictor = SEALGatv2Predictor(
            checkpoint_path=resolved_ckpt,
            device=device,
            heads=heads,
            attn_dropout=attn_dropout,
        )

    if predictor.device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(predictor.device)

    seal_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(seal_dir, "results")
    os.makedirs(results_dir, exist_ok=True)
    if report_txt_path is None:
        report_txt_path = os.path.join(results_dir, f"eval_report_{model_type}_k{eval_k_hop}.txt")
    if results_json_path is None:
        results_json_path = os.path.join(results_dir, f"eval_summary_{model_type}_k{eval_k_hop}.json")
    os.makedirs(os.path.dirname(os.path.abspath(report_txt_path)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(results_json_path)), exist_ok=True)

    trainable_params = sum(p.numel() for p in predictor.model.parameters() if p.requires_grad)

    lines: List[str] = []

    def log(msg: str = ""):
        print(msg)
        lines.append(msg)

    arch_label = (
        f"Purely Inductive SEAL (DRNL + { SEALPredictor.__module__ and '' }X={predictor.model.node_in_dim}d + E={predictor.model.edge_in_dim}d + 3x Edge-Aware GINEConv + SortPool)"
        if model_type == "seal"
        else (
            f"Purely Inductive SEAL-GATv2 (DRNL + X={predictor.model.node_in_dim}d + E={predictor.model.edge_in_dim}d + "
            f"3x Edge-Aware GATv2Conv[heads={getattr(predictor.model, 'heads', heads)}] + SortPool)"
        )
    )

    log("=" * 136)
    log(
        f"DELIVERABLE 2: STANDALONE {model_type.upper()} SPATIAL PREDICTION MODULE — "
        f"COMPREHENSIVE LITERATURE DIAGNOSTIC REPORT (k_hop={eval_k_hop})"
    )
    log("=" * 136)
    log(f"Model Type          : {model_type}")
    log(f"Device              : {predictor.device}")
    log(f"Checkpoint Loaded   : {predictor.checkpoint_path or 'Untrained/Initialized Weights'}")
    log(f"Trainable Params    : {trainable_params:,}")
    log(
        f"Training Wall Time  : "
        f"{f'{resolved_train_sec:.2f} s' if isinstance(resolved_train_sec, (int, float)) else 'N/A (Eval-Only / Unrecorded)'}"
    )
    log(f"Subgraph Config     : eval_k_hop={eval_k_hop} | max_nodes_per_subgraph={eff_max_nodes if eff_max_nodes else 'Unbounded'}")
    log(f"Design Paradigm     : {arch_label}")
    log("-" * 136)

    # -------------------------------------------------------------------------
    # 1. Held-Out Procedural Graphs Evaluation (Strictly Seeded per Graph)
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
                observability_rates=(0.10, 0.30, 0.50),
                disaster_types=("earthquake", "tsunami", "flood"),
                eval_k_hop=eval_k_hop,
                seed=seed + r_idx * 100 + g_i * 17,
                batch_size=batch_size,
                max_sub_nodes=eff_max_nodes,
            )
            procedural_records.extend(recs)

    # -------------------------------------------------------------------------
    # 2. Canonical Real-World Road Networks Evaluation (Zero-Shot Inductive)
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
            observability_rates=(0.10, 0.30, 0.50),
            disaster_types=("earthquake", "tsunami", "flood"),
            eval_k_hop=eval_k_hop,
            max_query_edges=300,
            seed=seed + 500 + c_idx * 53,
            batch_size=batch_size,
            max_sub_nodes=eff_max_nodes,
        )
        canonical_records.extend(recs)

    all_target_k = procedural_records + canonical_records

    eval_peak_gpu_mem_mb = (
        float(torch.cuda.max_memory_allocated(predictor.device) / (1024.0 ** 2))
        if (predictor.device.type == "cuda" and torch.cuda.is_available())
        else 0.0
    )
    peak_gpu_mem_mb = max(eval_peak_gpu_mem_mb, float(train_peak_vram_mb or 0.0))

    table_header = (
        f"{'Group / Segment':<25} | {'Queries':>7} | {'ROC-AUC':>7} | {'AP':>7} | "
        f"{'MSE(GP)':>7} | {'MAE(GP)':>7} | {'Pearson':>7} | {'Spearmn':>7} | "
        f"{'Brier':>7} | {'LogLoss':>7} | {'ECE':>7} | {'Lat/Query':>11}"
    )

    # -------------------------------------------------------------------------
    # Table A: Performance by Network Topology
    # -------------------------------------------------------------------------
    log("\n" + "=" * len(table_header))
    log(f"TABLE A: PERFORMANCE BY NETWORK TOPOLOGY (model={model_type}, k_hop={eval_k_hop})")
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
        sub_recs = [r for r in all_target_k if r["graph_label"] == glabel]
        agg = aggregate_records(sub_recs)
        per_network_summary[glabel] = agg
        log(_format_breakdown_row(glabel, agg))

    log("-" * len(table_header))
    proc_k_agg = aggregate_records(procedural_records)
    canon_k_agg = aggregate_records(canonical_records)
    overall_k_agg = aggregate_records(all_target_k)

    log(_format_breakdown_row("ALL PROCEDURAL (Held-Out)", proc_k_agg))
    log(_format_breakdown_row("ALL CANONICAL (Zero-Shot)", canon_k_agg))
    log(_format_breakdown_row("OVERALL COMBINED", overall_k_agg))

    # -------------------------------------------------------------------------
    # Table B: Breakdown by GP Disaster Regime
    # -------------------------------------------------------------------------
    log("\n" + "=" * len(table_header))
    log(f"TABLE B: BREAKDOWN BY GP DISASTER REGIME (model={model_type}, k_hop={eval_k_hop})")
    log("=" * len(table_header))
    log(table_header)
    log("-" * len(table_header))
    disaster_summary: Dict[str, Any] = {}
    for dtype in ("earthquake", "tsunami", "flood"):
        drecs = [r for r in all_target_k if r["disaster_type"] == dtype]
        agg = aggregate_records(drecs)
        disaster_summary[dtype] = agg
        log(_format_breakdown_row(dtype.capitalize(), agg))

    # -------------------------------------------------------------------------
    # Table C: Breakdown by Observability Percentage (10%, 30%, 50% Map Revealed)
    # -------------------------------------------------------------------------
    log("\n" + "=" * len(table_header))
    log(f"TABLE C: BREAKDOWN BY OBSERVABILITY % (10%, 30%, 50% Map Revealed, model={model_type}, k_hop={eval_k_hop})")
    log("=" * len(table_header))
    log(table_header)
    log("-" * len(table_header))
    obs_summary: Dict[str, Any] = {}
    for obs_rate in (0.10, 0.30, 0.50):
        orecs = [r for r in all_target_k if abs(r["obs_rate"] - obs_rate) < 1e-4]
        agg = aggregate_records(orecs)
        label = f"{int(obs_rate * 100)}% Revealed ({int((1 - obs_rate) * 100)}% Unk)"
        obs_summary[f"{int(obs_rate * 100)}pct"] = agg
        log(_format_breakdown_row(label, agg))

    # -------------------------------------------------------------------------
    # Table D: Breakdown by Observation Distance (Adjacent obs_dist == 1 vs. Far obs_dist >= 2)
    # -------------------------------------------------------------------------
    log("\n" + "=" * len(table_header))
    log(f"TABLE D: BREAKDOWN BY OBSERVATION DISTANCE (model={model_type}, k_hop={eval_k_hop})")
    log("=" * len(table_header))
    log(table_header)
    log("-" * len(table_header))

    y_pred_all = np.concatenate([r["y_pred"] for r in all_target_k])
    y_gp_all = np.concatenate([r["y_gp"] for r in all_target_k])
    y_bin_all = np.concatenate([r["y_bin"] for r in all_target_k])
    obs_dists_all = np.concatenate([r["obs_dists"] for r in all_target_k])

    mask_adj = obs_dists_all == 1
    mask_far = obs_dists_all >= 2
    adj_metrics = compute_metrics_bundle(y_pred_all[mask_adj], y_gp_all[mask_adj], y_bin_all[mask_adj])
    far_metrics = compute_metrics_bundle(y_pred_all[mask_far], y_gp_all[mask_far], y_bin_all[mask_far])

    hop_breakdown_dict: Dict[str, Any] = {
        "obs_dist_adjacent_eq1": adj_metrics,
        "obs_dist_far_ge2": far_metrics,
        # Backward-compatible aliases
        "obs_distance_h1": adj_metrics,
        "obs_distance_h2": far_metrics,
    }

    log(_format_breakdown_row("Adjacent (obs_dist == 1)", adj_metrics, lat_override=overall_k_agg["ms_per_query"]))
    log(_format_breakdown_row("Far (obs_dist >= 2)", far_metrics, lat_override=overall_k_agg["ms_per_query"]))
    log("-" * len(table_header))
    log(_format_breakdown_row("OVERALL COMBINED", overall_k_agg))

    # -------------------------------------------------------------------------
    # Table E: Thresholded Classification Metrics & Confusion Matrix Counts
    # -------------------------------------------------------------------------
    header_e = (
        f"{'Threshold Setting':<22} | {'Precis.':>7} | {'Recall':>7} | {'Specif.':>7} | "
        f"{'F1-Score':>8} | {'Accuracy':>8} | {'Bal.Acc':>7} | {'MCC':>7} | "
        f"{'TP':>6} {'FP':>6} {'TN':>6} {'FN':>6}"
    )
    log("\n" + "=" * len(header_e))
    log(
        f"TABLE E: THRESHOLDED CLASSIFICATION METRICS & OPTIMAL OPERATING POINTS "
        f"(model={model_type}, k_hop={eval_k_hop})"
    )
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

    # Attach optimal threshold summary directly to overall dict for downstream convenience
    overall_k_agg["tau_best_f1"] = best_f1_metrics["threshold"]
    overall_k_agg["best_f1"] = best_f1_metrics["f1"]
    overall_k_agg["best_f1_mcc"] = best_f1_metrics["mcc"]
    overall_k_agg["best_f1_precision"] = best_f1_metrics["precision"]
    overall_k_agg["best_f1_recall"] = best_f1_metrics["recall"]
    overall_k_agg["best_f1_specificity"] = best_f1_metrics["specificity"]
    overall_k_agg["best_f1_balanced_accuracy"] = best_f1_metrics["balanced_accuracy"]
    overall_k_agg["tau_youden"] = youden_metrics["threshold"]
    overall_k_agg["youden_f1"] = youden_metrics["f1"]
    overall_k_agg["youden_mcc"] = youden_metrics["mcc"]
    overall_k_agg["youden_balanced_accuracy"] = youden_metrics["balanced_accuracy"]

    # -------------------------------------------------------------------------
    # Computational Efficiency & Downstream API Integration Check
    # -------------------------------------------------------------------------
    interface_check = verify_downstream_interfaces(
        predictor=predictor,
        model_type=model_type,
        k_hop=eval_k_hop,
        seed=777,
    )

    efficiency_metrics = {
        "trainable_params": int(trainable_params),
        "train_wall_time_sec": float(resolved_train_sec) if isinstance(resolved_train_sec, (int, float)) else None,
        "latency_mean_ms": overall_k_agg["latency_mean_ms"],
        "latency_p95_ms": overall_k_agg["latency_p95_ms"],
        "eval_peak_gpu_mem_mb": eval_peak_gpu_mem_mb,
        "train_peak_gpu_mem_mb": float(train_peak_vram_mb) if isinstance(train_peak_vram_mb, (int, float)) else None,
        "peak_gpu_mem_mb": peak_gpu_mem_mb,
        "device": str(predictor.device),
    }

    log("\n" + "=" * len(header_e))
    log(f"COMPUTATIONAL EFFICIENCY & DOWNSTREAM INTERFACE VERIFICATION ({model_type.upper()}, k_hop={eval_k_hop})")
    log("=" * len(header_e))
    log(f"  - Trainable Parameter Count                                        -> {trainable_params:,}")
    log(
        f"  - Training Wall-Clock Time (s)                                     -> "
        f"{f'{resolved_train_sec:.2f} s' if isinstance(resolved_train_sec, (int, float)) else 'N/A'}"
    )
    log(
        f"  - Inference Latency / Query (mean | p95)                           -> "
        f"{overall_k_agg['latency_mean_ms']:.4f} ms | {overall_k_agg['latency_p95_ms']:.4f} ms"
    )
    log(
        f"  - Peak GPU Memory Allocated (MB)                                   -> "
        f"{peak_gpu_mem_mb:.2f} MB ({predictor.device.type.upper()})"
    )
    log(
        f"  - predict_edges(nx_graph, edge_status_dict, target_edges, k_hop={eval_k_hop}) -> "
        f"{interface_check['num_target_edges_queried']} edges predicted [{interface_check['status']}]"
    )
    log(
        f"  - MARVEL dynamic entropy H(G) computed on predicted adjacency      -> "
        f"{interface_check['marvel_entropy_H_G']:.4f} nats"
    )
    log(
        f"  - SEVAC state-action feature phi(s, a) dimension (3 * |E_dir|)     -> "
        f"{interface_check['sevac_phi_dim']} dims (expected {interface_check['expected_sevac_phi_dim']})"
    )
    log("=" * len(header_e))

    with open(report_txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    results_payload = {
        "model_type": model_type,
        "eval_k_hop": int(eval_k_hop),
        "checkpoint_path": predictor.checkpoint_path,
        "efficiency": efficiency_metrics,
        "overall": overall_k_agg,
        "procedural": proc_k_agg,
        "canonical": canon_k_agg,
        # Backward-compatible aliases
        "overall_k2": overall_k_agg,
        "procedural_k2": proc_k_agg,
        "canonical_k2": canon_k_agg,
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


def parse_args():
    parser = argparse.ArgumentParser(description="Standalone SEAL / GATv2 Literature Diagnostic & Benchmark Script")
    parser.add_argument(
        "--model_type",
        "--model-type",
        dest="model_type",
        type=str,
        choices=["seal", "gatv2"],
        default="seal",
        help="Model architecture to evaluate: 'seal' (GINEConv) or 'gatv2' (GATv2Conv) (default: 'seal')",
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to trained model checkpoint")
    parser.add_argument(
        "--proc_per_regime",
        "--proc-per-regime",
        dest="proc_per_regime",
        type=int,
        default=4,
        help="Held-out procedural graphs per regime (default: 4)",
    )
    parser.add_argument(
        "--k_hop",
        "--k-hop",
        dest="k_hop",
        type=int,
        default=2,
        help="Enclosing subgraph hop radius to evaluate (default: 2)",
    )
    parser.add_argument(
        "--heads",
        type=int,
        default=4,
        help="Number of attention heads if initializing gatv2 without checkpoint config (default: 4)",
    )
    parser.add_argument(
        "--attn_dropout",
        "--attn-dropout",
        dest="attn_dropout",
        type=float,
        default=0.1,
        help="Attention dropout if initializing gatv2 without checkpoint config (default: 0.1)",
    )
    parser.add_argument(
        "--batch_size",
        "--batch-size",
        dest="batch_size",
        type=int,
        default=256,
        help="Evaluation subgraph batch size (default: 256)",
    )
    parser.add_argument(
        "--max_nodes_per_subgraph",
        "--max-nodes-per-subgraph",
        dest="max_nodes_per_subgraph",
        type=int,
        default=150,
        help="Maximum nodes per enclosing subgraph (default: 150; <=0 for unbounded)",
    )
    parser.add_argument("--seed", type=int, default=2026, help="Evaluation random seed (default: 2026)")
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Compute device ('cuda', 'cpu', or None for auto-detect)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_diagnostics(
        checkpoint_path=args.checkpoint,
        num_procedural_per_regime=args.proc_per_regime,
        eval_k_hop=args.k_hop,
        seed=args.seed,
        device=args.device,
        batch_size=args.batch_size,
        max_sub_nodes=args.max_nodes_per_subgraph,
        model_type=args.model_type,
        heads=args.heads,
        attn_dropout=args.attn_dropout,
    )
