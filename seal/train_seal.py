"""
seal/train_seal.py
Deliverable 1: Standalone Supervised Teacher-Student Training Script for SEAL & GATv2.

Generates diverse procedural spatial graphs (sparse, dense, multidistrict) via
`graph/graph_builder.py` and correlated Gaussian Process disaster fields
(earthquake epicenters, coastal tsunamis, meandering river floods) via
`graph/gaussian_disaster_simulator.py`.

Simulates partial observability by randomly masking 40%-90% of edges as Unknown
and revealing the remaining 10%-60% as ground-truth Clear/Blocked.
Trains either `SEALModel` (`--model_type seal`, GINEConv) or `SEALGatv2Model`
(`--model_type gatv2`, GATv2Conv) on the exact same inductive input pipeline and
teacher-student objective (MSE + KL against continuous GP probabilities q_e^{GP}
and BCE against binary realizations B_e), logging epoch-by-epoch diagnostics.
"""

import os
import sys
import json
import time
import math
import random
import argparse
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score

# Ensure project root is on sys.path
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
    NODE_FEATURE_DIM,
    EDGE_FEATURE_DIM,
    SEALModel,
    prepare_spatial_graph,
    normalize_edge_status_dict,
    _GraphExtractionCache,
    extract_enclosing_subgraph,
)
from seal.model_gatv2 import SEALGatv2Model


def set_all_seeds(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_bernoulli_kl(q_pred: torch.Tensor, q_true: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Computes Bernoulli KL divergence D_KL(Bern(q_true) || Bern(q_pred)).
    """
    p = torch.clamp(q_true, eps, 1.0 - eps)
    q = torch.clamp(q_pred, eps, 1.0 - eps)
    kl = p * torch.log(p / q) + (1.0 - p) * torch.log((1.0 - p) / (1.0 - q))
    return torch.mean(kl)


def generate_masked_scenario_subgraphs(
    G_base,
    disaster_type: str,
    rng: np.random.Generator,
    k_hop: int = 2,
    mask_ratios: Tuple[float, ...] = (0.40, 0.60, 0.75, 0.90),
    max_targets_per_mask: int = 48,
    max_sub_nodes: Optional[int] = 150,
) -> List[Data]:
    """
    Applies a GP disaster scenario to `G_base`, samples a valid binary realization B_e,
    and generates partial observability masks with 40%-90% of edges masked as Unknown.
    Extracts k-hop enclosing subgraphs for masked target edges with both teacher labels
    q_e^{GP} and student binary realizations B_e.
    """
    G = G_base.copy()
    boundaries = ["right", "left", "top", "bottom"]
    boundary = str(rng.choice(boundaries))
    num_epi = int(rng.choice([1, 2]))
    scenario_seed = int(rng.integers(0, 1_000_000))

    G, _ = set_disaster_type(
        G,
        disaster_type=disaster_type,
        num_epicenters=num_epi,
        boundary=boundary,
        safe_y=-3.0,
        k_steepness=0.6,
        y_offset=1.5,
        max_blockage_prob=0.92,
        seed=scenario_seed,
    )
    G = prepare_spatial_graph(G, copy_graph=False)
    sample_gp_disaster_realization(G, max_resamples=300, allow_relaxation=True)

    all_edges = list(G.edges())
    if len(all_edges) < 4:
        return []

    gp_probs: Dict[Tuple[int, int], float] = {}
    bin_realizations: Dict[Tuple[int, int], int] = {}
    for u, v, d in G.edges(data=True):
        q_e = float(d.get("blockage_prob", 0.0))
        b_e = int(d.get("is_blocked", 0))
        gp_probs[(u, v)] = q_e
        gp_probs[(v, u)] = q_e
        bin_realizations[(u, v)] = b_e
        bin_realizations[(v, u)] = b_e

    subgraphs: List[Data] = []

    for mask_ratio in mask_ratios:
        # Jitter mask ratio inside [0.40, 0.90]
        m_ratio = float(np.clip(mask_ratio + rng.uniform(-0.05, 0.05), 0.40, 0.90))
        num_edges = len(all_edges)
        num_masked = max(1, min(num_edges - 1, int(round(m_ratio * num_edges))))

        perm = rng.permutation(num_edges)
        masked_indices = set(perm[:num_masked].tolist())

        edge_status_dict: Dict[Tuple[int, int], int] = {}
        masked_edges: List[Tuple[int, int]] = []

        for idx, e in enumerate(all_edges):
            if idx in masked_indices:
                edge_status_dict[e] = STATUS_UNKNOWN
                masked_edges.append(e)
            else:
                edge_status_dict[e] = STATUS_BLOCKED if bin_realizations[e] == 1 else STATUS_CLEAR

        norm_status = normalize_edge_status_dict(G, edge_status_dict)
        cache = _GraphExtractionCache(G, norm_status)

        if len(masked_edges) > max_targets_per_mask:
            sel_idx = rng.choice(len(masked_edges), size=max_targets_per_mask, replace=False)
            target_subset = [masked_edges[i] for i in sel_idx]
        else:
            target_subset = masked_edges

        for u, v in target_subset:
            sub = extract_enclosing_subgraph(
                cache=cache,
                target_edge=(u, v),
                k_hop=k_hop,
                y_prob=gp_probs[(u, v)],
                y_bin=float(bin_realizations[(u, v)]),
                max_sub_nodes=max_sub_nodes,
            )
            subgraphs.append(sub)

    return subgraphs


def build_procedural_dataset(
    num_graphs: int,
    k_hop: int = 2,
    seed: int = 42,
    desc: str = "Train",
    max_sub_nodes: Optional[int] = 150,
) -> List[Data]:
    """
    Builds a diverse dataset of enclosing subgraphs across procedural graph regimes
    ('sparse', 'dense', 'multidistrict') and GP disaster topologies
    ('earthquake', 'tsunami', 'flood').
    """
    rng = np.random.default_rng(seed)
    regimes = ["sparse", "dense", "multidistrict"]
    disasters = ["earthquake", "tsunami", "flood"]
    dataset: List[Data] = []

    t0 = time.perf_counter()
    for g_idx in range(num_graphs):
        regime = regimes[g_idx % len(regimes)]
        n_nodes = int(rng.integers(32, 65))
        c_clusters = int(rng.integers(3, 6))
        d_min = 0.04 if n_nodes <= 45 else 0.03

        builder = SpatialGraphGenerator(n_nodes=n_nodes, d_min=d_min)
        G_base, _ = builder.build_graph(regime=regime, C=c_clusters)

        # Apply 2 distinct disaster topologies per procedural graph
        chosen_disasters = [
            disasters[(g_idx + offset) % len(disasters)]
            for offset in range(2)
        ]
        for d_type in chosen_disasters:
            subs = generate_masked_scenario_subgraphs(
                G_base=G_base,
                disaster_type=d_type,
                rng=rng,
                k_hop=k_hop,
                mask_ratios=(0.45, 0.65, 0.85),
                max_targets_per_mask=36,
                max_sub_nodes=max_sub_nodes,
            )
            dataset.extend(subs)

    elapsed = time.perf_counter() - t0
    print(
        f"[{desc} Dataset] Generated {len(dataset):,} k-hop={k_hop} enclosing subgraphs "
        f"from {num_graphs} procedural graphs in {elapsed:.2f}s."
    )
    return dataset


@torch.no_grad()
def evaluate_loader(
    model: Union[SEALModel, SEALGatv2Model],
    loader: DataLoader,
    device: torch.device,
    bce_weight: float = 0.35,
    mse_weight: float = 0.45,
    kl_weight: float = 0.20,
) -> Dict[str, float]:
    model.eval()
    total_bce = 0.0
    total_mse = 0.0
    total_mae = 0.0
    total_kl = 0.0
    total_loss = 0.0
    total_samples = 0

    all_preds = []
    all_probs = []
    all_bins = []
    batch_latencies_ms = []

    for batch in loader:
        batch = batch.to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_start = time.perf_counter()

        logits = model.forward_logits(batch)
        preds = torch.sigmoid(logits)

        if device.type == "cuda":
            torch.cuda.synchronize()
        batch_latencies_ms.append((time.perf_counter() - t_start) * 1000.0)

        y_prob = batch.y_prob.view(-1)
        y_bin = batch.y_bin.view(-1)
        bsz = y_prob.size(0)

        bce = F.binary_cross_entropy_with_logits(logits, y_bin)
        mse = F.mse_loss(preds, y_prob)
        mae = F.l1_loss(preds, y_prob)
        kl = compute_bernoulli_kl(preds, y_prob)
        loss = bce_weight * bce + mse_weight * mse + kl_weight * kl

        total_bce += float(bce.item()) * bsz
        total_mse += float(mse.item()) * bsz
        total_mae += float(mae.item()) * bsz
        total_kl += float(kl.item()) * bsz
        total_loss += float(loss.item()) * bsz
        total_samples += bsz

        all_preds.append(preds.detach().cpu().numpy())
        all_probs.append(y_prob.detach().cpu().numpy())
        all_bins.append(y_bin.detach().cpu().numpy())

    preds_np = np.concatenate(all_preds) if all_preds else np.zeros(1)
    bins_np = np.concatenate(all_bins) if all_bins else np.zeros(1)

    if len(np.unique(bins_np)) > 1:
        roc_auc = float(roc_auc_score(bins_np, preds_np))
        ap = float(average_precision_score(bins_np, preds_np))
    else:
        roc_auc = 0.5
        ap = float(np.mean(bins_np))

    denom = max(1, total_samples)
    return {
        "loss": total_loss / denom,
        "bce": total_bce / denom,
        "mse": total_mse / denom,
        "mae": total_mae / denom,
        "kl": total_kl / denom,
        "roc_auc": roc_auc,
        "ap": ap,
        "batch_latency_ms": float(np.mean(batch_latencies_ms)) if batch_latencies_ms else 0.0,
    }


def _build_model(
    model_type: str,
    hidden_dim: int = 64,
    num_layers: int = 3,
    sortpool_k: int = 16,
    heads: int = 4,
    dropout: float = 0.1,
    attn_dropout: float = 0.1,
) -> Union[SEALModel, SEALGatv2Model]:
    m_type = model_type.strip().lower()
    if m_type == "seal":
        return SEALModel(
            node_in_dim=NODE_FEATURE_DIM,
            edge_in_dim=EDGE_FEATURE_DIM,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            sortpool_k=sortpool_k,
            dropout=dropout,
        )
    elif m_type == "gatv2":
        return SEALGatv2Model(
            node_in_dim=NODE_FEATURE_DIM,
            edge_in_dim=EDGE_FEATURE_DIM,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            heads=heads,
            sortpool_k=sortpool_k,
            dropout=dropout,
            attn_dropout=attn_dropout,
        )
    else:
        raise ValueError(f"Unsupported model_type '{model_type}'. Expected 'seal' or 'gatv2'.")


def train_seal(
    epochs: int = 25,
    num_train_graphs: int = 36,
    num_val_graphs: int = 12,
    batch_size: int = 128,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-4,
    hidden_dim: int = 64,
    num_layers: int = 3,
    sortpool_k: int = 16,
    k_hop: int = 2,
    seed: int = 42,
    save_dir: str = None,
    checkpoint_path: str = None,
    metrics_path: str = None,
    device=None,
    max_sub_nodes: Optional[int] = 150,
    return_summary: bool = False,
    model_type: str = "seal",
    heads: int = 4,
    attn_dropout: float = 0.1,
):
    model_type = model_type.strip().lower()
    if model_type not in ("seal", "gatv2"):
        raise ValueError(f"model_type must be 'seal' or 'gatv2', got '{model_type}'.")

    set_all_seeds(seed)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    eff_max_nodes = max_sub_nodes if (max_sub_nodes is not None and max_sub_nodes > 0) else None

    if save_dir is None:
        save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints")
    os.makedirs(save_dir, exist_ok=True)
    best_ckpt_path = (
        checkpoint_path
        if checkpoint_path is not None
        else os.path.join(save_dir, f"best_{model_type}_k{k_hop}.pt")
    )
    metrics_json_path = (
        metrics_path
        if metrics_path is not None
        else os.path.join(save_dir, f"training_metrics_{model_type}_k{k_hop}.json")
    )
    os.makedirs(os.path.dirname(os.path.abspath(best_ckpt_path)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(metrics_json_path)), exist_ok=True)

    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    train_wall_start = time.perf_counter()

    arch_desc = (
        f"Inductive GINEConv ({num_layers} layers, hidden={hidden_dim}) + SortPooling (k={sortpool_k})"
        if model_type == "seal"
        else (
            f"Inductive Edge-Aware GATv2Conv ({num_layers} layers, hidden={hidden_dim}, "
            f"heads={heads}, head_dim={hidden_dim // heads}, attn_drop={attn_dropout}) + SortPooling (k={sortpool_k})"
        )
    )

    print("=" * 102)
    print(
        f"STANDALONE INDUCTIVE {model_type.upper()} SPATIAL PREDICTION MODULE — "
        f"TEACHER-STUDENT TRAINING (k_hop={k_hop})"
    )
    print("=" * 102)
    print(f"Device              : {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    print(f"Model Type          : {model_type}")
    print(f"Architecture        : {arch_desc}")
    print(f"Subgraph Config     : k_hop={k_hop} | max_nodes_per_subgraph={eff_max_nodes if eff_max_nodes else 'Unbounded'}")
    print(f"Node / Edge Dim     : X={NODE_FEATURE_DIM} (DRNL + 2D Coords + Rel. Midpoint + Cluster + Multi-Scale IDW) | E={EDGE_FEATURE_DIM}")
    print(f"Observability Mask  : 40% - 90% edges masked as Unknown; 10% - 60% revealed as Clear/Blocked")
    print(f"Supervision Targets : Continuous GP Posterior q_e^GP (MSE + KL) + Realized Binary B_e (BCE)")
    print("-" * 102)

    train_data = build_procedural_dataset(
        num_graphs=num_train_graphs, k_hop=k_hop, seed=seed, desc="Train", max_sub_nodes=eff_max_nodes
    )
    val_data = build_procedural_dataset(
        num_graphs=num_val_graphs, k_hop=k_hop, seed=seed + 1000, desc="Val", max_sub_nodes=eff_max_nodes
    )

    # Re-seed torch RNG before model init & DataLoader so model init parameter count never alters data order
    torch.manual_seed(seed + 2000)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed + 2000)

    model = _build_model(
        model_type=model_type,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        sortpool_k=sortpool_k,
        heads=heads,
        dropout=0.1,
        attn_dropout=attn_dropout,
    ).to(device)

    loader_gen = torch.Generator()
    loader_gen.manual_seed(seed + 3000)
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, generator=loader_gen)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable Parameters: {num_params:,} | Train Subgraphs: {len(train_data):,} | Val Subgraphs: {len(val_data):,}")
    print("-" * 102)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr * 0.05)

    bce_weight = 0.35
    mse_weight = 0.45
    kl_weight = 0.20

    best_val_mse = float("inf")
    best_epoch = 0
    history = []

    model_config = {
        "model_type": model_type,
        "node_in_dim": NODE_FEATURE_DIM,
        "edge_in_dim": EDGE_FEATURE_DIM,
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "sortpool_k": sortpool_k,
        "k_hop": k_hop,
        "dropout": 0.1,
    }
    if model_type == "gatv2":
        model_config["heads"] = heads
        model_config["attn_dropout"] = attn_dropout

    header = (
        f"{'Epoch':>5} | {'TrBCE':>7} {'TrMSE':>7} {'TrKL':>7} | "
        f"{'ValBCE':>7} {'ValMSE':>7} {'ValKL':>7} | "
        f"{'ROC-AUC':>7} {'ValAP':>7} | {'BatchLat':>9} | {'Status':>8}"
    )
    print(header)
    print("-" * len(header))

    for epoch in range(1, epochs + 1):
        model.train()
        tr_bce_sum = 0.0
        tr_mse_sum = 0.0
        tr_kl_sum = 0.0
        tr_samples = 0
        batch_times_ms = []

        for batch in train_loader:
            batch = batch.to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            optimizer.zero_grad()
            logits = model.forward_logits(batch)
            preds = torch.sigmoid(logits)

            y_prob = batch.y_prob.view(-1)
            y_bin = batch.y_bin.view(-1)
            bsz = y_prob.size(0)

            loss_bce = F.binary_cross_entropy_with_logits(logits, y_bin)
            loss_mse = F.mse_loss(preds, y_prob)
            loss_kl = compute_bernoulli_kl(preds, y_prob)
            loss = bce_weight * loss_bce + mse_weight * loss_mse + kl_weight * loss_kl

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            if device.type == "cuda":
                torch.cuda.synchronize()
            batch_times_ms.append((time.perf_counter() - t0) * 1000.0)

            tr_bce_sum += float(loss_bce.item()) * bsz
            tr_mse_sum += float(loss_mse.item()) * bsz
            tr_kl_sum += float(loss_kl.item()) * bsz
            tr_samples += bsz

        scheduler.step()

        tr_bce = tr_bce_sum / max(1, tr_samples)
        tr_mse = tr_mse_sum / max(1, tr_samples)
        tr_kl = tr_kl_sum / max(1, tr_samples)

        val_metrics = evaluate_loader(
            model, val_loader, device,
            bce_weight=bce_weight, mse_weight=mse_weight, kl_weight=kl_weight,
        )

        is_best = val_metrics["mse"] < best_val_mse
        status_str = ""
        if is_best:
            best_val_mse = val_metrics["mse"]
            best_epoch = epoch
            status_str = "*BEST*"
            torch.save(
                {
                    "epoch": epoch,
                    "model_type": model_type,
                    "trainable_params": num_params,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_metrics": val_metrics,
                    "config": model_config,
                },
                best_ckpt_path,
            )

        epoch_record = {
            "epoch": epoch,
            "train_bce": tr_bce,
            "train_mse": tr_mse,
            "train_kl": tr_kl,
            "val_bce": val_metrics["bce"],
            "val_mse": val_metrics["mse"],
            "val_mae": val_metrics["mae"],
            "val_kl": val_metrics["kl"],
            "val_roc_auc": val_metrics["roc_auc"],
            "val_ap": val_metrics["ap"],
            "val_batch_latency_ms": val_metrics["batch_latency_ms"],
            "train_batch_latency_ms": float(np.mean(batch_times_ms)) if batch_times_ms else 0.0,
        }
        history.append(epoch_record)

        print(
            f"{epoch:5d} | {tr_bce:7.4f} {tr_mse:7.4f} {tr_kl:7.4f} | "
            f"{val_metrics['bce']:7.4f} {val_metrics['mse']:7.4f} {val_metrics['kl']:7.4f} | "
            f"{val_metrics['roc_auc']:7.4f} {val_metrics['ap']:7.4f} | "
            f"{val_metrics['batch_latency_ms']:7.2f}ms | {status_str:>8}"
        )

    train_wall_time_sec = time.perf_counter() - train_wall_start
    peak_gpu_mem_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
        if (device.type == "cuda" and torch.cuda.is_available())
        else 0.0
    )

    # Persist total training wall-clock time & peak VRAM into checkpoint metadata
    if os.path.exists(best_ckpt_path):
        ckpt_obj = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
        if isinstance(ckpt_obj, dict):
            ckpt_obj["train_wall_time_sec"] = train_wall_time_sec
            ckpt_obj["train_peak_gpu_mem_mb"] = peak_gpu_mem_mb
            torch.save(ckpt_obj, best_ckpt_path)

    summary_payload = {
        "model_type": model_type,
        "k_hop": k_hop,
        "trainable_params": num_params,
        "heads": heads if model_type == "gatv2" else None,
        "attn_dropout": attn_dropout if model_type == "gatv2" else None,
        "best_epoch": best_epoch,
        "best_val_mse": best_val_mse,
        "train_wall_time_sec": train_wall_time_sec,
        "train_peak_gpu_mem_mb": peak_gpu_mem_mb,
        "best_checkpoint_path": best_ckpt_path,
        "history": history,
    }

    with open(metrics_json_path, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    print("-" * len(header))
    print(
        f"Training Complete [{model_type.upper()}, k={k_hop}]! "
        f"Best Val GP MSE: {best_val_mse:.4f} (Epoch {best_epoch}) | "
        f"Wall-Clock Time: {train_wall_time_sec:.2f}s | Peak GPU Mem: {peak_gpu_mem_mb:.2f} MB"
    )
    print(f"Saved Best Weights : {best_ckpt_path}")
    print(f"Saved Metrics Log  : {metrics_json_path}")
    if return_summary:
        return model, best_ckpt_path, summary_payload
    return model, best_ckpt_path


def parse_args():
    parser = argparse.ArgumentParser(description="Standalone SEAL / GATv2 Spatial Blockage Predictor Training")
    parser.add_argument(
        "--model_type",
        "--model-type",
        dest="model_type",
        type=str,
        choices=["seal", "gatv2"],
        default="seal",
        help="Backbone architecture to train: 'seal' (GINEConv) or 'gatv2' (GATv2Conv) (default: 'seal')",
    )
    parser.add_argument("--epochs", type=int, default=25, help="Number of training epochs (default: 25)")
    parser.add_argument(
        "--num_train_graphs",
        "--train-graphs",
        dest="train_graphs",
        type=int,
        default=36,
        help="Number of procedural training graphs (default: 36)",
    )
    parser.add_argument(
        "--num_val_graphs",
        "--val-graphs",
        dest="val_graphs",
        type=int,
        default=12,
        help="Number of procedural validation graphs (default: 12)",
    )
    parser.add_argument(
        "--batch_size",
        "--batch-size",
        dest="batch_size",
        type=int,
        default=128,
        help="PyG subgraph batch size (default: 128)",
    )
    parser.add_argument("--lr", type=float, default=1.5e-3, help="Initial learning rate (default: 1.5e-3)")
    parser.add_argument(
        "--weight_decay",
        "--weight-decay",
        dest="weight_decay",
        type=float,
        default=1e-4,
        help="AdamW weight decay (default: 1e-4)",
    )
    parser.add_argument(
        "--hidden_dim",
        "--hidden-dim",
        dest="hidden_dim",
        type=int,
        default=64,
        help="Latent hidden dimension (default: 64)",
    )
    parser.add_argument(
        "--num_layers",
        "--num-layers",
        dest="num_layers",
        type=int,
        default=3,
        help="Number of GNN message-passing layers (default: 3)",
    )
    parser.add_argument(
        "--sortpool_k",
        "--sortpool-k",
        dest="sortpool_k",
        type=int,
        default=16,
        help="SortPooling k nodes (default: 16)",
    )
    parser.add_argument(
        "--heads",
        type=int,
        default=4,
        help="Number of multi-head attention heads for gatv2 (default: 4; must divide hidden_dim)",
    )
    parser.add_argument(
        "--attn_dropout",
        "--attn-dropout",
        dest="attn_dropout",
        type=float,
        default=0.1,
        help="Attention coefficient dropout for gatv2 (default: 0.1)",
    )
    parser.add_argument(
        "--k_hop",
        "--k-hop",
        dest="k_hop",
        type=int,
        default=2,
        help="Enclosing subgraph hop radius (default: 2)",
    )
    parser.add_argument(
        "--max_nodes_per_subgraph",
        "--max-nodes-per-subgraph",
        dest="max_nodes_per_subgraph",
        type=int,
        default=150,
        help="Maximum nodes per enclosing subgraph (default: 150; <=0 for unbounded)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Optional explicit checkpoint output path (defaults to seal/checkpoints/best_{model_type}_k{k_hop}.pt)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Compute device ('cuda', 'cpu', or None for auto-detect)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_seal(
        epochs=args.epochs,
        num_train_graphs=args.train_graphs,
        num_val_graphs=args.val_graphs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        sortpool_k=args.sortpool_k,
        k_hop=args.k_hop,
        seed=args.seed,
        checkpoint_path=args.checkpoint,
        device=args.device,
        max_sub_nodes=args.max_nodes_per_subgraph,
        model_type=args.model_type,
        heads=args.heads,
        attn_dropout=args.attn_dropout,
    )
