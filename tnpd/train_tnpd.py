"""
tnpd/train_tnpd.py
Deliverable 2: Standalone Training Script for the Purely Inductive Diagonal
Transformer Neural Process (TNP-D) Spatial Edge Blockage Predictor.

Features:
  - Read-only generation of procedural Geometric Block Model / spatial road graphs
    ('sparse', 'dense', 'multidistrict') via `graph/graph_builder.py` with
    configurable counts (`--num_sparse`, `--num_dense`, `--num_multidistrict`,
    or `--num_graphs_per_type`).
  - Simulates all 3 correlated GP disaster regimes ('earthquake', 'tsunami', 'flood')
    on every generated graph via `graph/gaussian_disaster_simulator.py`, with a
    strict base-graph-level held-out validation split (zero topology leakage).
  - Realistic partial-observability Context sampling:
      * 50% Uniform random masks (10%-50% edges revealed, plus occasional 0-context
        prior supervision for `|C| == 0`).
      * 50% Simulated agent-exploration / first-blockage trajectory masks (connected
        BFS/random-walk trail from an origin until encountering 1-3 blockages,
        revealing ~2%-15% of edges).
  - Combined continuous GP distillation + binary calibration loss on all hidden
    Target edges `T`:
        Loss = MSE(q_hat_e, q_e^GP) + lambda_bce * BCEWithLogits(logit_e, B_e)
  - AdamW, linear warmup + cosine annealing LR schedule, gradient clipping,
    CUDA mixed precision (`torch.amp.autocast`), and checkpoint saving to
    `tnpd/checkpoints/best_tnpd.pt` (or `best_tnpd_blind.pt` with `--no_disaster_type`).
"""

import os
import sys
import json
import time
import math
import random
import argparse
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import networkx as nx
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score

# Ensure repository root is on sys.path
WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if WORKSPACE_ROOT not in sys.path:
    sys.path.insert(0, WORKSPACE_ROOT)

from graph.graph_builder import SpatialGraphGenerator
from graph.gaussian_disaster_simulator import (
    set_disaster_type,
    sample_gp_disaster_realization,
)
from tnpd.model import (
    DISASTER_TYPES,
    TNPDModel,
    encode_disaster_onehot,
    extract_inductive_edge_features,
    prepare_spatial_graph,
)


def set_all_seeds(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class GraphDisasterScenario:
    """
    Compact pre-tokenized representation of a single (Graph, GP Disaster Realization)
    scenario enabling microsecond on-the-fly Context/Target mask sampling.
    """
    topology: str
    disaster_type: str
    base_edge_feats: np.ndarray                     # (E, 9) float32
    disaster_onehot: np.ndarray                     # (3,) float32
    q_gp: np.ndarray                                # (E,) float32 in [0, 1]
    b_real: np.ndarray                              # (E,) float32 in {0.0, 1.0}
    node_incident_edges: List[List[Tuple[int, int]]]  # per-node list of (edge_idx, nbr_node_idx)
    origin_node_idx: int


def build_graph_adjacency_index(
    G: nx.Graph,
    edge_to_idx: Dict[Tuple[Any, Any], int],
) -> Tuple[List[List[Tuple[int, int]]], int]:
    """
    Builds a compact integer-indexed adjacency structure for fast connected
    exploration trajectory mask simulation on arbitrary NetworkX graphs.
    """
    nodes = list(G.nodes())
    node_to_local = {n: idx for idx, n in enumerate(nodes)}
    incident: List[List[Tuple[int, int]]] = [[] for _ in range(len(nodes))]

    for u, v in G.edges():
        e_idx = edge_to_idx[(u, v)]
        iu = node_to_local[u]
        iv = node_to_local[v]
        incident[iu].append((e_idx, iv))
        incident[iv].append((e_idx, iu))

    origin_raw = G.graph.get("origin", None)
    if origin_raw in node_to_local:
        origin_idx = node_to_local[origin_raw]
    else:
        origin_idx = 0
        for n, d in G.nodes(data=True):
            if d.get("is_origin", False):
                origin_idx = node_to_local[n]
                break

    return incident, origin_idx


def sample_first_blockage_trajectory_mask(
    num_edges: int,
    node_incident_edges: Sequence[Sequence[Tuple[int, int]]],
    b_real: np.ndarray,
    origin_node_idx: int,
    rng: np.random.Generator,
    min_reveal_frac: float = 0.02,
    max_reveal_frac: float = 0.15,
    target_blockages_range: Tuple[int, int] = (1, 3),
    start_from_origin_prob: float = 0.5,
) -> np.ndarray:
    """
    Simulates a connected agent-exploration / first-blockage trajectory mask:
      - Starts from `origin_node_idx` (with `start_from_origin_prob`) or a random
        node and expands along a connected random-walk / BFS frontier.
      - Traversable (`B_e == 0`) roads advance the agent's reachable frontier;
        blocked (`B_e == 1`) roads act as impassable barriers and increment the
        encountered blockage count.
      - Terminates once 1-3 blockages have been encountered (and at least
        `min_reveal_frac` edges are observed) or `max_reveal_frac` is reached.

    Returns:
      revealed_mask: Boolean array of shape `(num_edges,)` where `True` = Context `C`
          and `False` = hidden Target `T` (guaranteed `1 <= sum(revealed_mask) <= num_edges - 1`).
    """
    revealed_mask = np.zeros(num_edges, dtype=bool)
    if num_edges <= 1:
        return revealed_mask

    num_nodes = len(node_incident_edges)
    if num_nodes == 0:
        revealed_mask[int(rng.integers(0, num_edges))] = True
        return revealed_mask

    min_rev = max(1, min(num_edges - 1, int(round(min_reveal_frac * num_edges))))
    target_frac = float(rng.uniform(min_reveal_frac, max(min_reveal_frac, max_reveal_frac)))
    max_rev = max(min_rev, min(num_edges - 1, int(round(target_frac * num_edges))))
    target_blk = int(rng.integers(target_blockages_range[0], target_blockages_range[1] + 1))

    if rng.random() < start_from_origin_prob and 0 <= origin_node_idx < num_nodes:
        curr_node = int(origin_node_idx)
    else:
        curr_node = int(rng.integers(0, num_nodes))

    visited_nodes: List[int] = [curr_node]
    visited_set = {curr_node}
    revealed_count = 0
    blockages_found = 0

    max_iters = num_edges * 3 + 16
    steps = 0
    while revealed_count < max_rev and steps < max_iters:
        steps += 1
        if blockages_found >= target_blk and revealed_count >= min_rev:
            break

        cands = [
            (e_idx, nbr)
            for (e_idx, nbr) in node_incident_edges[curr_node]
            if not revealed_mask[e_idx]
        ]

        if not cands:
            # Backtrack along reachable visited frontier to keep the revealed set connected
            frontier_found = False
            order = rng.permutation(len(visited_nodes))
            for idx_v in order:
                v_cand = visited_nodes[int(idx_v)]
                v_edges = [
                    (e_idx, nbr)
                    for (e_idx, nbr) in node_incident_edges[v_cand]
                    if not revealed_mask[e_idx]
                ]
                if v_edges:
                    curr_node = v_cand
                    cands = v_edges
                    frontier_found = True
                    break

            if not frontier_found:
                # Reachable clear component around start is completely walled off by blockages
                if revealed_count >= 1:
                    break
                curr_node = int(rng.integers(0, num_nodes))
                if curr_node not in visited_set:
                    visited_set.add(curr_node)
                    visited_nodes.append(curr_node)
                continue

        choice_idx = int(rng.integers(0, len(cands)))
        e_idx, nbr = cands[choice_idx]
        revealed_mask[e_idx] = True
        revealed_count += 1

        if b_real[e_idx] >= 0.5:
            blockages_found += 1
            # Agent cannot cross a blocked road; stays at current intersection / backtracks next step
        else:
            if nbr not in visited_set:
                visited_set.add(nbr)
                visited_nodes.append(nbr)
            # Advance along clear road (with occasional local intersection lookaround)
            if rng.random() < 0.78:
                curr_node = nbr

    if revealed_count == 0:
        revealed_mask[int(rng.integers(0, num_edges))] = True
    elif revealed_count >= num_edges:
        true_indices = np.flatnonzero(revealed_mask)
        revealed_mask[int(rng.choice(true_indices))] = False

    return revealed_mask


def sample_uniform_context_mask(
    num_edges: int,
    rng: np.random.Generator,
    min_frac: float = 0.10,
    max_frac: float = 0.50,
    zero_context_prob: float = 0.03,
) -> np.ndarray:
    """
    Samples a uniform random partial-observability mask revealing 10%-50% of edges
    (with a small `zero_context_prob` of revealing 0 edges so the learned prior
    context token for `|C| == 0` receives direct training supervision).
    """
    revealed_mask = np.zeros(num_edges, dtype=bool)
    if num_edges <= 1:
        return revealed_mask

    if zero_context_prob > 0.0 and rng.random() < zero_context_prob:
        return revealed_mask

    frac = float(rng.uniform(min_frac, max_frac))
    n_obs = max(1, min(num_edges - 1, int(round(frac * num_edges))))
    chosen = rng.choice(num_edges, size=n_obs, replace=False)
    revealed_mask[chosen] = True
    return revealed_mask


def build_tokens_from_mask(
    scenario: GraphDisasterScenario,
    revealed_mask: np.ndarray,
    use_disaster_type: bool = True,
    drop_disaster_onehot: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Splits `scenario` edges according to `revealed_mask` into Context tokens `C`
    (`[x_i, B_i, 1.0]`, strictly binary `B_i`) and Target tokens `T`
    (`[x_j, 0.0, 0.0]`), returning `(ctx_tokens, tgt_tokens, tgt_q_gp, tgt_b)`.
    """
    n_edges = scenario.base_edge_feats.shape[0]
    if use_disaster_type:
        if drop_disaster_onehot:
            d_mat = np.zeros((n_edges, 3), dtype=np.float32)
        else:
            d_mat = np.broadcast_to(scenario.disaster_onehot[None, :], (n_edges, 3))
        x_all = np.concatenate([scenario.base_edge_feats, d_mat], axis=-1)
    else:
        x_all = scenario.base_edge_feats

    ctx_idx = np.flatnonzero(revealed_mask)
    tgt_idx = np.flatnonzero(~revealed_mask)
    if len(tgt_idx) == 0:
        # Ensure at least 1 target edge for supervision
        tgt_idx = np.array([ctx_idx[-1]], dtype=np.int64)
        ctx_idx = ctx_idx[:-1]

    if len(ctx_idx) > 0:
        ctx_x = x_all[ctx_idx]
        ctx_b = scenario.b_real[ctx_idx, None]  # Strictly binary B_i in {0, 1}
        ctx_obs = np.ones((len(ctx_idx), 1), dtype=np.float32)
        ctx_tokens = np.concatenate([ctx_x, ctx_b, ctx_obs], axis=-1)
    else:
        ctx_tokens = np.zeros((0, x_all.shape[1] + 2), dtype=np.float32)

    tgt_x = x_all[tgt_idx]
    tgt_zeros = np.zeros((len(tgt_idx), 2), dtype=np.float32)
    tgt_tokens = np.concatenate([tgt_x, tgt_zeros], axis=-1)

    tgt_q_gp = scenario.q_gp[tgt_idx]
    tgt_b = scenario.b_real[tgt_idx]
    return ctx_tokens, tgt_tokens, tgt_q_gp, tgt_b


class DynamicTNPDTrainDataset(Dataset):
    """
    On-the-fly meta-learning dataset that dynamically samples fresh 50% uniform
    (10%-50%) and 50% connected trajectory (2%-15%, 1-3 blockages) context masks
    on every training step.
    """

    def __init__(
        self,
        scenarios: Sequence[GraphDisasterScenario],
        use_disaster_type: bool = True,
        masks_per_scenario: int = 2,
        seed: int = 42,
        disaster_dropout_prob: float = 0.10,
    ):
        self.scenarios = list(scenarios)
        self.use_disaster_type = bool(use_disaster_type)
        self.masks_per_scenario = max(1, int(masks_per_scenario))
        self.base_seed = int(seed)
        self.disaster_dropout_prob = float(disaster_dropout_prob)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.scenarios) * self.masks_per_scenario

    def __getitem__(self, idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        scen = self.scenarios[idx // self.masks_per_scenario]
        rng = np.random.default_rng(self.base_seed + self.epoch * 1_000_003 + idx * 97 + 13)

        n_edges = scen.base_edge_feats.shape[0]
        # Exact 50/50 split between uniform random masks and trajectory exploration masks
        if rng.random() < 0.50:
            rev_mask = sample_uniform_context_mask(
                num_edges=n_edges,
                rng=rng,
                min_frac=0.10,
                max_frac=0.50,
                zero_context_prob=0.03,
            )
        else:
            rev_mask = sample_first_blockage_trajectory_mask(
                num_edges=n_edges,
                node_incident_edges=scen.node_incident_edges,
                b_real=scen.b_real,
                origin_node_idx=scen.origin_node_idx,
                rng=rng,
                min_reveal_frac=0.02,
                max_reveal_frac=0.15,
                target_blockages_range=(1, 3),
                start_from_origin_prob=0.50,
            )

        drop_d = self.use_disaster_type and (rng.random() < self.disaster_dropout_prob)
        return build_tokens_from_mask(
            scenario=scen,
            revealed_mask=rev_mask,
            use_disaster_type=self.use_disaster_type,
            drop_disaster_onehot=drop_d,
        )


class FixedTNPDValDataset(Dataset):
    """
    Deterministic validation dataset holding both uniform (10%-50%) and
    first-blockage trajectory (2%-15%) masks fixed across epochs for reproducible
    validation tracking and checkpoint selection.
    """

    def __init__(
        self,
        scenarios: Sequence[GraphDisasterScenario],
        use_disaster_type: bool = True,
        seed: int = 9001,
    ):
        self.items: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        rng = np.random.default_rng(seed)

        for scen in scenarios:
            n_edges = scen.base_edge_feats.shape[0]
            # 1 uniform validation mask + 1 trajectory validation mask per held-out scenario
            u_mask = sample_uniform_context_mask(
                num_edges=n_edges,
                rng=rng,
                min_frac=0.10,
                max_frac=0.50,
                zero_context_prob=0.0,
            )
            t_mask = sample_first_blockage_trajectory_mask(
                num_edges=n_edges,
                node_incident_edges=scen.node_incident_edges,
                b_real=scen.b_real,
                origin_node_idx=scen.origin_node_idx,
                rng=rng,
                min_reveal_frac=0.02,
                max_reveal_frac=0.15,
                target_blockages_range=(1, 3),
                start_from_origin_prob=0.75,
            )
            self.items.append(
                build_tokens_from_mask(scen, u_mask, use_disaster_type=use_disaster_type, drop_disaster_onehot=False)
            )
            self.items.append(
                build_tokens_from_mask(scen, t_mask, use_disaster_type=use_disaster_type, drop_disaster_onehot=False)
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return self.items[idx]


def collate_tnpd_batch(
    batch: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> Dict[str, torch.Tensor]:
    """
    Pads variable-size Context `C_b` and Target `T_b` sets into dense batch tensors
    with boolean validity masks for fused SDPA execution.
    """
    bsz = len(batch)
    tok_dim = batch[0][1].shape[1]
    max_ctx = max(item[0].shape[0] for item in batch)
    max_tgt = max(item[1].shape[0] for item in batch)

    ctx_pad = np.zeros((bsz, max_ctx, tok_dim), dtype=np.float32)
    ctx_valid = np.zeros((bsz, max_ctx), dtype=bool)

    tgt_pad = np.zeros((bsz, max_tgt, tok_dim), dtype=np.float32)
    tgt_valid = np.zeros((bsz, max_tgt), dtype=bool)
    tgt_q_pad = np.zeros((bsz, max_tgt), dtype=np.float32)
    tgt_b_pad = np.zeros((bsz, max_tgt), dtype=np.float32)

    for b_idx, (ctx_tok, tgt_tok, q_gp, b_val) in enumerate(batch):
        n_c = ctx_tok.shape[0]
        n_t = tgt_tok.shape[0]
        if n_c > 0:
            ctx_pad[b_idx, :n_c] = ctx_tok
            ctx_valid[b_idx, :n_c] = True
        tgt_pad[b_idx, :n_t] = tgt_tok
        tgt_valid[b_idx, :n_t] = True
        tgt_q_pad[b_idx, :n_t] = q_gp
        tgt_b_pad[b_idx, :n_t] = b_val

    return {
        "context_tokens": torch.from_numpy(ctx_pad),
        "context_valid_mask": torch.from_numpy(ctx_valid),
        "target_tokens": torch.from_numpy(tgt_pad),
        "target_valid_mask": torch.from_numpy(tgt_valid),
        "target_q_gp": torch.from_numpy(tgt_q_pad),
        "target_b": torch.from_numpy(tgt_b_pad),
    }


def generate_scenarios_for_topology(
    regime: str,
    num_graphs: int,
    val_ratio: float,
    seed: int,
) -> Tuple[List[GraphDisasterScenario], List[GraphDisasterScenario]]:
    """
    Generates `num_graphs` procedural road networks of topology `regime`, splits
    base graphs into disjoint Train and Held-Out Validation sets, and simulates
    ALL 3 GP disaster types ('earthquake', 'tsunami', 'flood') on every graph.
    """
    if num_graphs <= 0:
        return [], []

    rng = np.random.default_rng(seed)
    boundaries = ["right", "left", "top", "bottom"]

    if num_graphs == 1:
        n_val_graphs = 1
        n_train_graphs = 1
        overlap_single = True
    else:
        n_val_graphs = max(1, min(num_graphs - 1, int(round(val_ratio * num_graphs))))
        n_train_graphs = num_graphs - n_val_graphs
        overlap_single = False

    train_scenarios: List[GraphDisasterScenario] = []
    val_scenarios: List[GraphDisasterScenario] = []

    for g_idx in range(num_graphs):
        g_seed = int(rng.integers(1, 1_000_000_000))
        set_all_seeds(g_seed)

        n_nodes = int(rng.integers(32, 65))
        c_clusters = int(rng.integers(3, 6))
        d_min = 0.04 if n_nodes <= 45 else 0.03

        builder = SpatialGraphGenerator(n_nodes=n_nodes, d_min=d_min)
        G_base, _ = builder.build_graph(regime=regime, C=c_clusters, rng=g_seed)
        G_base = prepare_spatial_graph(G_base, seed=g_seed, copy_graph=False)

        # Pre-extract topology-only inductive 9-dim edge features & incidence list once per base graph
        canon_edges, base_feats, edge_to_idx = extract_inductive_edge_features(
            G_base,
            use_disaster_type=False,
            disaster_type=None,
        )
        if len(canon_edges) < 4:
            continue

        incident, origin_idx = build_graph_adjacency_index(G_base, edge_to_idx)
        is_val_graph = (g_idx >= n_train_graphs)

        # Simulate ALL 3 GP disaster types on every generated graph
        for d_type in DISASTER_TYPES:
            G_dis = G_base.copy()
            boundary = str(rng.choice(boundaries))
            num_epi = int(rng.choice([1, 2])) if d_type == "earthquake" else 1
            scen_seed = int(rng.integers(1, 1_000_000_000))

            G_dis, _ = set_disaster_type(
                G_dis,
                disaster_type=d_type,
                num_epicenters=num_epi,
                boundary=boundary,
                safe_y=-3.0,
                k_steepness=0.6,
                y_offset=1.5,
                max_blockage_prob=0.92,
                seed=scen_seed,
            )
            np.random.seed((scen_seed * 131 + 17) % (2**31 - 1))
            sample_gp_disaster_realization(G_dis, max_resamples=300, allow_relaxation=True)

            n_e = len(canon_edges)
            q_arr = np.zeros(n_e, dtype=np.float32)
            b_arr = np.zeros(n_e, dtype=np.float32)
            for idx_e, (u, v) in enumerate(canon_edges):
                ed = G_dis.edges[u, v]
                q_arr[idx_e] = float(ed.get("blockage_prob", 0.0))
                b_arr[idx_e] = float(ed.get("is_blocked", 0))

            scen = GraphDisasterScenario(
                topology=regime,
                disaster_type=d_type,
                base_edge_feats=base_feats,
                disaster_onehot=encode_disaster_onehot(d_type),
                q_gp=q_arr,
                b_real=b_arr,
                node_incident_edges=incident,
                origin_node_idx=origin_idx,
            )

            if overlap_single:
                train_scenarios.append(scen)
                val_scenarios.append(scen)
            elif is_val_graph:
                val_scenarios.append(scen)
            else:
                train_scenarios.append(scen)

    return train_scenarios, val_scenarios


@torch.no_grad()
def evaluate_tnpd_loader(
    model: TNPDModel,
    loader: DataLoader,
    device: torch.device,
    lambda_bce: float = 0.20,
    pos_weight: float = 1.0,
) -> Dict[str, float]:
    model.eval()
    total_mse = 0.0
    total_mae = 0.0
    total_bce = 0.0
    total_loss = 0.0
    total_edges = 0

    all_preds: List[np.ndarray] = []
    all_bins: List[np.ndarray] = []
    batch_times_ms: List[float] = []

    pos_w_tensor = (
        torch.tensor([float(pos_weight)], dtype=torch.float32, device=device)
        if abs(float(pos_weight) - 1.0) > 1e-8
        else None
    )
    use_amp = (device.type == "cuda")

    for batch in loader:
        ctx_tok = batch["context_tokens"].to(device, non_blocking=True)
        ctx_mask = batch["context_valid_mask"].to(device, non_blocking=True)
        tgt_tok = batch["target_tokens"].to(device, non_blocking=True)
        tgt_mask = batch["target_valid_mask"].to(device, non_blocking=True)
        tgt_q = batch["target_q_gp"].to(device, non_blocking=True)
        tgt_b = batch["target_b"].to(device, non_blocking=True)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            logits = model.forward_logits(ctx_tok, tgt_tok, ctx_mask)

        if device.type == "cuda":
            torch.cuda.synchronize()
        batch_times_ms.append((time.perf_counter() - t0) * 1000.0)

        valid_logits = logits[tgt_mask].float()
        valid_preds = torch.sigmoid(valid_logits)
        valid_q = tgt_q[tgt_mask].float()
        valid_b = tgt_b[tgt_mask].float()

        n_valid = int(valid_q.numel())
        if n_valid == 0:
            continue

        mse = F.mse_loss(valid_preds, valid_q)
        mae = F.l1_loss(valid_preds, valid_q)
        bce = F.binary_cross_entropy_with_logits(valid_logits, valid_b, pos_weight=pos_w_tensor)
        loss = mse + lambda_bce * bce

        total_mse += float(mse.item()) * n_valid
        total_mae += float(mae.item()) * n_valid
        total_bce += float(bce.item()) * n_valid
        total_loss += float(loss.item()) * n_valid
        total_edges += n_valid

        all_preds.append(valid_preds.detach().cpu().numpy())
        all_bins.append(valid_b.detach().cpu().numpy())

    preds_np = np.concatenate(all_preds) if all_preds else np.zeros(1, dtype=np.float32)
    bins_np = np.concatenate(all_bins) if all_bins else np.zeros(1, dtype=np.float32)

    if len(np.unique(bins_np)) > 1:
        roc_auc = float(roc_auc_score(bins_np, preds_np))
        ap = float(average_precision_score(bins_np, preds_np))
    else:
        roc_auc = 0.5
        ap = float(np.mean(bins_np))

    denom = max(1, total_edges)
    return {
        "loss": total_loss / denom,
        "mse": total_mse / denom,
        "mae": total_mae / denom,
        "bce": total_bce / denom,
        "roc_auc": roc_auc,
        "ap": ap,
        "batch_latency_ms": float(np.mean(batch_times_ms)) if batch_times_ms else 0.0,
        "num_eval_edges": total_edges,
    }


def train_tnpd(
    num_sparse: int = 300,
    num_dense: int = 300,
    num_multidistrict: int = 300,
    num_graphs_per_type: Optional[int] = None,
    val_ratio: float = 0.15,
    epochs: int = 40,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    lambda_bce: float = 0.20,
    pos_weight: float = 1.0,
    d_model: int = 128,
    num_layers: int = 4,
    nhead: int = 4,
    dim_feedforward: int = 256,
    dropout: float = 0.1,
    use_disaster_type: bool = True,
    masks_per_scenario: int = 2,
    seed: int = 42,
    save_dir: Optional[str] = None,
    checkpoint_path: Optional[str] = None,
    metrics_path: Optional[str] = None,
    device: Optional[str] = None,
    return_summary: bool = False,
):
    if num_graphs_per_type is not None:
        num_sparse = int(num_graphs_per_type)
        num_dense = int(num_graphs_per_type)
        num_multidistrict = int(num_graphs_per_type)

    if (num_sparse + num_dense + num_multidistrict) <= 0:
        raise ValueError("Total number of generated graphs across topologies must be >= 1.")

    set_all_seeds(seed)
    if device is None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)

    if save_dir is None:
        save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints")
    os.makedirs(save_dir, exist_ok=True)

    default_ckpt_name = "best_tnpd.pt" if use_disaster_type else "best_tnpd_blind.pt"
    default_metrics_name = (
        "training_metrics_tnpd.json" if use_disaster_type else "training_metrics_tnpd_blind.json"
    )
    best_ckpt_path = checkpoint_path if checkpoint_path is not None else os.path.join(save_dir, default_ckpt_name)
    metrics_json_path = metrics_path if metrics_path is not None else os.path.join(save_dir, default_metrics_name)
    os.makedirs(os.path.dirname(os.path.abspath(best_ckpt_path)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(metrics_json_path)), exist_ok=True)

    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(dev)

    wall_start = time.perf_counter()

    mode_tag = "Hazard-Aware (One-Hot Disaster Type)" if use_disaster_type else "Blind (No Disaster Type)"
    print("=" * 108)
    print("STANDALONE DIAGONAL TRANSFORMER NEURAL PROCESS (TNP-D) — SPATIAL BLOCKAGE TRAINING")
    print("=" * 108)
    print(f"Device              : {dev} ({torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU'})")
    print(f"Architecture        : Pre-LN TNP-D (d_model={d_model}, L={num_layers}, nhead={nhead}, ffn={dim_feedforward}, drop={dropout})")
    print(f"Conditioning Mode   : {mode_tag}")
    print(
        f"Graph Counts        : sparse={num_sparse}, dense={num_dense}, multidistrict={num_multidistrict} "
        f"(x 3 GP disasters = {(num_sparse + num_dense + num_multidistrict) * 3:,} scenarios, val_ratio={val_ratio:.2f})"
    )
    print("Context Masking     : 50% Uniform (10%-50% revealed) + 50% First-Blockage Trajectory (2%-15% revealed, 1-3 blk)")
    print(f"Objective           : MSE(q_hat, q^GP) + {lambda_bce:.3f} * BCEWithLogits(logit, B_e) [pos_weight={pos_weight:.2f}]")
    print("-" * 108)

    gen_t0 = time.perf_counter()
    train_scenarios: List[GraphDisasterScenario] = []
    val_scenarios: List[GraphDisasterScenario] = []

    topo_counts = [
        ("sparse", int(num_sparse), seed + 101),
        ("dense", int(num_dense), seed + 202),
        ("multidistrict", int(num_multidistrict), seed + 303),
    ]
    for regime, count, r_seed in topo_counts:
        tr_s, va_s = generate_scenarios_for_topology(
            regime=regime,
            num_graphs=count,
            val_ratio=val_ratio,
            seed=r_seed,
        )
        train_scenarios.extend(tr_s)
        val_scenarios.extend(va_s)

    gen_elapsed = time.perf_counter() - gen_t0
    print(
        f"[Dataset Ready] Train Scenarios: {len(train_scenarios):,} | "
        f"Held-Out Val Scenarios: {len(val_scenarios):,} | Generated in {gen_elapsed:.2f}s"
    )

    train_dataset = DynamicTNPDTrainDataset(
        scenarios=train_scenarios,
        use_disaster_type=use_disaster_type,
        masks_per_scenario=masks_per_scenario,
        seed=seed + 1000,
    )
    val_dataset = FixedTNPDValDataset(
        scenarios=val_scenarios,
        use_disaster_type=use_disaster_type,
        seed=seed + 5000,
    )

    # Seed model initialization deterministically independent of graph count
    torch.manual_seed(seed + 7777)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed + 7777)

    model = TNPDModel(
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        dim_feedforward=dim_feedforward,
        dropout=dropout,
        use_disaster_type=use_disaster_type,
    ).to(dev)

    loader_gen = torch.Generator()
    loader_gen.manual_seed(seed + 8888)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_tnpd_batch,
        generator=loader_gen,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=max(batch_size, 32),
        shuffle=False,
        collate_fn=collate_tnpd_batch,
    )

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"Trainable Parameters: {num_params:,} | Train Steps/Epoch: {len(train_loader):,} | "
        f"Val Masked Graphs: {len(val_dataset):,}"
    )
    print("-" * 108)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    warmup_epochs = min(2, max(0, epochs // 10))

    def lr_lambda(ep_idx: int) -> float:
        if warmup_epochs > 0 and ep_idx < warmup_epochs:
            return float(ep_idx + 1) / float(warmup_epochs + 1)
        progress = float(ep_idx - warmup_epochs) / float(max(1, epochs - warmup_epochs))
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))
        return 0.03 + 0.97 * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    use_amp = (dev.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    pos_w_tensor = (
        torch.tensor([float(pos_weight)], dtype=torch.float32, device=dev)
        if abs(float(pos_weight) - 1.0) > 1e-8
        else None
    )

    best_val_mse = float("inf")
    best_epoch = 0
    history: List[Dict[str, Any]] = []
    model_config = model.get_config()

    header = (
        f"{'Epoch':>5} | {'TrLoss':>7} {'TrMSE':>7} {'TrBCE':>7} | "
        f"{'ValLoss':>7} {'ValMSE':>7} {'ValBCE':>7} | "
        f"{'ROC-AUC':>7} {'ValAP':>7} | {'EpTime':>7} | {'Status':>8}"
    )
    print(header)
    print("-" * len(header))

    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        train_dataset.set_epoch(epoch)
        model.train()

        tr_loss_sum = 0.0
        tr_mse_sum = 0.0
        tr_bce_sum = 0.0
        tr_edges = 0

        for batch in train_loader:
            ctx_tok = batch["context_tokens"].to(dev, non_blocking=True)
            ctx_mask = batch["context_valid_mask"].to(dev, non_blocking=True)
            tgt_tok = batch["target_tokens"].to(dev, non_blocking=True)
            tgt_mask = batch["target_valid_mask"].to(dev, non_blocking=True)
            tgt_q = batch["target_q_gp"].to(dev, non_blocking=True)
            tgt_b = batch["target_b"].to(dev, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                logits = model.forward_logits(ctx_tok, tgt_tok, ctx_mask)

            # Compute distillation MSE & calibration BCE in float32 for strict numerical accuracy
            valid_logits = logits[tgt_mask].float()
            valid_preds = torch.sigmoid(valid_logits)
            valid_q = tgt_q[tgt_mask].float()
            valid_b = tgt_b[tgt_mask].float()

            n_valid = int(valid_q.numel())
            if n_valid == 0:
                continue

            loss_mse = F.mse_loss(valid_preds, valid_q)
            loss_bce = F.binary_cross_entropy_with_logits(
                valid_logits, valid_b, pos_weight=pos_w_tensor
            )
            loss = loss_mse + lambda_bce * loss_bce

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            tr_loss_sum += float(loss.item()) * n_valid
            tr_mse_sum += float(loss_mse.item()) * n_valid
            tr_bce_sum += float(loss_bce.item()) * n_valid
            tr_edges += n_valid

        scheduler.step()

        denom = max(1, tr_edges)
        tr_loss = tr_loss_sum / denom
        tr_mse = tr_mse_sum / denom
        tr_bce = tr_bce_sum / denom

        val_metrics = evaluate_tnpd_loader(
            model=model,
            loader=val_loader,
            device=dev,
            lambda_bce=lambda_bce,
            pos_weight=pos_weight,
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
                    "model_type": "tnpd",
                    "trainable_params": num_params,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_metrics": val_metrics,
                    "config": model_config,
                    "training_args": {
                        "num_sparse": num_sparse,
                        "num_dense": num_dense,
                        "num_multidistrict": num_multidistrict,
                        "val_ratio": val_ratio,
                        "epochs": epochs,
                        "batch_size": batch_size,
                        "lr": lr,
                        "lambda_bce": lambda_bce,
                        "pos_weight": pos_weight,
                        "use_disaster_type": use_disaster_type,
                        "seed": seed,
                    },
                },
                best_ckpt_path,
            )

        ep_elapsed = time.perf_counter() - ep_t0
        rec = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": tr_loss,
            "train_mse": tr_mse,
            "train_bce": tr_bce,
            "val_loss": val_metrics["loss"],
            "val_mse": val_metrics["mse"],
            "val_mae": val_metrics["mae"],
            "val_bce": val_metrics["bce"],
            "val_roc_auc": val_metrics["roc_auc"],
            "val_ap": val_metrics["ap"],
            "epoch_time_sec": ep_elapsed,
        }
        history.append(rec)

        print(
            f"{epoch:5d} | {tr_loss:7.4f} {tr_mse:7.4f} {tr_bce:7.4f} | "
            f"{val_metrics['loss']:7.4f} {val_metrics['mse']:7.4f} {val_metrics['bce']:7.4f} | "
            f"{val_metrics['roc_auc']:7.4f} {val_metrics['ap']:7.4f} | "
            f"{ep_elapsed:6.2f}s | {status_str:>8}"
        )

    total_wall_sec = time.perf_counter() - wall_start
    peak_gpu_mem_mb = (
        float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2))
        if (dev.type == "cuda" and torch.cuda.is_available())
        else 0.0
    )

    if os.path.exists(best_ckpt_path):
        ckpt_obj = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
        if isinstance(ckpt_obj, dict):
            ckpt_obj["train_wall_time_sec"] = total_wall_sec
            ckpt_obj["train_peak_gpu_mem_mb"] = peak_gpu_mem_mb
            torch.save(ckpt_obj, best_ckpt_path)
            model.load_state_dict(ckpt_obj["model_state_dict"])

    summary_payload = {
        "model_type": "tnpd",
        "use_disaster_type": use_disaster_type,
        "trainable_params": num_params,
        "num_sparse": num_sparse,
        "num_dense": num_dense,
        "num_multidistrict": num_multidistrict,
        "num_train_scenarios": len(train_scenarios),
        "num_val_scenarios": len(val_scenarios),
        "best_epoch": best_epoch,
        "best_val_mse": best_val_mse,
        "train_wall_time_sec": total_wall_sec,
        "train_peak_gpu_mem_mb": peak_gpu_mem_mb,
        "best_checkpoint_path": best_ckpt_path,
        "config": model_config,
        "history": history,
    }

    with open(metrics_json_path, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    print("-" * len(header))
    print(
        f"Training Complete [TNP-D, use_disaster_type={use_disaster_type}]! "
        f"Best Val GP MSE: {best_val_mse:.4f} (Epoch {best_epoch}) | "
        f"Wall-Clock Time: {total_wall_sec:.2f}s | Peak GPU Mem: {peak_gpu_mem_mb:.2f} MB"
    )
    print(f"Saved Best Weights : {best_ckpt_path}")
    print(f"Saved Metrics Log  : {metrics_json_path}")

    if return_summary:
        return model, best_ckpt_path, summary_payload
    return model, best_ckpt_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Standalone Diagonal Transformer Neural Process (TNP-D) Spatial Blockage Training"
    )
    # Graph count flags
    parser.add_argument("--num_sparse", "--num-sparse", dest="num_sparse", type=int, default=300,
                        help="Number of procedural sparse graphs to generate (default: 300)")
    parser.add_argument("--num_dense", "--num-dense", dest="num_dense", type=int, default=300,
                        help="Number of procedural dense graphs to generate (default: 300)")
    parser.add_argument("--num_multidistrict", "--num-multidistrict", dest="num_multidistrict", type=int, default=300,
                        help="Number of procedural multi-district graphs to generate (default: 300)")
    parser.add_argument("--num_graphs_per_type", "--num-graphs-per-type", dest="num_graphs_per_type",
                        type=int, default=None,
                        help="Optional int overriding --num_sparse, --num_dense, and --num_multidistrict")
    parser.add_argument("--val_ratio", "--val-ratio", dest="val_ratio", type=float, default=0.15,
                        help="Fraction of generated base graphs held out for validation (default: 0.15)")

    # Architecture flags
    parser.add_argument("--d_model", "--d-model", dest="d_model", type=int, default=128,
                        help="Transformer token embedding dimension (default: 128)")
    parser.add_argument("--num_layers", "--num-layers", dest="num_layers", type=int, default=4,
                        help="Number of Pre-LN TNP-D Transformer layers (default: 4)")
    parser.add_argument("--nhead", type=int, default=4,
                        help="Number of attention heads (default: 4)")
    parser.add_argument("--dim_feedforward", "--dim-feedforward", dest="dim_feedforward", type=int, default=256,
                        help="Transformer FFN hidden dimension (default: 256)")
    parser.add_argument("--dropout", type=float, default=0.1,
                        help="Transformer dropout probability (default: 0.1)")

    dis_group = parser.add_mutually_exclusive_group()
    dis_group.add_argument("--use_disaster_type", "--use-disaster-type", dest="use_disaster_type",
                           action="store_true", default=True,
                           help="Include one-hot [Earthquake, Tsunami, Flood] in edge tokens (default: True)")
    dis_group.add_argument("--no_disaster_type", "--no-disaster-type", dest="use_disaster_type",
                           action="store_false",
                           help="Ablate disaster one-hot vector for blind hazard inference")

    # Optimization flags
    parser.add_argument("--epochs", type=int, default=40,
                        help="Number of training epochs (default: 40)")
    parser.add_argument("--batch_size", "--batch-size", dest="batch_size", type=int, default=32,
                        help="Mini-batch size of masked graph scenarios (default: 32)")
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="Peak AdamW learning rate (default: 1e-3)")
    parser.add_argument("--weight_decay", "--weight-decay", dest="weight_decay", type=float, default=1e-4,
                        help="AdamW weight decay (default: 1e-4)")
    parser.add_argument("--lambda_bce", "--lambda-bce", dest="lambda_bce", type=float, default=0.20,
                        help="Weight on binary calibration BCEWithLogits loss (default: 0.20)")
    parser.add_argument("--pos_weight", "--pos-weight", dest="pos_weight", type=float, default=1.0,
                        help="Positive class weight for BCEWithLogitsLoss (default: 1.0)")
    parser.add_argument("--masks_per_scenario", "--masks-per-scenario", dest="masks_per_scenario",
                        type=int, default=2,
                        help="Dynamic context masks sampled per scenario per epoch (default: 2)")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Explicit checkpoint path (default: tnpd/checkpoints/best_tnpd[_blind].pt)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42)")
    parser.add_argument("--device", type=str, default=None,
                        help="Compute device ('cuda', 'cpu', or None for auto-detect)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_tnpd(
        num_sparse=args.num_sparse,
        num_dense=args.num_dense,
        num_multidistrict=args.num_multidistrict,
        num_graphs_per_type=args.num_graphs_per_type,
        val_ratio=args.val_ratio,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        lambda_bce=args.lambda_bce,
        pos_weight=args.pos_weight,
        d_model=args.d_model,
        num_layers=args.num_layers,
        nhead=args.nhead,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
        use_disaster_type=args.use_disaster_type,
        masks_per_scenario=args.masks_per_scenario,
        seed=args.seed,
        checkpoint_path=args.checkpoint,
        device=args.device,
    )
