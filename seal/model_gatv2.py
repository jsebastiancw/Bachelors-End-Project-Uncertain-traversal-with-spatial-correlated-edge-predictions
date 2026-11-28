"""
seal/model_gatv2.py
Separate Edge-Aware GATv2 Variant of Inductive SEAL (`SEALGatv2Model`)
for Spatial Edge Blockage Prediction in PyTorch & PyTorch Geometric.

References:
- Zhang, M., & Chen, Y. (2018). Link Prediction Based on Graph Neural Networks (SEAL).
  Advances in Neural Information Processing Systems (NeurIPS 2018).
- Brody, S., Alon, U., & Yahav, E. (2022). How Attentive are Graph Attention Networks? (GATv2).
  International Conference on Learning Representations (ICLR 2022).
"""

import os
import math
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import networkx as nx
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data, Batch
from torch_geometric.nn import GATv2Conv
from torch_geometric.nn.aggr import SortAggregation

from seal.model import (
    STATUS_CLEAR,
    STATUS_BLOCKED,
    STATUS_UNKNOWN,
    NODE_FEATURE_DIM,
    EDGE_FEATURE_DIM,
    parse_edge_status,
    normalize_edge_status_dict,
    prepare_spatial_graph,
    load_canonical_network,
    compute_drnl,
    _GraphExtractionCache,
    extract_enclosing_subgraph,
    extract_batch_subgraphs,
)


class SEALGatv2Model(nn.Module):
    """
    Edge-Aware GATv2 Variant of Inductive SEAL for Spatial Edge Blockage Prediction:
      1. Identical Inductive Input Pipeline (57-dim node features, 14-dim edge features)
         and identical Linear + LayerNorm + SiLU node/edge encoders as `SEALModel`.
      2. 3 layers of Multi-Head Edge-Aware `GATv2Conv` Message Passing (`edge_dim=hidden_dim`,
         `add_self_loops=True`, `fill_value="mean"`, `negative_slope=0.2`, `share_weights=False`)
         preserving LayerNorm, SiLU, residual connections, and Jumping Knowledge concatenation.
      3. Identical PyG SortAggregation (`sortpool_k=16`) + 1D CNN Feature Extractor.
      4. Identical Target Endpoint Pairwise Readout + MLP + Sigmoid Head -> q_hat_e in [0, 1].
    """
    def __init__(
        self,
        node_in_dim: int = NODE_FEATURE_DIM,
        edge_in_dim: int = EDGE_FEATURE_DIM,
        hidden_dim: int = 64,
        num_layers: int = 3,
        heads: int = 4,
        sortpool_k: int = 16,
        dropout: float = 0.1,
        attn_dropout: float = 0.1,
    ):
        super().__init__()
        assert hidden_dim > 0 and heads > 0, "hidden_dim and heads must be positive integers."
        assert hidden_dim % heads == 0, (
            f"hidden_dim ({hidden_dim}) must be divisible by heads ({heads})."
        )

        self.node_in_dim = node_in_dim
        self.edge_in_dim = edge_in_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.heads = heads
        self.out_channels_per_head = hidden_dim // heads
        self.sortpool_k = sortpool_k
        self.dropout = dropout
        self.attn_dropout = attn_dropout

        self.node_encoder = nn.Sequential(
            nn.Linear(node_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.edge_encoder = nn.Sequential(
            nn.Linear(edge_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(
                GATv2Conv(
                    in_channels=hidden_dim,
                    out_channels=self.out_channels_per_head,
                    heads=heads,
                    concat=True,
                    negative_slope=0.2,
                    dropout=attn_dropout,
                    add_self_loops=True,
                    edge_dim=hidden_dim,
                    fill_value="mean",
                    share_weights=False,
                )
            )
            self.norms.append(nn.LayerNorm(hidden_dim))

        total_gnn_dim = hidden_dim * num_layers

        # Identical SortPooling (Zhang et al., AAAI 2018 / NeurIPS 2018 SEAL) + 1D CNN
        self.sort_pool = SortAggregation(k=sortpool_k)
        self.conv1d_1 = nn.Conv1d(
            in_channels=1,
            out_channels=16,
            kernel_size=total_gnn_dim,
            stride=total_gnn_dim,
        )
        self.maxpool1d = nn.MaxPool1d(kernel_size=2, stride=2)
        self.conv1d_2 = nn.Conv1d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1)
        conv1d_out_len = max(1, sortpool_k // 2)
        sortpool_flat_dim = 32 * conv1d_out_len

        # Identical target endpoint readout + SortPooling + target edge spatial context
        readout_dim = sortpool_flat_dim + 2 * total_gnn_dim + 2 * node_in_dim + 12

        self.head = nn.Sequential(
            nn.Linear(readout_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward_logits(
        self,
        data: Union[Data, Batch],
        return_attention_weights: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]]:
        """
        Computes raw blockage logits for a PyG `Data` or `Batch` of enclosing subgraphs.
        When `return_attention_weights=True`, returns `(logits, attention_weights_per_layer)`
        where each entry is `(attn_edge_index, attn_alpha)` from the corresponding `GATv2Conv` layer.
        """
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr
        batch = (
            data.batch
            if hasattr(data, "batch") and data.batch is not None
            else torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        )
        ptr = (
            data.ptr
            if hasattr(data, "ptr") and data.ptr is not None
            else torch.tensor([0, x.size(0)], dtype=torch.long, device=x.device)
        )

        h = self.node_encoder(x)
        e_emb = self.edge_encoder(edge_attr)

        layer_outputs = []
        attention_weights: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for conv, norm in zip(self.convs, self.norms):
            if return_attention_weights:
                h_next, attn_tuple = conv(
                    h, edge_index, edge_attr=e_emb, return_attention_weights=True
                )
                attention_weights.append(attn_tuple)
            else:
                h_next = conv(h, edge_index, edge_attr=e_emb)
            h = norm(h + F.silu(h_next))
            layer_outputs.append(h)

        # Jumping Knowledge concatenation across all GATv2Conv layers: (TotalNodes, L * hidden_dim)
        h_cat = torch.cat(layer_outputs, dim=-1)

        # Deterministic structural tie-breaker on last channel for stable SortAggregation ordering
        if hasattr(data, "drnl") and data.drnl is not None:
            drnl_bonus = -0.01 * data.drnl.float().unsqueeze(-1)
            h_for_sort = torch.cat([h_cat[:, :-1], h_cat[:, -1:] + drnl_bonus], dim=-1)
        else:
            h_for_sort = h_cat

        # 1. SortPooling + 1D CNN
        pooled = self.sort_pool(h_for_sort, batch)  # (B, sortpool_k * total_gnn_dim)
        bsz = pooled.size(0)
        pooled_1d = pooled.view(bsz, 1, self.sortpool_k * h_cat.size(-1))
        c1 = F.silu(self.conv1d_1(pooled_1d))       # (B, 16, sortpool_k)
        c1 = self.maxpool1d(c1)                     # (B, 16, sortpool_k // 2)
        c2 = F.silu(self.conv1d_2(c1))              # (B, 32, sortpool_k // 2)
        sortpool_vec = c2.reshape(bsz, -1)

        # 2. Target Link Endpoint Embeddings (indices ptr[:-1] and ptr[:-1] + 1 are always u and v)
        u_idx = ptr[:-1]
        sub_sizes = ptr[1:] - ptr[:-1]
        v_idx = torch.where(sub_sizes > 1, u_idx + 1, u_idx)

        h_u = h_cat[u_idx]
        h_v = h_cat[v_idx]
        endpoint_sum = h_u + h_v
        endpoint_diff = torch.abs(h_u - h_v)

        x_u = x[u_idx]
        x_v = x[v_idx]
        raw_pair = torch.cat([0.5 * (x_u + x_v), torch.abs(x_u - x_v)], dim=-1)

        target_feat = data.target_edge_feat.view(bsz, -1)

        combined = torch.cat([sortpool_vec, endpoint_sum, endpoint_diff, raw_pair, target_feat], dim=-1)
        logits = self.head(combined).squeeze(-1)

        if return_attention_weights:
            return logits, attention_weights
        return logits

    def forward(
        self,
        data: Union[Data, Batch],
        return_attention_weights: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]]:
        """
        Returns predicted blockage probabilities q_hat_e in [0, 1].
        When `return_attention_weights=True`, returns `(probs, attention_weights_per_layer)`.
        """
        if return_attention_weights:
            logits, attn_weights = self.forward_logits(data, return_attention_weights=True)
            return torch.sigmoid(logits), attn_weights
        return torch.sigmoid(self.forward_logits(data, return_attention_weights=False))

    @torch.no_grad()
    def predict_edges(
        self,
        nx_graph: Union[nx.Graph, nx.DiGraph],
        edge_status_dict: Optional[Dict[Tuple[int, int], Union[int, str, float]]],
        target_edges: Optional[Sequence[Tuple[int, int]]] = None,
        k_hop: int = 2,
        batch_size: int = 256,
        max_sub_nodes: Optional[int] = 150,
    ) -> Dict[Tuple[int, int], float]:
        """
        Fast, batched inference method predicting blockage probabilities q_hat_e in [0, 1]
        for all `target_edges` in `nx_graph` conditioned on `edge_status_dict`.
        """
        was_training = self.training
        self.eval()
        device = next(self.parameters()).device

        G = prepare_spatial_graph(nx_graph, copy_graph=False)
        norm_status = normalize_edge_status_dict(G, edge_status_dict)

        if target_edges is None:
            target_edges = [
                (u, v) for u, v in nx_graph.edges()
                if norm_status.get((u, v), STATUS_UNKNOWN) == STATUS_UNKNOWN
            ]
        else:
            target_edges = list(target_edges)

        if len(target_edges) == 0:
            if was_training:
                self.train()
            return {}

        cache = _GraphExtractionCache(G, norm_status)

        unique_queries: List[Tuple[int, int]] = []
        canon_to_idx: Dict[Tuple[int, int], int] = {}
        query_map: List[int] = []

        for u, v in target_edges:
            ckey = (min(u, v), max(u, v)) if not isinstance(u, str) else (u, v)
            if ckey not in canon_to_idx:
                canon_to_idx[ckey] = len(unique_queries)
                unique_queries.append((u, v))
            query_map.append(canon_to_idx[ckey])

        subgraphs = [
            extract_enclosing_subgraph(cache, q_edge, k_hop=k_hop, max_sub_nodes=max_sub_nodes)
            for q_edge in unique_queries
        ]

        preds_unique: List[float] = []
        for start in range(0, len(subgraphs), batch_size):
            batch_data = Batch.from_data_list(subgraphs[start : start + batch_size]).to(device)
            probs = self.forward(batch_data).detach().cpu().numpy().ravel()
            preds_unique.extend(float(np.clip(p, 0.0, 1.0)) for p in probs)

        if was_training:
            self.train()

        return {
            edge: preds_unique[query_map[idx]]
            for idx, edge in enumerate(target_edges)
        }


class SEALGatv2Predictor:
    """
    High-level wrapper around `SEALGatv2Model` that loads trained weights (if available)
    and exposes `.predict_edges(...)` along with identical MARVEL and SEVAC integration
    utilities as `SEALPredictor`.
    """
    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        device: Optional[Union[str, torch.device]] = None,
        hidden_dim: int = 64,
        num_layers: int = 3,
        heads: int = 4,
        sortpool_k: int = 16,
        dropout: float = 0.1,
        attn_dropout: float = 0.1,
    ):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        if checkpoint_path is None:
            ckpt_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints")
            for candidate in ("best_gatv2_k2.pt", "best_gatv2_model.pt"):
                cand_path = os.path.join(ckpt_dir, candidate)
                if os.path.exists(cand_path):
                    checkpoint_path = cand_path
                    break

        self.checkpoint_path = checkpoint_path
        self.train_wall_time_sec: Optional[float] = None
        self.model = SEALGatv2Model(
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            heads=heads,
            sortpool_k=sortpool_k,
            dropout=dropout,
            attn_dropout=attn_dropout,
        ).to(self.device)

        if checkpoint_path is not None and os.path.exists(checkpoint_path):
            ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
            if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
                self.train_wall_time_sec = ckpt.get("train_wall_time_sec")
                cfg = ckpt.get("config", {})
                if cfg:
                    self.model = SEALGatv2Model(
                        node_in_dim=cfg.get("node_in_dim", NODE_FEATURE_DIM),
                        edge_in_dim=cfg.get("edge_in_dim", EDGE_FEATURE_DIM),
                        hidden_dim=cfg.get("hidden_dim", hidden_dim),
                        num_layers=cfg.get("num_layers", num_layers),
                        heads=cfg.get("heads", heads),
                        sortpool_k=cfg.get("sortpool_k", sortpool_k),
                        dropout=cfg.get("dropout", dropout),
                        attn_dropout=cfg.get("attn_dropout", attn_dropout),
                    ).to(self.device)
                self.model.load_state_dict(ckpt["model_state_dict"])
            else:
                self.model.load_state_dict(ckpt)
        self.model.eval()

    def predict_edges(
        self,
        nx_graph: Union[nx.Graph, nx.DiGraph],
        edge_status_dict: Optional[Dict[Tuple[int, int], Union[int, str, float]]],
        target_edges: Optional[Sequence[Tuple[int, int]]] = None,
        k_hop: int = 2,
        batch_size: int = 256,
        max_sub_nodes: Optional[int] = 150,
    ) -> Dict[Tuple[int, int], float]:
        return self.model.predict_edges(
            nx_graph=nx_graph,
            edge_status_dict=edge_status_dict,
            target_edges=target_edges,
            k_hop=k_hop,
            batch_size=batch_size,
            max_sub_nodes=max_sub_nodes,
        )

    def update_marvel_adj_and_entropy(
        self,
        nx_graph: Union[nx.Graph, nx.DiGraph],
        adj_matrix: torch.Tensor,
        node_mapping: Dict[int, int],
        edge_status_dict: Dict[Tuple[int, int], Union[int, str, float]],
        target_edges: Optional[Sequence[Tuple[int, int]]] = None,
        k_hop: int = 2,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[Tuple[int, int], float]]:
        """
        Seamless adapter for `marvel_modernized/MARVEL/Env_724.py`:
        Predicts blockage probabilities q_hat_e for unobserved k-hop edges, converts them
        to traversal probabilities p_hat_e = 1 - q_hat_e, updates MARVEL's dynamic
        `adj_matrix`, and returns the updated graph entropy H(G).
        """
        q_hat = self.predict_edges(nx_graph, edge_status_dict, target_edges=target_edges, k_hop=k_hop)
        updated_adj = adj_matrix.clone()
        eps = 1e-8
        total_entropy = torch.tensor(0.0, dtype=torch.float32, device=adj_matrix.device)

        for (u, v), q_e in q_hat.items():
            p_pass = float(np.clip(1.0 - q_e, 0.0, 1.0))
            if u in node_mapping and v in node_mapping:
                iu, iv = node_mapping[u], node_mapping[v]
                updated_adj[iu, iv] = p_pass
                if not nx_graph.is_directed():
                    updated_adj[iv, iu] = p_pass
            if 0.0 < p_pass < 1.0:
                h_e = -(p_pass * math.log(p_pass + eps) + (1.0 - p_pass) * math.log(1.0 - p_pass + eps))
                total_entropy = total_entropy + h_e

        return updated_adj, total_entropy, q_hat

    def build_sevac_edge_features(
        self,
        nx_graph: Union[nx.Graph, nx.DiGraph],
        edge_status_dict: Dict[Tuple[int, int], Union[int, str, float]],
        time_budget: float,
        k_hop: int = 2,
    ) -> Tuple[np.ndarray, Dict[Tuple[int, int], float]]:
        """
        Seamless adapter for `sevac/code/SEVAC/`:
        Computes predicted blockage probabilities q_hat_e for all edges and constructs
        an augmented state-action feature vector [time_budget * (1 - q_hat_e), (1 - q_hat_e), q_hat_e].
        """
        all_edges = list(nx_graph.edges())
        norm_status = normalize_edge_status_dict(nx_graph, edge_status_dict)
        unknown_edges = [e for e in all_edges if norm_status.get(e, STATUS_UNKNOWN) == STATUS_UNKNOWN]
        q_hat = self.predict_edges(nx_graph, edge_status_dict, target_edges=unknown_edges, k_hop=k_hop)

        full_q: Dict[Tuple[int, int], float] = {}
        surv_probs = np.zeros(len(all_edges), dtype=np.float64)
        for idx, e in enumerate(all_edges):
            st = norm_status.get(e, STATUS_UNKNOWN)
            if st == STATUS_CLEAR:
                q_val = 0.0
            elif st == STATUS_BLOCKED:
                q_val = 1.0
            else:
                q_val = float(q_hat.get(e, 0.25))
            full_q[e] = q_val
            surv_probs[idx] = 1.0 - q_val

        phi_augmented = np.concatenate([
            float(time_budget) * surv_probs,
            surv_probs,
            1.0 - surv_probs,
        ])
        return phi_augmented, full_q


_DEFAULT_GATV2_PREDICTOR: Optional[SEALGatv2Predictor] = None


def predict_edges(
    nx_graph: Union[nx.Graph, nx.DiGraph],
    edge_status_dict: Optional[Dict[Tuple[int, int], Union[int, str, float]]],
    target_edges: Optional[Sequence[Tuple[int, int]]] = None,
    k_hop: int = 2,
    model: Optional[Union[SEALGatv2Model, SEALGatv2Predictor]] = None,
    checkpoint_path: Optional[str] = None,
) -> Dict[Tuple[int, int], float]:
    """
    Top-level functional inference API for `SEALGatv2Model`:
        predict_edges(nx_graph, edge_status_dict, target_edges, k_hop=2) -> Dict[edge, float]
    """
    global _DEFAULT_GATV2_PREDICTOR
    if model is not None:
        return model.predict_edges(
            nx_graph=nx_graph,
            edge_status_dict=edge_status_dict,
            target_edges=target_edges,
            k_hop=k_hop,
        )
    if checkpoint_path is not None:
        predictor = SEALGatv2Predictor(checkpoint_path=checkpoint_path)
        return predictor.predict_edges(
            nx_graph=nx_graph,
            edge_status_dict=edge_status_dict,
            target_edges=target_edges,
            k_hop=k_hop,
        )
    if _DEFAULT_GATV2_PREDICTOR is None:
        _DEFAULT_GATV2_PREDICTOR = SEALGatv2Predictor()
    return _DEFAULT_GATV2_PREDICTOR.predict_edges(
        nx_graph=nx_graph,
        edge_status_dict=edge_status_dict,
        target_edges=target_edges,
        k_hop=k_hop,
    )
