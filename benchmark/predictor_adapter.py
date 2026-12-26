"""
benchmark/predictor_adapter.py
Unified Pluggable Spatial Edge-Blockage Predictor Adapter for RL Routing Agents
(SEVAC and MARVEL) across procedural and canonical transportation networks.

Supported `--predictor` choices:
  - `none`:      Pure reactive baseline (returns empty prediction map `{}`).
  - `tnpd`:      Loads frozen TNP-D checkpoint (`tnpd/checkpoints/best_tnpd.pt` or custom path).
                 Conditions globally on ALL observed roads across `G` (`Clear` + `Blocked`)
                 and `disaster_type`, returning predictions strictly for unobserved edges
                 within `k_hop` topological hops of `anchor_nodes`.
  - `seal`:      Loads frozen SEAL GINEConv checkpoint (`seal/checkpoints/best_seal_k{k}.pt`)
                 and calls `predict_edges(...)` on the local `k_hop` unobserved edges.
  - `gatv2`:     Loads frozen SEAL GATv2Conv checkpoint (`seal/checkpoints/best_gatv2_k{k}.pt`)
                 and calls `predict_edges(...)` on the local `k_hop` unobserved edges.
  - `gp_oracle`: Upper-bound spatial oracle returning exact simulator `q_e^GP` for the
                 local `k_hop` unobserved edges.

Speed & Caching Guardrails:
  1. Strict weight freezing (`model.eval()`, `requires_grad_(False)`, `torch.no_grad()`).
  2. Observation-state change detection & bounded LRU cache keyed by
     `(graph_id, canonical_observed_state, canonical_anchors, k_hop, disaster_type, oracle_id)`
     so forward passes ONLY execute when the observed edge set `edge_status_dict` (or local
     anchor set after a new observation) actually changes.
"""

from __future__ import annotations

from collections import OrderedDict
import os
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import networkx as nx
import numpy as np
import torch

from seal.model import SEALPredictor
from seal.model_gatv2 import SEALGatv2Predictor
from tnpd.model import (
    STATUS_BLOCKED,
    STATUS_CLEAR,
    STATUS_UNKNOWN,
    TNPDPredictor,
    get_k_hop_unobserved_edges,
    parse_edge_status,
    prepare_spatial_graph,
)

WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

SUPPORTED_PREDICTORS: Tuple[str, ...] = (
    "none",
    "tnpd",
    "seal",
    "gatv2",
    "gp_oracle",
)


def _canonical_undir_pair(u: Any, v: Any) -> Tuple[Any, Any]:
    try:
        return (u, v) if u <= v else (v, u)
    except TypeError:
        return (u, v) if str(u) <= str(v) else (v, u)


def _resolve_seal_checkpoint(
    variant: str,
    k_hop: int,
    custom_ckpt: Optional[str] = None,
) -> str:
    if custom_ckpt is not None and os.path.exists(custom_ckpt):
        return custom_ckpt

    ckpt_dir = os.path.join(WORKSPACE_ROOT, "seal", "checkpoints")
    prefix = "best_seal" if variant == "seal" else "best_gatv2"
    candidates = [
        os.path.join(ckpt_dir, f"{prefix}_k{int(k_hop)}.pt"),
        os.path.join(ckpt_dir, f"{prefix}_k2.pt"),
        os.path.join(ckpt_dir, f"{prefix}_k3.pt"),
        os.path.join(ckpt_dir, f"{prefix}_k4.pt"),
        os.path.join(ckpt_dir, f"{prefix}_model.pt"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        f"Could not locate checkpoint for predictor '{variant}' in {ckpt_dir}."
    )


def _freeze_torch_module(module: Optional[torch.nn.Module]) -> None:
    if module is None:
        return
    module.eval()
    for param in module.parameters():
        param.requires_grad_(False)


class UnifiedPredictorAdapter:
    """
    Thin, unified spatial predictor interface for SEVAC and MARVEL.

    Exposes:
      - `predict_local_subgraph(nx_graph, edge_status_dict, anchor_nodes, k_hop=None, disaster_type=None)`
      - `predict_edges(nx_graph, edge_status_dict, target_edges=None, k_hop=None, disaster_type=None)`
      - `set_oracle_gp_probs(gp_probs, realization_id=None)` (used only when `name == 'gp_oracle'`)
      - `reset_episode_cache()`
    """

    def __init__(
        self,
        predictor_name: str = "tnpd",
        k_hop: int = 2,
        device: Optional[Union[str, torch.device]] = None,
        tnpd_ckpt: Optional[str] = None,
        seal_ckpt: Optional[str] = None,
        gatv2_ckpt: Optional[str] = None,
        max_cache_entries: int = 4096,
    ):
        clean_name = (
            "none"
            if predictor_name is None
            else str(predictor_name).strip().lower()
        )
        if clean_name not in SUPPORTED_PREDICTORS:
            raise ValueError(
                f"Unsupported predictor '{predictor_name}'. "
                f"Expected one of {SUPPORTED_PREDICTORS}."
            )

        self.name: str = clean_name
        self.k_hop: int = max(1, int(k_hop))
        if device is None or str(device) == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.checkpoint_path: Optional[str] = None
        self.backend: Any = None
        self._spatial_graph_cache: Dict[str, nx.Graph] = {}
        self._prediction_cache: "OrderedDict[Any, Dict[Tuple[int, int], float]]" = OrderedDict()
        self._max_cache_entries: int = max(128, int(max_cache_entries))

        # Step-level state tracking to skip redundant queries when edge_status_dict is unchanged
        self._last_obs_signature: Optional[Tuple[Any, ...]] = None
        self._last_anchor_signature: Optional[Tuple[Any, ...]] = None
        self._last_local_result: Dict[Tuple[int, int], float] = {}

        # Active ground-truth GP probability lookup for `gp_oracle`
        self._oracle_gp_probs: Dict[Tuple[int, int], float] = {}
        self._oracle_realization_id: Any = None

        # Telemetry counters
        self.num_queries: int = 0
        self.num_forward_passes: int = 0
        self.num_cache_hits: int = 0

        if self.name == "tnpd":
            resolved_ckpt = tnpd_ckpt or os.path.join(
                WORKSPACE_ROOT, "tnpd", "checkpoints", "best_tnpd.pt"
            )
            if not os.path.exists(resolved_ckpt):
                raise FileNotFoundError(f"TNP-D checkpoint not found: {resolved_ckpt}")
            self.checkpoint_path = resolved_ckpt
            self.backend = TNPDPredictor(
                checkpoint_path=resolved_ckpt,
                device=self.device,
                use_disaster_type=True,
            )
            _freeze_torch_module(self.backend.model)

        elif self.name == "seal":
            resolved_ckpt = _resolve_seal_checkpoint("seal", self.k_hop, seal_ckpt)
            self.checkpoint_path = resolved_ckpt
            self.backend = SEALPredictor(
                checkpoint_path=resolved_ckpt,
                device=self.device,
            )
            _freeze_torch_module(self.backend.model)

        elif self.name == "gatv2":
            resolved_ckpt = _resolve_seal_checkpoint("gatv2", self.k_hop, gatv2_ckpt)
            self.checkpoint_path = resolved_ckpt
            self.backend = SEALGatv2Predictor(
                checkpoint_path=resolved_ckpt,
                device=self.device,
            )
            _freeze_torch_module(self.backend.model)

    @property
    def is_active(self) -> bool:
        return self.name != "none"

    def reset_episode_cache(self) -> None:
        """
        Resets per-episode step-change pointers while retaining cross-rollout LRU
        memoization for identical `(graph, observed_edges, anchors)` states.
        """
        self._last_obs_signature = None
        self._last_anchor_signature = None
        self._last_local_result = {}

    def clear_all_caches(self) -> None:
        self.reset_episode_cache()
        self._prediction_cache.clear()

    def set_oracle_gp_probs(
        self,
        gp_probs: Optional[Dict[Any, float]],
        realization_id: Any = None,
    ) -> None:
        """
        Registers the active scenario realization's true GP marginal probabilities
        `q_e^GP` for `--predictor gp_oracle`. Supports both tuple keys `(u, v)` and
        serialized string keys `"u->v"`.
        """
        parsed: Dict[Tuple[int, int], float] = {}
        if gp_probs:
            for k, val in gp_probs.items():
                q = float(np.clip(float(val), 0.0, 1.0))
                if isinstance(k, tuple) and len(k) == 2:
                    u, v = int(k[0]), int(k[1])
                elif isinstance(k, str) and "->" in k:
                    u_s, v_s = k.split("->", 1)
                    u, v = int(u_s), int(v_s)
                else:
                    continue
                parsed[(u, v)] = q
                if (v, u) not in parsed:
                    parsed[(v, u)] = q
        self._oracle_gp_probs = parsed
        self._oracle_realization_id = realization_id
        self.reset_episode_cache()

    def _get_prepared_spatial_graph(
        self,
        nx_graph: Union[nx.Graph, nx.DiGraph],
    ) -> nx.Graph:
        g_name = str(nx_graph.graph.get("name", ""))
        cache_key = f"{g_name}_{nx_graph.number_of_nodes()}_{nx_graph.number_of_edges()}"
        if g_name and cache_key in self._spatial_graph_cache:
            return self._spatial_graph_cache[cache_key]
        G_sp = prepare_spatial_graph(nx_graph, copy_graph=True)
        if g_name:
            self._spatial_graph_cache[cache_key] = G_sp
        return G_sp

    @staticmethod
    def _build_observed_signature(
        edge_status_dict: Optional[Dict[Tuple[Any, Any], Any]],
    ) -> Tuple[Tuple[Tuple[int, int], int], ...]:
        """
        Builds a compact, deterministic, undirected canonical signature of ONLY the
        observed (`STATUS_CLEAR` or `STATUS_BLOCKED`) edges in `edge_status_dict`.
        """
        if not edge_status_dict:
            return ()
        obs_map: Dict[Tuple[int, int], int] = {}
        for k, raw_st in edge_status_dict.items():
            if not isinstance(k, tuple) or len(k) != 2:
                continue
            st = parse_edge_status(raw_st)
            if st in (STATUS_CLEAR, STATUS_BLOCKED):
                u, v = int(k[0]), int(k[1])
                ckey = (u, v) if u <= v else (v, u)
                # Blocked takes precedence if asymmetric status was passed
                prev = obs_map.get(ckey, STATUS_CLEAR)
                obs_map[ckey] = STATUS_BLOCKED if (st == STATUS_BLOCKED or prev == STATUS_BLOCKED) else STATUS_CLEAR
        return tuple(sorted(obs_map.items()))

    @staticmethod
    def _expand_to_graph_edges(
        nx_graph: Union[nx.Graph, nx.DiGraph],
        raw_preds: Dict[Tuple[Any, Any], float],
    ) -> Dict[Tuple[int, int], float]:
        """
        Normalizes predicted edge keys so both `(u, v)` and `(v, u)` present in
        `nx_graph` map cleanly to `float(q_hat_e)` in `[0, 1]`.
        """
        if not raw_preds:
            return {}
        undir_lookup: Dict[Tuple[int, int], float] = {}
        out: Dict[Tuple[int, int], float] = {}
        for (u, v), q_val in raw_preds.items():
            ui, vi = int(u), int(v)
            q_clamped = float(np.clip(float(q_val), 0.0, 1.0))
            ckey = (ui, vi) if ui <= vi else (vi, ui)
            undir_lookup[ckey] = q_clamped
            if nx_graph.has_edge(ui, vi):
                out[(ui, vi)] = q_clamped
            if nx_graph.has_edge(vi, ui):
                out[(vi, ui)] = q_clamped

        # Ensure any directed orientation matching the queried undirected pairs is included
        for (ui, vi), q_clamped in list(undir_lookup.items()):
            if nx_graph.has_edge(ui, vi):
                out[(ui, vi)] = q_clamped
            if nx_graph.has_edge(vi, ui):
                out[(vi, ui)] = q_clamped
        return out

    @torch.no_grad()
    def predict_edges(
        self,
        nx_graph: Union[nx.Graph, nx.DiGraph],
        edge_status_dict: Optional[Dict[Tuple[Any, Any], Any]],
        target_edges: Optional[Sequence[Tuple[Any, Any]]] = None,
        k_hop: Optional[int] = None,
        disaster_type: Optional[str] = None,
    ) -> Dict[Tuple[int, int], float]:
        """
        Unified edge prediction API across `none`, `tnpd`, `seal`, `gatv2`, and `gp_oracle`.
        """
        if self.name == "none":
            return {}

        eff_k = self.k_hop if k_hop is None else max(1, int(k_hop))
        G_sp = self._get_prepared_spatial_graph(nx_graph)

        if target_edges is not None:
            dedup_targets: List[Tuple[int, int]] = []
            seen_undir = set()
            for u, v in target_edges:
                ui, vi = int(u), int(v)
                ckey = _canonical_undir_pair(ui, vi)
                if ckey not in seen_undir:
                    seen_undir.add(ckey)
                    if G_sp.has_edge(ui, vi):
                        dedup_targets.append((ui, vi))
            if not dedup_targets:
                return {}
        else:
            dedup_targets = None

        self.num_queries += 1

        if self.name == "gp_oracle":
            self.num_forward_passes += 1
            query_list = (
                dedup_targets
                if dedup_targets is not None
                else [
                    (int(u), int(v))
                    for u, v in G_sp.edges()
                    if parse_edge_status(
                        (edge_status_dict or {}).get(
                            (u, v), (edge_status_dict or {}).get((v, u), STATUS_UNKNOWN)
                        )
                    )
                    == STATUS_UNKNOWN
                ]
            )
            raw = {}
            for u, v in query_list:
                q_true = self._oracle_gp_probs.get(
                    (u, v), self._oracle_gp_probs.get((v, u), 0.15)
                )
                raw[(u, v)] = float(q_true)
            return self._expand_to_graph_edges(nx_graph, raw)

        if self.name == "tnpd":
            self.num_forward_passes += 1
            raw = self.backend.predict_edges(
                nx_graph=G_sp,
                edge_status_dict=edge_status_dict,
                target_edges=dedup_targets,
                k_hop=eff_k,
                disaster_type=disaster_type,
            )
            return self._expand_to_graph_edges(nx_graph, raw)

        if self.name in ("seal", "gatv2"):
            self.num_forward_passes += 1
            raw = self.backend.predict_edges(
                nx_graph=G_sp,
                edge_status_dict=edge_status_dict,
                target_edges=dedup_targets,
                k_hop=eff_k,
            )
            return self._expand_to_graph_edges(nx_graph, raw)

        return {}

    @torch.no_grad()
    def predict_local_subgraph(
        self,
        nx_graph: Union[nx.Graph, nx.DiGraph],
        edge_status_dict: Optional[Dict[Tuple[Any, Any], Any]],
        anchor_nodes: Union[Any, Iterable[Any]],
        k_hop: Optional[int] = None,
        disaster_type: Optional[str] = None,
    ) -> Dict[Tuple[int, int], float]:
        """
        Conditions globally on ALL observed roads in `edge_status_dict` (clear trail +
        discovered blockages) and predicts blockage probabilities `q_hat_e` strictly
        for unobserved roads within `k_hop` hops of `anchor_nodes`.

        Caching guardrail:
          - If `(observed_signature, anchor_signature)` has not changed since the last
            query in the episode, returns the cached local prediction dict in O(1) without
            running a neural forward pass.
          - Across episodes/rollouts on the same frozen graph, memoizes results in a
            bounded LRU cache keyed by `(graph_key, obs_sig, anchor_sig, k_hop, disaster_type, oracle_id)`.
        """
        if self.name == "none":
            return {}

        eff_k = self.k_hop if k_hop is None else max(1, int(k_hop))
        if isinstance(anchor_nodes, (str, bytes)) or not isinstance(anchor_nodes, Iterable):
            anchors_tuple = (int(anchor_nodes),)
        else:
            anchors_tuple = tuple(sorted({int(n) for n in anchor_nodes}))

        if not anchors_tuple:
            return {}

        self.num_queries += 1
        obs_sig = self._build_observed_signature(edge_status_dict)
        g_name = str(nx_graph.graph.get("name", id(nx_graph)))
        dis_key = str(disaster_type or "").strip().lower()
        oracle_key = self._oracle_realization_id if self.name == "gp_oracle" else None
        anchor_sig = (g_name, anchors_tuple, eff_k, dis_key, oracle_key)

        # Fast O(1) step-unchanged check
        if obs_sig == self._last_obs_signature and anchor_sig == self._last_anchor_signature:
            self.num_cache_hits += 1
            return dict(self._last_local_result)

        full_cache_key = (g_name, obs_sig, anchors_tuple, eff_k, dis_key, oracle_key)
        if full_cache_key in self._prediction_cache:
            self.num_cache_hits += 1
            self._prediction_cache.move_to_end(full_cache_key)
            cached_res = self._prediction_cache[full_cache_key]
            self._last_obs_signature = obs_sig
            self._last_anchor_signature = anchor_sig
            self._last_local_result = cached_res
            return dict(cached_res)

        G_sp = self._get_prepared_spatial_graph(nx_graph)
        local_targets = get_k_hop_unobserved_edges(
            nx_graph=G_sp,
            edge_status_dict=edge_status_dict,
            anchor_nodes=anchors_tuple,
            k_hop=eff_k,
        )
        if not local_targets:
            result: Dict[Tuple[int, int], float] = {}
        elif self.name == "tnpd":
            self.num_forward_passes += 1
            raw = self.backend.predict_edges(
                nx_graph=G_sp,
                edge_status_dict=edge_status_dict,
                target_edges=local_targets,
                k_hop=eff_k,
                disaster_type=disaster_type,
            )
            result = self._expand_to_graph_edges(nx_graph, raw)
        elif self.name in ("seal", "gatv2"):
            self.num_forward_passes += 1
            raw = self.backend.predict_edges(
                nx_graph=G_sp,
                edge_status_dict=edge_status_dict,
                target_edges=local_targets,
                k_hop=eff_k,
            )
            result = self._expand_to_graph_edges(nx_graph, raw)
        elif self.name == "gp_oracle":
            self.num_forward_passes += 1
            raw = {
                (int(u), int(v)): float(
                    self._oracle_gp_probs.get(
                        (int(u), int(v)),
                        self._oracle_gp_probs.get((int(v), int(u)), 0.15),
                    )
                )
                for u, v in local_targets
            }
            result = self._expand_to_graph_edges(nx_graph, raw)
        else:
            result = {}

        # Store in bounded LRU cache
        self._prediction_cache[full_cache_key] = result
        if len(self._prediction_cache) > self._max_cache_entries:
            self._prediction_cache.popitem(last=False)

        self._last_obs_signature = obs_sig
        self._last_anchor_signature = anchor_sig
        self._last_local_result = result
        return dict(result)


def build_predictor_adapter(
    predictor_name: Optional[str] = None,
    k_hop: int = 2,
    device: Optional[Union[str, torch.device]] = None,
    tnpd_ckpt: Optional[str] = None,
    seal_ckpt: Optional[str] = None,
    gatv2_ckpt: Optional[str] = None,
) -> Optional[UnifiedPredictorAdapter]:
    """
    Factory returning `None` when `predictor_name` is `None` or `'none'` so all
    `if predictor is not None:` guards in SEVAC and MARVEL execute exact baseline
    code paths with zero overhead.
    """
    if predictor_name is None or str(predictor_name).strip().lower() == "none":
        return None
    return UnifiedPredictorAdapter(
        predictor_name=predictor_name,
        k_hop=k_hop,
        device=device,
        tnpd_ckpt=tnpd_ckpt,
        seal_ckpt=seal_ckpt,
        gatv2_ckpt=gatv2_ckpt,
    )
