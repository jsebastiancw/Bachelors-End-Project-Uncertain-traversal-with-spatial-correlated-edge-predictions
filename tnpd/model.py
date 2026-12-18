"""
tnpd/model.py
Purely Inductive Diagonal Transformer Neural Process (TNP-D) for 2D Spatial
Road-Network Edge Blockage Prediction.

Reference:
- Nguyen, T., & Grover, A. (2022). Transformer Neural Processes: Uncertainty-Aware
  Meta Learning Via Sequence Modeling. Proceedings of the 39th International
  Conference on Machine Learning (ICML 2022), PMLR 162:16569-16594.

Key Architectural Properties:
1. Purely Inductive Order-Invariant Edge Tokenization (Zero Node2Vec / Skip-Gram / Node IDs):
   - Every undirected road segment e = (u, v) is tokenized via 2D spatial & road features:
     [m_x, m_y, dx, dy, length_norm, speed_norm, travel_time_norm, is_highway, same_cluster]
     plus optional one-hot hazard vector [Earthquake, Tsunami, Flood].
   - Context tokens C: [x_i, B_i in {0, 1}, 1.0] (strictly binary realized observations).
   - Target tokens  T: [x_j, 0.0, 0.0] (masked dummy status & unobserved flag).
2. Zero Sequence Positional Encodings:
   - Strictly preserves Context Permutation Invariance and Target Equivariance.
   - Uses point-wise multi-scale 2D spatial Fourier lifting inside the shared token encoder
     to capture multi-scale GP hazard fields (e.g. narrow river floods l=0.05, radial
     earthquakes l=0.10, anisotropic coastal tsunamis) without breaking set symmetries.
3. Exact TNP-D Block Attention Mask:
   - Context <-> Context : Allowed (0.0)
   - Target  -> Context  : Allowed (0.0)
   - Context -> Target   : Masked (-inf)
   - Target  <-> Target  : Masked (-inf)
   - Guarantees conditional independence p(y_T | x_T, C) = prod_j p(y_j | x_j, C),
     so querying a k-hop local subgraph produces bit-identical predictions to full-graph
     inference sliced to those edges.
   - Handles |C| == 0 via a learned prior context token so attention never sees an all-(-inf) row.
4. Drop-In Inference & RL Integration API:
   - predict_edges(nx_graph, edge_status_dict, target_edges=None, k_hop=2, disaster_type=None)
   - predict_local_subgraph(nx_graph, edge_status_dict, anchor_nodes, k_hop=2, disaster_type=None)
   - Seamless MARVEL dynamic adjacency / Shannon entropy H(G) and SEVAC phi(s, a) adapters.
"""

import os
import math
from collections import deque
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import networkx as nx
import torch
import torch.nn as nn
import torch.nn.functional as F

# Edge Observation Status Constants (matching seal/model.py)
STATUS_CLEAR = 0
STATUS_BLOCKED = 1
STATUS_UNKNOWN = 2

DISASTER_TYPES: Tuple[str, str, str] = ("earthquake", "tsunami", "flood")
DISASTER_TO_IDX: Dict[str, int] = {name: idx for idx, name in enumerate(DISASTER_TYPES)}

# 9 base inductive edge features:
#   [m_x, m_y, dx, dy, length_norm, speed_norm, travel_time_norm, is_highway, same_cluster]
BASE_EDGE_FEATURE_DIM = 9
DISASTER_ONEHOT_DIM = 3


def _canonical_node_pair(u: Any, v: Any) -> Tuple[Any, Any]:
    """
    Produces a canonical undirected key for node pair (u, v) supporting arbitrary
    comparable or heterogeneous node IDs without assuming 0..N-1 indexing.
    """
    try:
        return (u, v) if u <= v else (v, u)
    except TypeError:
        return (u, v) if str(u) <= str(v) else (v, u)


def parse_edge_status(val: Any) -> int:
    """
    Normalizes heterogeneous edge status representations into:
      0 -> STATUS_CLEAR   (Observed Open / Traversable)
      1 -> STATUS_BLOCKED (Observed Blocked / Failed)
      2 -> STATUS_UNKNOWN (Unobserved)
    """
    if val is None:
        return STATUS_UNKNOWN
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("clear", "open", "passable", "traversable", "free", "0", "false"):
            return STATUS_CLEAR
        if s in ("blocked", "closed", "failed", "impassable", "1", "true"):
            return STATUS_BLOCKED
        return STATUS_UNKNOWN
    if isinstance(val, (list, tuple, np.ndarray, torch.Tensor)):
        arr = np.asarray(val, dtype=float).ravel()
        if arr.size == 3 and np.sum(arr) > 0:
            return int(np.argmax(arr))
        if arr.size == 1:
            val = float(arr[0])
        else:
            return STATUS_UNKNOWN
    if isinstance(val, bool):
        return STATUS_BLOCKED if val else STATUS_CLEAR
    if isinstance(val, (int, np.integer, float, np.floating)):
        if np.isnan(val):
            return STATUS_UNKNOWN
        ival = int(round(float(val)))
        if ival == 0:
            return STATUS_CLEAR
        if ival == 1:
            return STATUS_BLOCKED
        return STATUS_UNKNOWN
    return STATUS_UNKNOWN


def normalize_edge_status_dict(
    nx_graph: Union[nx.Graph, nx.DiGraph],
    edge_status_dict: Optional[Dict[Tuple[Any, Any], Any]],
) -> Dict[Tuple[Any, Any], int]:
    """
    Builds a symmetric lookup mapping every edge (u, v) and (v, u) in `nx_graph`
    to {STATUS_CLEAR, STATUS_BLOCKED, STATUS_UNKNOWN}.
    """
    normalized: Dict[Tuple[Any, Any], int] = {}
    if edge_status_dict:
        for k, v in edge_status_dict.items():
            if not isinstance(k, tuple) or len(k) != 2:
                continue
            u, w = k
            st = parse_edge_status(v)
            normalized[(u, w)] = st
            if (w, u) not in normalized or normalized[(w, u)] == STATUS_UNKNOWN:
                normalized[(w, u)] = st

    for u, v in nx_graph.edges():
        if (u, v) not in normalized:
            st = normalized.get((v, u), STATUS_UNKNOWN)
            normalized[(u, v)] = st
        if (v, u) not in normalized:
            normalized[(v, u)] = normalized[(u, v)]

    return normalized


def prepare_spatial_graph(
    nx_graph: Union[nx.Graph, nx.DiGraph],
    seed: int = 42,
    copy_graph: bool = False,
) -> nx.Graph:
    """
    Standardizes an arbitrary procedural or canonical NetworkX graph (Graph or DiGraph)
    with 2D spatial node and edge attributes in [0, 1]^2 (matching seal/model.py for
    exact zero-shot benchmark parity):
      - Node attributes: 'pos', 'cluster_id', 'is_origin', 'is_destination'
      - Edge attributes: 'length', 'travel_time', 'speed', 'is_highway', 'midpoint'
    """
    if isinstance(nx_graph, nx.DiGraph):
        G = nx.Graph()
        for n, d in nx_graph.nodes(data=True):
            G.add_node(n, **dict(d))
        for u, v, d in nx_graph.edges(data=True):
            if G.has_edge(u, v):
                existing = G.edges[u, v]
                for k, val in d.items():
                    if k not in existing:
                        existing[k] = val
            else:
                G.add_edge(u, v, **dict(d))
        G.graph.update(nx_graph.graph)
    else:
        G = nx_graph.copy() if copy_graph else nx_graph

    nodes = list(G.nodes())
    n_nodes = len(nodes)
    if n_nodes == 0:
        return G

    # 1. Ensure 2D coordinates 'pos' normalized within [0, 1]^2
    pos = nx.get_node_attributes(G, "pos")
    if len(pos) < n_nodes:
        try:
            if n_nodes <= 600:
                raw_pos = nx.spectral_layout(G, weight=None)
                raw_pos = nx.spring_layout(
                    G,
                    pos=raw_pos,
                    seed=seed,
                    iterations=60,
                    k=1.2 / math.sqrt(max(1, n_nodes)),
                )
            else:
                raw_pos = nx.spring_layout(
                    G,
                    seed=seed,
                    iterations=40,
                    k=1.2 / math.sqrt(max(1, n_nodes)),
                )
        except Exception:
            rng = np.random.default_rng(seed)
            raw_pos = {n: rng.uniform(0.05, 0.95, size=2) for n in nodes}

        coords = np.vstack([np.asarray(raw_pos[n], dtype=float) for n in nodes])
        c_min = coords.min(axis=0)
        c_max = coords.max(axis=0)
        span = np.where((c_max - c_min) > 1e-8, c_max - c_min, 1.0)
        norm_coords = 0.06 + 0.88 * (coords - c_min) / span
        for idx, n in enumerate(nodes):
            G.nodes[n]["pos"] = (float(norm_coords[idx, 0]), float(norm_coords[idx, 1]))
        pos = nx.get_node_attributes(G, "pos")
    else:
        coords = np.vstack([np.asarray(pos[n], dtype=float) for n in nodes])
        if np.min(coords) < -1e-3 or np.max(coords) > 1.0 + 1e-3:
            c_min = coords.min(axis=0)
            c_max = coords.max(axis=0)
            span = np.where((c_max - c_min) > 1e-8, c_max - c_min, 1.0)
            norm_coords = 0.05 + 0.90 * (coords - c_min) / span
            for idx, n in enumerate(nodes):
                G.nodes[n]["pos"] = (float(norm_coords[idx, 0]), float(norm_coords[idx, 1]))
            pos = nx.get_node_attributes(G, "pos")

    # 2. Ensure Origin / Destination flags
    has_origin = any(G.nodes[n].get("is_origin", False) for n in nodes)
    has_dest = any(G.nodes[n].get("is_destination", False) for n in nodes)
    if not has_origin or not has_dest:
        coords = np.vstack([np.asarray(pos[n], dtype=float) for n in nodes])
        dists_bl = np.linalg.norm(coords - np.array([0.0, 0.0]), axis=1)
        dists_tr = np.linalg.norm(coords - np.array([1.0, 1.0]), axis=1)
        o_idx = int(np.argmin(dists_bl))
        d_idx = int(np.argmin(dists_tr))
        if d_idx == o_idx and n_nodes > 1:
            d_idx = (o_idx + 1) % n_nodes
        for idx, n in enumerate(nodes):
            if not has_origin:
                G.nodes[n]["is_origin"] = (idx == o_idx)
            if not has_dest:
                G.nodes[n]["is_destination"] = (idx == d_idx)

    # 3. Ensure 'cluster_id'
    cluster_ids = [G.nodes[n].get("cluster_id", None) for n in nodes]
    if any(c is None for c in cluster_ids):
        for n in nodes:
            if "cluster_id" not in G.nodes[n]:
                x_n, y_n = pos[n]
                qx = 0 if x_n < 0.5 else 1
                qy = 0 if y_n < 0.5 else 1
                G.nodes[n]["cluster_id"] = int(1 + qx + 2 * qy)

    # 4. Ensure edge attributes: length, travel_time, speed, is_highway, midpoint
    raw_costs = []
    for _, _, d in G.edges(data=True):
        c = d.get("travel_time", d.get("weight", d.get("Cost", None)))
        if c is not None:
            raw_costs.append(float(c))
    median_cost = float(np.median(raw_costs)) if raw_costs else 1.0
    cost_scale = median_cost if median_cost > 1e-6 else 1.0

    for u, v, d in G.edges(data=True):
        xu, yu = pos[u]
        xv, yv = pos[v]
        euclid_len = float(math.hypot(xu - xv, yu - yv))
        w_e = float(d.get("length", max(1e-4, euclid_len)))
        d["length"] = max(1e-4, w_e)
        d["midpoint"] = (0.5 * (xu + xv), 0.5 * (yu + yv))

        if "travel_time" in d and d["travel_time"] is not None:
            c_e = float(d["travel_time"])
        elif "weight" in d and d["weight"] is not None:
            c_e = float(d["weight"]) / cost_scale * d["length"]
            d["travel_time"] = max(1e-4, c_e)
        elif "Cost" in d and d["Cost"] is not None:
            c_e = float(d["Cost"]) / cost_scale * d["length"]
            d["travel_time"] = max(1e-4, c_e)
        else:
            c_e = d["length"]
            d["travel_time"] = max(1e-4, c_e)

        c_e = max(1e-5, float(d["travel_time"]))
        v_e = float(d.get("speed", d["length"] / c_e))
        d["speed"] = float(np.clip(v_e, 0.05, 20.0))

        if "is_highway" not in d:
            cu = G.nodes[u].get("cluster_id", 0)
            cv = G.nodes[v].get("cluster_id", 0)
            d["is_highway"] = 1 if (cu != cv or v_e > 1.5) else 0

    return G


def load_canonical_network(
    network_name: str,
    workspace_root: Optional[str] = None,
    seed: int = 42,
) -> nx.Graph:
    """
    Loads a canonical transportation network ('SiouxFalls', 'Anaheim',
    'Friedrichshain', 'Winnipeg', etc.) read-only from the repository's
    network CSV directories and prepares standardized 2D spatial attributes.
    """
    if workspace_root is None:
        workspace_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

    clean_name = network_name.replace(" ", "").strip()
    name_variants = [clean_name, network_name.strip()]
    if clean_name.lower() == "siouxfalls":
        name_variants = ["SiouxFalls", "sioux"]

    search_paths = []
    for nv in name_variants:
        search_paths.extend([
            os.path.join(workspace_root, "marvel_modernized", "Networks", nv, f"{nv}_network.csv"),
            os.path.join(workspace_root, "sevac", "data", nv, f"{nv}_network.csv"),
            os.path.join(workspace_root, "Networks", nv, f"{nv}_network.csv"),
            os.path.join(workspace_root, "networks", nv, f"{nv}_network.csv"),
        ])

    csv_path = None
    for p in search_paths:
        if os.path.exists(p):
            csv_path = p
            break

    if csv_path is None:
        raise FileNotFoundError(
            f"Could not find canonical network '{network_name}'. Checked: {search_paths[:4]}"
        )

    df = pd.read_csv(csv_path)
    G = nx.Graph()
    for _, row in df.iterrows():
        u = int(row["From"])
        v = int(row["To"])
        if u == v:
            continue
        cost = float(row["Cost"]) if "Cost" in row and pd.notna(row["Cost"]) else 1.0
        vol = float(row["Volume"]) if "Volume" in row and pd.notna(row["Volume"]) else 0.0
        if G.has_edge(u, v):
            G.edges[u, v]["weight"] = 0.5 * (G.edges[u, v]["weight"] + cost)
        else:
            G.add_edge(u, v, weight=cost, volume=vol)

    if not nx.is_connected(G):
        largest_cc = max(nx.connected_components(G), key=len)
        G = G.subgraph(largest_cc).copy()

    G = prepare_spatial_graph(G, seed=seed, copy_graph=False)
    G.graph["name"] = clean_name
    G.graph["source_csv"] = csv_path
    return G


def encode_disaster_onehot(disaster_type: Optional[str]) -> np.ndarray:
    """
    Returns a 3-dim one-hot vector [Earthquake, Tsunami, Flood] for `disaster_type`,
    or [0.0, 0.0, 0.0] when `disaster_type` is None / unspecified (blind query).
    """
    vec = np.zeros(DISASTER_ONEHOT_DIM, dtype=np.float32)
    if disaster_type is not None:
        key = str(disaster_type).strip().lower()
        if key in DISASTER_TO_IDX:
            vec[DISASTER_TO_IDX[key]] = 1.0
    return vec


def extract_inductive_edge_features(
    G: nx.Graph,
    use_disaster_type: bool = True,
    disaster_type: Optional[str] = None,
) -> Tuple[List[Tuple[Any, Any]], np.ndarray, Dict[Tuple[Any, Any], int]]:
    """
    Tokenizes every undirected road segment e = (u, v) in `G` into a strictly
    inductive, node-ID-free, orientation-invariant feature vector:
      [m_x, m_y, dx, dy, length_norm, speed_norm, travel_time_norm, is_highway, same_cluster]
      (+ optional 3-dim one-hot [Earthquake, Tsunami, Flood] if `use_disaster_type=True`).

    Orientation invariance:
      Endpoints are ordered canonically by 2D coordinates p1 <= p2 before computing
      (dx, dy), guaranteeing bit-identical tokens for (u, v) and (v, u) and under
      arbitrary node-ID relabelings.

    Returns:
      canon_edges : List of canonical undirected edge tuples (u, v) of length |E|.
      edge_feats  : Float32 array of shape (|E|, D_x) where D_x = 12 or 9.
      edge_to_idx : Dict mapping both (u, v) and (v, u) -> row index in `edge_feats`.
    """
    edge_records = list(G.edges(data=True))
    n_edges = len(edge_records)
    feat_dim = BASE_EDGE_FEATURE_DIM + (DISASTER_ONEHOT_DIM if use_disaster_type else 0)

    if n_edges == 0:
        return [], np.zeros((0, feat_dim), dtype=np.float32), {}

    pos_arr = np.zeros((G.number_of_nodes(), 2), dtype=np.float64)
    node_to_row: Dict[Any, int] = {}
    cluster_arr = np.zeros(G.number_of_nodes(), dtype=np.int64)
    for r_idx, (n, nd) in enumerate(G.nodes(data=True)):
        node_to_row[n] = r_idx
        p = nd.get("pos", (0.5, 0.5))
        pos_arr[r_idx, 0] = float(p[0])
        pos_arr[r_idx, 1] = float(p[1])
        cluster_arr[r_idx] = int(nd.get("cluster_id", 0))

    u_rows = np.empty(n_edges, dtype=np.int64)
    v_rows = np.empty(n_edges, dtype=np.int64)
    lengths = np.empty(n_edges, dtype=np.float64)
    times = np.empty(n_edges, dtype=np.float64)
    speeds = np.empty(n_edges, dtype=np.float64)
    highways = np.empty(n_edges, dtype=np.float32)

    canon_edges: List[Tuple[Any, Any]] = []
    edge_to_idx: Dict[Tuple[Any, Any], int] = {}

    for idx, (u, v, d) in enumerate(edge_records):
        ckey = _canonical_node_pair(u, v)
        canon_edges.append(ckey)
        edge_to_idx[(u, v)] = idx
        edge_to_idx[(v, u)] = idx
        edge_to_idx[ckey] = idx

        ru = node_to_row[u]
        rv = node_to_row[v]
        u_rows[idx] = ru
        v_rows[idx] = rv

        pu = pos_arr[ru]
        pv = pos_arr[rv]
        elen_uv = float(math.hypot(pv[0] - pu[0], pv[1] - pu[1]))
        w_e = float(d.get("length", max(1e-4, elen_uv)))
        c_e = float(d.get("travel_time", w_e))
        v_e = float(d.get("speed", w_e / max(1e-5, c_e)))

        lengths[idx] = w_e
        times[idx] = c_e
        speeds[idx] = v_e
        highways[idx] = float(d.get("is_highway", 0))

    max_len = max(1e-4, float(np.percentile(lengths, 95)))
    max_time = max(1e-4, float(np.percentile(times, 95)))
    max_speed = max(1e-4, float(np.max(speeds)))

    pu_all = pos_arr[u_rows]  # (E, 2)
    pv_all = pos_arr[v_rows]  # (E, 2)
    # Coordinate-lexicographic swap so p1 <= p2 is strictly sign- & node-ID-invariant
    swap_mask = (pu_all[:, 0] > pv_all[:, 0]) | (
        (pu_all[:, 0] == pv_all[:, 0]) & (pu_all[:, 1] > pv_all[:, 1])
    )
    p1_all = np.where(swap_mask[:, None], pv_all, pu_all)
    p2_all = np.where(swap_mask[:, None], pu_all, pv_all)

    mid_all = 0.5 * (p1_all + p2_all)
    diff_all = p2_all - p1_all
    elen_all = np.hypot(diff_all[:, 0], diff_all[:, 1])
    valid_len = elen_all > 1e-8
    safe_elen = np.where(valid_len, elen_all, 1.0)
    ux_all = np.where(valid_len, diff_all[:, 0] / safe_elen, 1.0)
    uy_all = np.where(valid_len, diff_all[:, 1] / safe_elen, 0.0)

    same_clust_all = (cluster_arr[u_rows] == cluster_arr[v_rows]).astype(np.float32)

    edge_feats = np.zeros((n_edges, feat_dim), dtype=np.float32)
    edge_feats[:, 0] = mid_all[:, 0].astype(np.float32)
    edge_feats[:, 1] = mid_all[:, 1].astype(np.float32)
    edge_feats[:, 2] = ux_all.astype(np.float32)
    edge_feats[:, 3] = uy_all.astype(np.float32)
    edge_feats[:, 4] = np.minimum(2.0, lengths / max_len).astype(np.float32)
    edge_feats[:, 5] = np.minimum(2.0, speeds / max_speed).astype(np.float32)
    edge_feats[:, 6] = np.minimum(2.0, times / max_time).astype(np.float32)
    edge_feats[:, 7] = highways
    edge_feats[:, 8] = same_clust_all

    if use_disaster_type:
        edge_feats[:, 9:12] = encode_disaster_onehot(disaster_type)[None, :]

    return canon_edges, edge_feats, edge_to_idx


def get_k_hop_unobserved_edges(
    nx_graph: Union[nx.Graph, nx.DiGraph],
    edge_status_dict: Optional[Dict[Tuple[Any, Any], Any]],
    anchor_nodes: Union[Any, Iterable[Any]],
    k_hop: int = 2,
) -> List[Tuple[Any, Any]]:
    """
    Finds all unobserved (`STATUS_UNKNOWN`) edges in `nx_graph` lying within `k_hop`
    topological hops of `anchor_nodes` (multi-source BFS on the undirected graph).
    An edge (u, v) is included if both endpoints lie within `<= k_hop` hops of
    `anchor_nodes` (or incident when k_hop >= 1).
    """
    if isinstance(anchor_nodes, (str, bytes)) or not isinstance(anchor_nodes, Iterable):
        seeds = [anchor_nodes]
    else:
        seeds = list(anchor_nodes)

    if not seeds:
        return []

    norm_status = normalize_edge_status_dict(nx_graph, edge_status_dict)

    # Build undirected adjacency view without copying edge dicts
    adj: Dict[Any, List[Any]] = {n: [] for n in nx_graph.nodes()}
    for u, v in nx_graph.edges():
        adj[u].append(v)
        adj[v].append(u)

    eff_k = max(1, int(k_hop))
    visited: Dict[Any, int] = {}
    queue: deque = deque()
    for s in seeds:
        if s in adj and s not in visited:
            visited[s] = 0
            queue.append((s, 0))

    while queue:
        curr, depth = queue.popleft()
        if depth >= eff_k:
            continue
        for nbr in adj.get(curr, ()):
            if nbr not in visited:
                visited[nbr] = depth + 1
                queue.append((nbr, depth + 1))

    local_unknown: List[Tuple[Any, Any]] = []
    for u, v in nx_graph.edges():
        if u in visited and v in visited:
            if norm_status.get((u, v), STATUS_UNKNOWN) == STATUS_UNKNOWN:
                local_unknown.append((u, v))

    return local_unknown


def build_tnpd_block_mask(
    num_context: int,
    num_target: int,
    context_valid_mask: Optional[torch.Tensor] = None,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Constructs the exact TNP-D additive block attention mask (Nguyen & Grover, ICML 2022)
    of shape `(B, 1, N + M, N + M)` (or `(1, 1, N + M, N + M)` if unbatched) for
    sequence `[C_1..C_N, T_1..T_M]`:
      - Context <-> Context : 0.0 (Allowed, masked to -inf on padded context keys)
      - Target  -> Context  : 0.0 (Allowed, masked to -inf on padded context keys)
      - Context -> Target   : -inf (Masked)
      - Target  <-> Target  : -inf (Masked)

    Every batch row must have at least one valid context key (guaranteed via the
    learned prior context token when |C| == 0), ensuring softmax never sees an all-(-inf) row.
    """
    total_len = num_context + num_target
    if context_valid_mask is None:
        bsz = 1
        ctx_valid = torch.ones((1, num_context), dtype=torch.bool, device=device)
    else:
        ctx_valid = context_valid_mask.to(dtype=torch.bool, device=device)
        if ctx_valid.dim() == 1:
            ctx_valid = ctx_valid.unsqueeze(0)
        bsz = ctx_valid.size(0)

    # Allowed keys: ONLY valid context positions j < num_context; all target keys j >= num_context are False
    key_allowed = torch.zeros((bsz, total_len), dtype=torch.bool, device=device)
    key_allowed[:, :num_context] = ctx_valid

    # Broadcast across all queries i in [0, N + M) and head dimension -> (B, 1, N+M, N+M)
    allowed_2d = key_allowed.unsqueeze(1).unsqueeze(2).expand(bsz, 1, total_len, total_len)

    additive_mask = torch.zeros((bsz, 1, total_len, total_len), dtype=dtype, device=device)
    additive_mask = additive_mask.masked_fill(~allowed_2d, float("-inf"))
    return additive_mask


class SharedEdgeTokenEncoder(nn.Module):
    """
    Point-wise shared encoder mapping Context tokens `[x_i, B_i, 1.0]` and Target
    tokens `[x_j, 0.0, 0.0]` into `d_model`.

    Strictly omits sequence positional encodings to guarantee Context Permutation
    Invariance and Target Equivariance, while lifting each token's own 2D midpoint
    `(m_x, m_y)` via deterministic multi-scale 2D spatial Fourier bands and smooth
    double-angle direction `(dx^2 - dy^2, 2*dx*dy)` so dot-product attention can
    resolve isotropic and anisotropic GP kernels across all length scales.
    """

    def __init__(
        self,
        token_in_dim: int,
        d_model: int = 128,
        num_fourier_freqs: int = 4,
    ):
        super().__init__()
        self.token_in_dim = token_in_dim
        self.d_model = d_model
        self.num_fourier_freqs = num_fourier_freqs

        if num_fourier_freqs > 0:
            # Non-aliasing spatial frequencies matching GP length scales in [0.05, 0.50]
            freqs = torch.linspace(1.0, 5.0, steps=num_fourier_freqs, dtype=torch.float32) * math.pi
            self.register_buffer("fourier_freqs", freqs, persistent=False)
            fourier_dim = 4 * num_fourier_freqs * 2
        else:
            self.register_buffer("fourier_freqs", torch.empty(0), persistent=False)
            fourier_dim = 0

        # +2 for projective orientation (dx^2 - dy^2, 2*dx*dy)
        # +3 for orthogonal status expansion [is_obs_clear, is_obs_blocked, is_unobs_target]
        lifted_dim = token_in_dim + fourier_dim + 5

        self.mlp = nn.Sequential(
            nn.Linear(lifted_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        mx = tokens[..., 0:1]
        my = tokens[..., 1:2]
        dx = tokens[..., 2:3]
        dy = tokens[..., 3:4]
        status_val = tokens[..., -2:-1]
        obs_flag = tokens[..., -1:]

        # Smooth sign-invariant projective double-angle features
        proj_dir = torch.cat([dx * dx - dy * dy, 2.0 * dx * dy], dim=-1)

        # Orthogonalize Context-Clear, Context-Blocked, and Target-Unobserved states point-wise
        status_3way = torch.cat(
            [obs_flag * (1.0 - status_val), obs_flag * status_val, 1.0 - obs_flag],
            dim=-1,
        )

        if self.num_fourier_freqs > 0:
            inv_sqrt2 = 0.7071067811865475
            d1 = (mx + my) * inv_sqrt2
            d2 = (mx - my) * inv_sqrt2
            axes = torch.cat([mx, my, d1, d2], dim=-1)  # (..., 4)
            angles = axes.unsqueeze(-1) * self.fourier_freqs  # (..., 4, F)
            flat_angles = angles.reshape(*tokens.shape[:-1], -1)
            scale = 1.0 / math.sqrt(float(4 * self.num_fourier_freqs))
            fourier_feats = torch.cat(
                [torch.sin(flat_angles) * scale, torch.cos(flat_angles) * scale],
                dim=-1,
            )
            lifted = torch.cat([tokens, proj_dir, status_3way, fourier_feats], dim=-1)
        else:
            lifted = torch.cat([tokens, proj_dir, status_3way], dim=-1)

        return self.mlp(lifted)


class TNPDTransformerLayer(nn.Module):
    """
    Pre-LN Transformer Encoder Layer enforcing the TNP-D block attention mask via
    PyTorch's fused `F.scaled_dot_product_attention` (FlashAttention / Memory-Efficient
    SDPA kernel where supported).
    """

    def __init__(
        self,
        d_model: int = 128,
        nhead: int = 4,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead}).")
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.dropout_p = float(dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_resid_drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

        # Learnable per-head 2D spatial RBF kernel precision 1 / (2 * ell_h^2)
        # spanning Flood (0.05), Earthquake (0.10), Tsunami (0.20), and Global (0.50) scales
        init_scales = torch.exp(
            torch.linspace(math.log(0.05), math.log(0.50), steps=nhead, dtype=torch.float32)
        )
        init_prec = 0.5 / (init_scales * init_scales)
        # Inverse softplus initialization so F.softplus(raw_spatial_prec) == init_prec
        raw_init = torch.where(
            init_prec > 20.0,
            init_prec,
            torch.log(torch.expm1(init_prec)),
        )
        self.raw_spatial_prec = nn.Parameter(raw_init)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor,
        spatial_sq_dist: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape `(B, N + M, d_model)` representing `[C, T]`.
            attn_mask: TNP-D additive block mask of shape `(B, 1, N + M, N + M)`
                with `0.0` on allowed `[C, T] -> C` blocks and `-inf` on `[C, T] -> T`.
            spatial_sq_dist: Optional squared 2D midpoint distances `(B, N + M, N)`
                between all tokens `[C, T]` and context tokens `C`.
        """
        bsz, seq_len, _ = x.shape
        h = self.norm1(x)
        qkv = self.qkv_proj(h).reshape(bsz, seq_len, 3, self.nhead, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, S, D_h)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if spatial_sq_dist is not None:
            num_ctx = spatial_sq_dist.size(-1)
            prec = F.softplus(self.raw_spatial_prec).view(1, self.nhead, 1, 1)
            # Expand block mask to (B, H, S, S) in float32, add -prec_h * ||m_i - m_j||^2 on Context columns
            full_mask = attn_mask.float().expand(bsz, self.nhead, seq_len, seq_len).clone()
            full_mask[:, :, :, :num_ctx] = (
                full_mask[:, :, :, :num_ctx] - prec * spatial_sq_dist.unsqueeze(1)
            )
            mask = full_mask if full_mask.dtype == q.dtype else full_mask.to(dtype=q.dtype)
        else:
            mask = attn_mask if attn_mask.dtype == q.dtype else attn_mask.to(dtype=q.dtype)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            dropout_p=self.dropout_p if self.training else 0.0,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().reshape(bsz, seq_len, self.d_model)
        x = x + self.attn_resid_drop(self.out_proj(attn_out))
        x = x + self.ffn(self.norm2(x))
        return x


class TNPDModel(nn.Module):
    """
    Purely Inductive Diagonal Transformer Neural Process (TNP-D) for 2D Road-Network
    Edge Blockage Probability Prediction.
    """

    def __init__(
        self,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 4,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        use_disaster_type: bool = True,
        num_fourier_freqs: int = 4,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.nhead = int(nhead)
        self.num_layers = int(num_layers)
        self.dim_feedforward = int(dim_feedforward)
        self.dropout = float(dropout)
        self.use_disaster_type = bool(use_disaster_type)
        self.num_fourier_freqs = int(num_fourier_freqs)

        self.edge_feat_dim = BASE_EDGE_FEATURE_DIM + (
            DISASTER_ONEHOT_DIM if self.use_disaster_type else 0
        )
        # Concatenate [x_e, status_val, observed_indicator]
        self.token_in_dim = self.edge_feat_dim + 2

        # Shared token encoder + LayerNorm into d_model (no sequence positional encodings)
        self.token_encoder = SharedEdgeTokenEncoder(
            token_in_dim=self.token_in_dim,
            d_model=self.d_model,
            num_fourier_freqs=self.num_fourier_freqs,
        )

        # Learned prior context token for |C| == 0 (zero roads observed yet)
        self.prior_context_token = nn.Parameter(torch.randn(1, 1, self.d_model) * 0.02)

        # L Pre-LN TNP-D Transformer layers
        self.layers = nn.ModuleList([
            TNPDTransformerLayer(
                d_model=self.d_model,
                nhead=self.nhead,
                dim_feedforward=self.dim_feedforward,
                dropout=self.dropout,
            )
            for _ in range(self.num_layers)
        ])
        self.final_norm = nn.LayerNorm(self.d_model)

        # Target-wise conditional prediction head -> blockage logit (Sigmoid -> q_hat_e in [0, 1])
        self.head = nn.Sequential(
            nn.Linear(self.d_model * 2, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.SiLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.d_model, self.d_model // 2),
            nn.SiLU(),
            nn.Linear(self.d_model // 2, 1),
        )

    def get_config(self) -> Dict[str, Any]:
        return {
            "model_type": "tnpd",
            "d_model": self.d_model,
            "nhead": self.nhead,
            "num_layers": self.num_layers,
            "dim_feedforward": self.dim_feedforward,
            "dropout": self.dropout,
            "use_disaster_type": self.use_disaster_type,
            "num_fourier_freqs": self.num_fourier_freqs,
            "edge_feat_dim": self.edge_feat_dim,
            "token_in_dim": self.token_in_dim,
        }

    def forward_logits(
        self,
        context_tokens: torch.Tensor,
        target_tokens: torch.Tensor,
        context_valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Computes target blockage logits for batched Context `C` and Target `T`.

        Args:
            context_tokens: Tensor of shape `(B, N, token_in_dim)` where `N >= 0`.
            target_tokens: Tensor of shape `(B, M, token_in_dim)` where `M >= 1`.
            context_valid_mask: Optional bool Tensor `(B, N)` marking non-padded
                context tokens. Any batch item with 0 valid context tokens
                automatically falls back to `self.prior_context_token`.

        Returns:
            logits: Tensor of shape `(B, M)` with raw target blockage logits.
        """
        if target_tokens.dim() == 2:
            target_tokens = target_tokens.unsqueeze(0)
        if context_tokens.dim() == 2:
            context_tokens = context_tokens.unsqueeze(0)

        bsz, num_tgt, _ = target_tokens.shape
        if num_tgt == 0:
            return torch.empty((bsz, 0), dtype=target_tokens.dtype, device=target_tokens.device)

        h_tgt_init = self.token_encoder(target_tokens)  # (B, M, d_model)
        num_ctx = context_tokens.size(1)

        tgt_coords = target_tokens[..., 0:2].float()  # (B, M, 2)

        if num_ctx == 0:
            # |C| == 0 across entire batch: condition on learned prior context token
            h_ctx = self.prior_context_token.expand(bsz, 1, self.d_model)
            eff_ctx_valid = torch.ones((bsz, 1), dtype=torch.bool, device=target_tokens.device)
            spatial_sq_dist = torch.zeros((bsz, 1 + num_tgt, 1), dtype=torch.float32, device=target_tokens.device)
        else:
            h_ctx_raw = self.token_encoder(context_tokens)  # (B, N, d_model)
            ctx_coords_raw = context_tokens[..., 0:2].float()  # (B, N, 2)
            has_prior_col = False

            if context_valid_mask is None:
                eff_ctx_valid = torch.ones((bsz, num_ctx), dtype=torch.bool, device=target_tokens.device)
                h_ctx = h_ctx_raw
                eff_ctx_coords = ctx_coords_raw
            else:
                ctx_valid = context_valid_mask.to(dtype=torch.bool, device=target_tokens.device)
                if ctx_valid.dim() == 1:
                    ctx_valid = ctx_valid.unsqueeze(0)
                empty_rows = ~ctx_valid.any(dim=1)  # (B,)
                if empty_rows.any():
                    # Prepend learned prior context slot for rows where |C_b| == 0
                    has_prior_col = True
                    prior_col = self.prior_context_token.expand(bsz, 1, self.d_model)
                    h_ctx = torch.cat([prior_col, h_ctx_raw], dim=1)
                    prior_valid = empty_rows.unsqueeze(1)  # Only active when row has 0 observed edges
                    eff_ctx_valid = torch.cat([prior_valid, ctx_valid], dim=1)
                    zero_coord = torch.zeros((bsz, 1, 2), dtype=torch.float32, device=target_tokens.device)
                    eff_ctx_coords = torch.cat([zero_coord, ctx_coords_raw], dim=1)
                else:
                    h_ctx = h_ctx_raw
                    eff_ctx_valid = ctx_valid
                    eff_ctx_coords = ctx_coords_raw

            all_coords = torch.cat([eff_ctx_coords, tgt_coords], dim=1)  # (B, eff_N + M, 2)
            diff = all_coords.unsqueeze(2) - eff_ctx_coords.unsqueeze(1)  # (B, eff_N + M, eff_N, 2)
            spatial_sq_dist = (diff * diff).sum(dim=-1)
            if has_prior_col:
                spatial_sq_dist[:, :, 0] = 0.0
                spatial_sq_dist[:, 0, :] = 0.0

        eff_num_ctx = h_ctx.size(1)
        seq = torch.cat([h_ctx, h_tgt_init], dim=1)  # (B, eff_N + M, d_model)

        block_mask = build_tnpd_block_mask(
            num_context=eff_num_ctx,
            num_target=num_tgt,
            context_valid_mask=eff_ctx_valid,
            device=seq.device,
            dtype=torch.float32,
        )

        for layer in self.layers:
            seq = layer(seq, block_mask, spatial_sq_dist=spatial_sq_dist)

        seq = self.final_norm(seq)
        h_tgt_final = seq[:, eff_num_ctx:, :]  # (B, M, d_model)

        decoder_in = torch.cat([h_tgt_final, h_tgt_init], dim=-1)
        logits = self.head(decoder_in).squeeze(-1)
        return logits

    def forward(
        self,
        context_tokens: torch.Tensor,
        target_tokens: torch.Tensor,
        context_valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Returns predicted blockage probabilities q_hat_e in [0, 1] of shape `(B, M)`.
        """
        return torch.sigmoid(self.forward_logits(context_tokens, target_tokens, context_valid_mask))

    @torch.no_grad()
    def predict_edges(
        self,
        nx_graph: Union[nx.Graph, nx.DiGraph],
        edge_status_dict: Optional[Dict[Tuple[Any, Any], Any]],
        target_edges: Optional[Sequence[Tuple[Any, Any]]] = None,
        k_hop: int = 2,
        disaster_type: Optional[str] = None,
        target_chunk_size: int = 2048,
        **kwargs: Any,
    ) -> Dict[Tuple[Any, Any], float]:
        """
        Drop-in inference API matching `SEALModel.predict_edges(...)`:
          predict_edges(nx_graph, edge_status_dict, target_edges, k_hop=2, disaster_type=None)
            -> Dict[edge, float]

        ALL observed (`Clear` and `Blocked`) edges in `edge_status_dict` across the
        entire graph form Context `C`, and ONLY `target_edges` form Target `T`.
        """
        _ = (k_hop, kwargs)  # Accepted for strict signature compatibility with SEAL callers
        was_training = self.training
        self.eval()
        device = next(self.parameters()).device

        G = prepare_spatial_graph(nx_graph, copy_graph=False)
        norm_status = normalize_edge_status_dict(G, edge_status_dict)

        if target_edges is None:
            query_edges = [
                (u, v) for u, v in nx_graph.edges()
                if norm_status.get((u, v), STATUS_UNKNOWN) == STATUS_UNKNOWN
            ]
        else:
            query_edges = list(target_edges)

        if len(query_edges) == 0:
            if was_training:
                self.train()
            return {}

        canon_edges, edge_feats, edge_to_idx = extract_inductive_edge_features(
            G,
            use_disaster_type=self.use_disaster_type,
            disaster_type=disaster_type,
        )

        # Build Context Tokens C from ALL observed edges in G (binary B_i in {0, 1} ONLY)
        ctx_indices: List[int] = []
        ctx_status_vals: List[float] = []
        for idx, c_edge in enumerate(canon_edges):
            st = norm_status.get(c_edge, STATUS_UNKNOWN)
            if st == STATUS_CLEAR:
                ctx_indices.append(idx)
                ctx_status_vals.append(0.0)
            elif st == STATUS_BLOCKED:
                ctx_indices.append(idx)
                ctx_status_vals.append(1.0)

        if len(ctx_indices) > 0:
            ctx_x = edge_feats[ctx_indices]  # (N, D_x)
            ctx_b = np.asarray(ctx_status_vals, dtype=np.float32)[:, None]
            ctx_obs = np.ones((len(ctx_indices), 1), dtype=np.float32)
            ctx_np = np.concatenate([ctx_x, ctx_b, ctx_obs], axis=-1)
            context_tensor = torch.from_numpy(ctx_np).unsqueeze(0).to(device)
        else:
            context_tensor = torch.empty((1, 0, self.token_in_dim), dtype=torch.float32, device=device)

        # Deduplicate undirected target queries while supporting virtual/unlisted node pairs
        unique_tgt_feats: List[np.ndarray] = []
        canon_query_to_slot: Dict[Tuple[Any, Any], int] = {}
        query_to_slot: List[int] = []

        pos_map = nx.get_node_attributes(G, "pos")
        cluster_map = nx.get_node_attributes(G, "cluster_id")
        disaster_vec = encode_disaster_onehot(disaster_type) if self.use_disaster_type else None

        for u, v in query_edges:
            ckey = _canonical_node_pair(u, v)
            if ckey not in canon_query_to_slot:
                slot = len(unique_tgt_feats)
                canon_query_to_slot[ckey] = slot
                if (u, v) in edge_to_idx:
                    unique_tgt_feats.append(edge_feats[edge_to_idx[(u, v)]])
                else:
                    # Fallback inductive tokenization for virtual edge query (u, v)
                    pu = tuple(float(c) for c in pos_map.get(u, (0.5, 0.5)))
                    pv = tuple(float(c) for c in pos_map.get(v, (0.5, 0.5)))
                    p1, p2 = (pu, pv) if pu <= pv else (pv, pu)
                    mx, my = 0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1])
                    rdx, rdy = p2[0] - p1[0], p2[1] - p1[1]
                    elen = math.hypot(rdx, rdy)
                    ux, uy = (rdx / elen, rdy / elen) if elen > 1e-8 else (1.0, 0.0)
                    same_c = 1.0 if cluster_map.get(u, 0) == cluster_map.get(v, 1) else 0.0
                    base_v = np.array(
                        [mx, my, ux, uy, min(2.0, elen / 0.25), 1.0, min(2.0, elen / 0.25), 0.0, same_c],
                        dtype=np.float32,
                    )
                    if self.use_disaster_type and disaster_vec is not None:
                        base_v = np.concatenate([base_v, disaster_vec], axis=0)
                    unique_tgt_feats.append(base_v)
            query_to_slot.append(canon_query_to_slot[ckey])

        tgt_x = np.stack(unique_tgt_feats, axis=0)  # (M_uniq, D_x)
        tgt_zeros = np.zeros((tgt_x.shape[0], 2), dtype=np.float32)  # [dummy_status=0.0, obs_flag=0.0]
        tgt_np = np.concatenate([tgt_x, tgt_zeros], axis=-1)

        preds_unique: List[float] = []
        chunk_sz = max(64, int(target_chunk_size))
        for start in range(0, tgt_np.shape[0], chunk_sz):
            tgt_chunk = torch.from_numpy(tgt_np[start : start + chunk_sz]).unsqueeze(0).to(device)
            probs = self.forward(context_tensor, tgt_chunk).squeeze(0).detach().cpu().numpy().ravel()
            preds_unique.extend(float(np.clip(p, 0.0, 1.0)) for p in probs)

        if was_training:
            self.train()

        return {
            edge: preds_unique[query_to_slot[idx]]
            for idx, edge in enumerate(query_edges)
        }

    @torch.no_grad()
    def predict_local_subgraph(
        self,
        nx_graph: Union[nx.Graph, nx.DiGraph],
        edge_status_dict: Optional[Dict[Tuple[Any, Any], Any]],
        anchor_nodes: Union[Any, Iterable[Any]],
        k_hop: int = 2,
        disaster_type: Optional[str] = None,
    ) -> Dict[Tuple[Any, Any], float]:
        """
        Online agent belief-update helper:
        Conditions globally on ALL observed roads across `nx_graph` (Context `C`),
        while querying and returning `q_hat_e` ONLY for unobserved edges within
        `k_hop` hops of `anchor_nodes` (Target `T`).

        By TNP-D's target conditional independence mask, predictions for these local
        edges are mathematically identical to full-graph inference sliced locally,
        while avoiding far-field query compute and preventing far-field belief noise.
        """
        local_targets = get_k_hop_unobserved_edges(
            nx_graph=nx_graph,
            edge_status_dict=edge_status_dict,
            anchor_nodes=anchor_nodes,
            k_hop=k_hop,
        )
        if not local_targets:
            return {}
        return self.predict_edges(
            nx_graph=nx_graph,
            edge_status_dict=edge_status_dict,
            target_edges=local_targets,
            k_hop=k_hop,
            disaster_type=disaster_type,
        )


class TNPDPredictor:
    """
    High-level inference wrapper around `TNPDModel` that loads trained weights
    (auto-configuring hyperparameters from checkpoint metadata) and exposes
    drop-in integration utilities for MARVEL (`H(G)` & dynamic adjacency) and
    SEVAC (`phi(s, a)` lookahead features).
    """

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        device: Optional[Union[str, torch.device]] = None,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 4,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        use_disaster_type: bool = True,
    ):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        if checkpoint_path is None:
            ckpt_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints")
            preferred = "best_tnpd.pt" if use_disaster_type else "best_tnpd_blind.pt"
            cand = os.path.join(ckpt_dir, preferred)
            if os.path.exists(cand):
                checkpoint_path = cand

        self.checkpoint_path = checkpoint_path
        self.model = TNPDModel(
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            use_disaster_type=use_disaster_type,
        ).to(self.device)

        if checkpoint_path is not None and os.path.exists(checkpoint_path):
            ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
            if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
                cfg = ckpt.get("config", {})
                if cfg:
                    self.model = TNPDModel(
                        d_model=cfg.get("d_model", d_model),
                        nhead=cfg.get("nhead", nhead),
                        num_layers=cfg.get("num_layers", num_layers),
                        dim_feedforward=cfg.get("dim_feedforward", dim_feedforward),
                        dropout=cfg.get("dropout", dropout),
                        use_disaster_type=cfg.get("use_disaster_type", use_disaster_type),
                        num_fourier_freqs=cfg.get("num_fourier_freqs", 4),
                    ).to(self.device)
                self.model.load_state_dict(ckpt["model_state_dict"])
            else:
                self.model.load_state_dict(ckpt)

        self.model.eval()

    @property
    def use_disaster_type(self) -> bool:
        return self.model.use_disaster_type

    def predict_edges(
        self,
        nx_graph: Union[nx.Graph, nx.DiGraph],
        edge_status_dict: Optional[Dict[Tuple[Any, Any], Any]],
        target_edges: Optional[Sequence[Tuple[Any, Any]]] = None,
        k_hop: int = 2,
        disaster_type: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[Tuple[Any, Any], float]:
        return self.model.predict_edges(
            nx_graph=nx_graph,
            edge_status_dict=edge_status_dict,
            target_edges=target_edges,
            k_hop=k_hop,
            disaster_type=disaster_type,
            **kwargs,
        )

    def predict_local_subgraph(
        self,
        nx_graph: Union[nx.Graph, nx.DiGraph],
        edge_status_dict: Optional[Dict[Tuple[Any, Any], Any]],
        anchor_nodes: Union[Any, Iterable[Any]],
        k_hop: int = 2,
        disaster_type: Optional[str] = None,
    ) -> Dict[Tuple[Any, Any], float]:
        return self.model.predict_local_subgraph(
            nx_graph=nx_graph,
            edge_status_dict=edge_status_dict,
            anchor_nodes=anchor_nodes,
            k_hop=k_hop,
            disaster_type=disaster_type,
        )

    def update_marvel_adj_and_entropy(
        self,
        nx_graph: Union[nx.Graph, nx.DiGraph],
        adj_matrix: torch.Tensor,
        node_mapping: Dict[Any, int],
        edge_status_dict: Dict[Tuple[Any, Any], Any],
        target_edges: Optional[Sequence[Tuple[Any, Any]]] = None,
        anchor_nodes: Optional[Union[Any, Iterable[Any]]] = None,
        k_hop: int = 2,
        disaster_type: Optional[str] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[Tuple[Any, Any], float]]:
        """
        Adapter for `marvel_modernized/MARVEL/Env_724.py`:
        Predicts blockage probabilities `q_hat_e` (globally on `target_edges` or
        locally within `k_hop` of `anchor_nodes`), updates MARVEL's dynamic
        traversal probability matrix `adj_matrix[u, v] = 1 - q_hat_e`, and computes
        Shannon graph information entropy H(G).
        """
        if anchor_nodes is not None and target_edges is None:
            q_hat = self.predict_local_subgraph(
                nx_graph=nx_graph,
                edge_status_dict=edge_status_dict,
                anchor_nodes=anchor_nodes,
                k_hop=k_hop,
                disaster_type=disaster_type,
            )
        else:
            q_hat = self.predict_edges(
                nx_graph=nx_graph,
                edge_status_dict=edge_status_dict,
                target_edges=target_edges,
                k_hop=k_hop,
                disaster_type=disaster_type,
            )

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
        edge_status_dict: Dict[Tuple[Any, Any], Any],
        time_budget: float,
        anchor_nodes: Optional[Union[Any, Iterable[Any]]] = None,
        k_hop: int = 2,
        disaster_type: Optional[str] = None,
        prior_blockage_prob: float = 0.25,
    ) -> Tuple[np.ndarray, Dict[Tuple[Any, Any], float]]:
        """
        Adapter for `sevac/code/SEVAC/`:
        Computes predicted blockage probabilities `q_hat_e` (across all unobserved
        edges or locally within `k_hop` of `anchor_nodes`) and builds the augmented
        state-action feature vector `phi(s, a)`:
          [time_budget * (1 - q_hat_e), (1 - q_hat_e), q_hat_e] of length `3 * |E|`.
        """
        all_edges = list(nx_graph.edges())
        norm_status = normalize_edge_status_dict(nx_graph, edge_status_dict)

        if anchor_nodes is not None:
            q_hat = self.predict_local_subgraph(
                nx_graph=nx_graph,
                edge_status_dict=edge_status_dict,
                anchor_nodes=anchor_nodes,
                k_hop=k_hop,
                disaster_type=disaster_type,
            )
        else:
            unknown_edges = [e for e in all_edges if norm_status.get(e, STATUS_UNKNOWN) == STATUS_UNKNOWN]
            q_hat = self.predict_edges(
                nx_graph=nx_graph,
                edge_status_dict=edge_status_dict,
                target_edges=unknown_edges,
                k_hop=k_hop,
                disaster_type=disaster_type,
            )

        full_q: Dict[Tuple[Any, Any], float] = {}
        surv_probs = np.zeros(len(all_edges), dtype=np.float64)

        for idx, e in enumerate(all_edges):
            st = norm_status.get(e, STATUS_UNKNOWN)
            if st == STATUS_CLEAR:
                q_val = 0.0
            elif st == STATUS_BLOCKED:
                q_val = 1.0
            else:
                u, v = e
                q_val = float(q_hat.get((u, v), q_hat.get((v, u), prior_blockage_prob)))
            full_q[e] = q_val
            surv_probs[idx] = 1.0 - q_val

        phi_augmented = np.concatenate([
            float(time_budget) * surv_probs,
            surv_probs,
            1.0 - surv_probs,
        ])
        return phi_augmented, full_q


_DEFAULT_PREDICTOR: Optional[TNPDPredictor] = None


def predict_edges(
    nx_graph: Union[nx.Graph, nx.DiGraph],
    edge_status_dict: Optional[Dict[Tuple[Any, Any], Any]],
    target_edges: Optional[Sequence[Tuple[Any, Any]]] = None,
    k_hop: int = 2,
    disaster_type: Optional[str] = None,
    model: Optional[Union[TNPDModel, TNPDPredictor]] = None,
    checkpoint_path: Optional[str] = None,
) -> Dict[Tuple[Any, Any], float]:
    """
    Top-level functional inference API matching `seal.model.predict_edges`:
        predict_edges(nx_graph, edge_status_dict, target_edges, k_hop=2, disaster_type=None)
          -> Dict[edge, float]
    """
    global _DEFAULT_PREDICTOR
    if model is not None:
        return model.predict_edges(
            nx_graph=nx_graph,
            edge_status_dict=edge_status_dict,
            target_edges=target_edges,
            k_hop=k_hop,
            disaster_type=disaster_type,
        )
    if checkpoint_path is not None:
        predictor = TNPDPredictor(checkpoint_path=checkpoint_path)
        return predictor.predict_edges(
            nx_graph=nx_graph,
            edge_status_dict=edge_status_dict,
            target_edges=target_edges,
            k_hop=k_hop,
            disaster_type=disaster_type,
        )
    if _DEFAULT_PREDICTOR is None:
        _DEFAULT_PREDICTOR = TNPDPredictor()
    return _DEFAULT_PREDICTOR.predict_edges(
        nx_graph=nx_graph,
        edge_status_dict=edge_status_dict,
        target_edges=target_edges,
        k_hop=k_hop,
        disaster_type=disaster_type,
    )


def predict_local_subgraph(
    nx_graph: Union[nx.Graph, nx.DiGraph],
    edge_status_dict: Optional[Dict[Tuple[Any, Any], Any]],
    anchor_nodes: Union[Any, Iterable[Any]],
    k_hop: int = 2,
    disaster_type: Optional[str] = None,
    model: Optional[Union[TNPDModel, TNPDPredictor]] = None,
    checkpoint_path: Optional[str] = None,
) -> Dict[Tuple[Any, Any], float]:
    """
    Top-level functional local belief-update helper:
        predict_local_subgraph(nx_graph, edge_status_dict, anchor_nodes, k_hop=2, disaster_type=None)
          -> Dict[edge, float]
    """
    global _DEFAULT_PREDICTOR
    if model is not None:
        return model.predict_local_subgraph(
            nx_graph=nx_graph,
            edge_status_dict=edge_status_dict,
            anchor_nodes=anchor_nodes,
            k_hop=k_hop,
            disaster_type=disaster_type,
        )
    if checkpoint_path is not None:
        predictor = TNPDPredictor(checkpoint_path=checkpoint_path)
        return predictor.predict_local_subgraph(
            nx_graph=nx_graph,
            edge_status_dict=edge_status_dict,
            anchor_nodes=anchor_nodes,
            k_hop=k_hop,
            disaster_type=disaster_type,
        )
    if _DEFAULT_PREDICTOR is None:
        _DEFAULT_PREDICTOR = TNPDPredictor()
    return _DEFAULT_PREDICTOR.predict_local_subgraph(
        nx_graph=nx_graph,
        edge_status_dict=edge_status_dict,
        anchor_nodes=anchor_nodes,
        k_hop=k_hop,
        disaster_type=disaster_type,
    )
