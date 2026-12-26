"""
benchmark/scenario_bank.py
Reproducible, disk-frozen scenario bank generator for the 19 networks
(15 synthetic procedural graphs: 5 Dense, 5 Sparse, 5 Multi-District;
 4 canonical transportation networks: SiouxFalls, Friedrichshain, Anaheim, Winnipeg)
across all 3 Gaussian Process (GP) disaster regimes (Earthquake, Tsunami, Flood).

Guarantees:
1. Fixed deterministic seeds per network, disaster regime, training episode, and
   held-out test instance.
2. Strictly disjoint training vs. held-out unseen test GP disaster realizations.
3. Perimeter/distance-threshold O-D sampling via `graph.graph_builder.sample_od_pairs`
   (K=2 O-D pairs `[(O_1, D_1), (O_2, D_2)]`, where `(O_1, D_1)` serves SEVAC and
   single-agent baselines, and `[(O_1, D_1), (O_2, D_2)]` serves MARVEL K=2).
4. Verified directed path connectivity `O_k -> D_k` in `G_offline = (V, E \\ E_b)`
   for every saved training and test realization, plus precomputed offline shortest-path
   oracle costs `c*_offline` and pre-disaster Least Expected Time `t_LET`.
"""

from __future__ import annotations

import json
import math
import os
import random
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
import pandas as pd

from graph.graph_builder import SpatialGraphGenerator, sample_od_pairs
from graph.gaussian_disaster_simulator import set_disaster_type
from seal.model import prepare_spatial_graph

SYNTHETIC_TOPOLOGIES: Tuple[str, ...] = ("dense", "sparse", "multidistrict")
TOPOLOGY_LABELS: Dict[str, str] = {
    "dense": "Dense",
    "sparse": "Sparse",
    "multidistrict": "Multi-District",
    "canonical": "Canonical",
}
CANONICAL_NETWORKS: Tuple[str, ...] = (
    "SiouxFalls",
    "Friedrichshain",
    "Anaheim",
    "Winnipeg",
)
DISASTER_TYPES: Tuple[str, ...] = ("earthquake", "tsunami", "flood")
BUDGET_FACTORS: Tuple[float, ...] = (0.95, 1.00, 1.05)
MARVEL_SECONDARY_BUDGET_FACTOR: float = 1.20
STATIC_PRIOR_PASS_PROB: float = 0.85


@dataclass
class ScenarioBankConfig:
    base_seed: int = 2026
    synthetic_graphs_per_topology: int = 5
    synthetic_num_nodes: int = 50
    num_train_realizations: int = 25
    num_test_instances: int = 5
    marvel_num_agents: int = 2
    static_prior_prob: float = STATIC_PRIOR_PASS_PROB
    selected_networks: Optional[List[str]] = None
    selected_disasters: Optional[List[str]] = None


def _seed_everything(seed: int) -> np.random.Generator:
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    return np.random.default_rng(seed)


def _load_canonical_directed_and_spatial(
    network_name: str,
    workspace_root: str,
    seed: int,
) -> Tuple[nx.DiGraph, nx.Graph]:
    """
    Loads a canonical road network from `networks/{name}/{name}_network.csv`,
    preserving directed links, road travel times (`Cost`), and empirical/seeded
    travel-time standard deviations (`sigma`), while computing normalized 2D
    spatial coordinates `pos` in [0, 1]^2 via `prepare_spatial_graph`.
    """
    csv_path = os.path.join(
        workspace_root, "networks", network_name, f"{network_name}_network.csv"
    )
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Canonical network CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    rng = np.random.default_rng(seed)

    G_dir = nx.DiGraph()
    for _, row in df.iterrows():
        u = int(row["From"])
        v = int(row["To"])
        if u == v:
            continue
        cost = max(1e-4, float(row["Cost"]))

        # Extract empirical travel-time std if available, else deterministic seeded sigma
        sigma = None
        for scol in ("sigma", "Sigma"):
            if scol in row and pd.notna(row[scol]) and float(row[scol]) > 0:
                sigma = float(row[scol])
                break
        if sigma is None:
            for vcol in ("variance", "Var", "var", "Variance"):
                if vcol in row and pd.notna(row[vcol]) and float(row[vcol]) > 0:
                    sigma = math.sqrt(float(row[vcol]))
                    break
        if sigma is None or sigma <= 0.0:
            sigma = float(rng.uniform(0.10, 0.30) * cost)

        if G_dir.has_edge(u, v):
            # Keep minimum cost parallel link if duplicate rows exist
            if cost < G_dir[u][v]["weight"]:
                G_dir[u][v]["weight"] = cost
                G_dir[u][v]["travel_time"] = cost
                G_dir[u][v]["sigma"] = sigma
        else:
            G_dir.add_edge(u, v, weight=cost, travel_time=cost, sigma=sigma)

    # Restrict to largest strongly connected component for guaranteed bidirectional routing
    if not nx.is_strongly_connected(G_dir):
        largest_scc = max(nx.strongly_connected_components(G_dir), key=len)
        G_dir = G_dir.subgraph(largest_scc).copy()

    # Build spatial undirected backbone for 2D layout & GP disaster field
    G_undir = nx.Graph()
    for n in sorted(G_dir.nodes()):
        G_undir.add_node(n)
    for u, v, d in G_dir.edges(data=True):
        if G_undir.has_edge(u, v):
            G_undir[u][v]["weight"] = 0.5 * (G_undir[u][v]["weight"] + d["weight"])
        else:
            G_undir.add_edge(u, v, weight=d["weight"])

    G_spatial = prepare_spatial_graph(G_undir, seed=seed, copy_graph=False)

    # Copy spatial node metadata back to G_dir
    for n, attr in G_spatial.nodes(data=True):
        G_dir.nodes[n].update(dict(attr))

    for u, v, d in G_dir.edges(data=True):
        xu, yu = G_dir.nodes[u]["pos"]
        xv, yv = G_dir.nodes[v]["pos"]
        d["length"] = float(math.hypot(xu - xv, yu - yv))
        d["midpoint"] = (0.5 * (xu + xv), 0.5 * (yu + yv))

    G_dir.graph["name"] = network_name
    G_dir.graph["topology_group"] = network_name
    G_dir.graph["is_canonical"] = True
    G_spatial.graph["name"] = network_name
    return G_dir, G_spatial


def _build_synthetic_directed_and_spatial(
    regime: str,
    graph_idx: int,
    num_nodes: int,
    seed: int,
) -> Tuple[nx.DiGraph, nx.Graph]:
    """
    Generates a synthetic procedural road network (`dense`, `sparse`, or `multidistrict`)
    using `SpatialGraphGenerator` with deterministic seed and attaches edge `sigma`.
    """
    rng = _seed_everything(seed)
    gen = SpatialGraphGenerator(n_nodes=num_nodes, d_min=0.05)
    G_spatial, _ = gen.build_graph(
        regime=regime,
        C=3,
        num_agents=2,
        rng=rng,
    )

    label_prefix = {
        "dense": "Dense",
        "sparse": "Sparse",
        "multidistrict": "MultiDistrict",
    }[regime]
    network_name = f"{label_prefix}_{graph_idx}"
    topology_group = TOPOLOGY_LABELS[regime]

    G_dir = nx.DiGraph()
    for n, attr in sorted(G_spatial.nodes(data=True), key=lambda x: x[0]):
        pos = attr["pos"]
        G_dir.add_node(
            int(n),
            pos=(float(pos[0]), float(pos[1])),
            cluster_id=int(attr.get("cluster_id", 0)),
            is_origin=bool(attr.get("is_origin", False)),
            is_destination=bool(attr.get("is_destination", False)),
        )

    sigma_rng = np.random.default_rng(seed + 77)
    # Express [0, 1]^2 travel time in standard urban road minutes (1.0 map span at v=1.0 -> 20 min),
    # matching canonical road network Cost scales (SiouxFalls/Friedrichshain/Winnipeg)
    synthetic_time_scale = 20.0
    for u, v, d in sorted(G_spatial.edges(data=True), key=lambda e: (min(e[0], e[1]), max(e[0], e[1]))):
        u_i, v_i = int(u), int(v)
        cost = max(1e-3, float(d["travel_time"]) * synthetic_time_scale)
        sigma = float(sigma_rng.uniform(0.10, 0.30) * cost)
        length = float(d.get("length", cost))
        xu, yu = G_dir.nodes[u_i]["pos"]
        xv, yv = G_dir.nodes[v_i]["pos"]
        midpoint = (0.5 * (xu + xv), 0.5 * (yu + yv))
        is_hwy = int(d.get("is_highway", 0))

        G_dir.add_edge(
            u_i, v_i,
            weight=cost, travel_time=cost, sigma=sigma,
            length=length, midpoint=midpoint, is_highway=is_hwy,
        )
        G_dir.add_edge(
            v_i, u_i,
            weight=cost, travel_time=cost, sigma=sigma,
            length=length, midpoint=midpoint, is_highway=is_hwy,
        )

    G_dir.graph["name"] = network_name
    G_dir.graph["topology_group"] = topology_group
    G_dir.graph["is_canonical"] = False
    G_spatial.graph["name"] = network_name
    return G_dir, G_spatial


def _sample_directed_connected_od_pairs(
    G_dir: nx.DiGraph,
    G_spatial: nx.Graph,
    num_agents: int,
    seed: int,
) -> List[Tuple[int, int]]:
    """
    Uses `sample_od_pairs` on `G_spatial` and verifies directed reachability in `G_dir`
    for every sampled `(O_k, D_k)` pair with distinct origins/destinations.
    """
    rng = np.random.default_rng(seed)
    for attempt in range(40):
        pairs = sample_od_pairs(
            G_spatial,
            num_agents=num_agents,
            perim_radius=0.35,
            min_od_dist=0.65,
            min_agent_sep=0.22,
            avoid_od_overlap=True,
            rng=rng,
        )
        if all(
            o_k != d_k and nx.has_path(G_dir, o_k, d_k)
            for o_k, d_k in pairs
        ):
            return [(int(o), int(d)) for o, d in pairs]

    # Fallback: sample distinct nodes with longest shortest paths in G_dir
    nodes = list(G_dir.nodes())
    rng.shuffle(nodes)
    chosen: List[Tuple[int, int]] = []
    used: set[int] = set()
    for u in nodes:
        if u in used:
            continue
        lengths = nx.single_source_dijkstra_path_length(G_dir, u, weight="weight")
        candidates = [
            (dist, v) for v, dist in lengths.items()
            if v != u and v not in used and dist > 0
        ]
        if candidates:
            candidates.sort(reverse=True)
            top_pool = candidates[: max(1, min(5, len(candidates)))]
            _, v_sel = top_pool[int(rng.integers(0, len(top_pool)))]
            chosen.append((int(u), int(v_sel)))
            used.add(int(u))
            used.add(int(v_sel))
            if len(chosen) == num_agents:
                return chosen
    raise RuntimeError(f"Could not sample {num_agents} connected directed O-D pairs.")


def _draw_solvable_gp_realization(
    G_dir: nx.DiGraph,
    G_spatial_base: nx.Graph,
    disaster_type: str,
    od_pairs: List[Tuple[int, int]],
    realization_seed: int,
    max_attempts: int = 120,
) -> Dict[str, Any]:
    """
    Evaluates the GP posterior hazard field for `(G_spatial_base, disaster_type)` with
    `realization_seed`, draws binary physical road blockages `B_e ~ Bern(q_e)` symmetrically
    on undirected road segments, and verifies directed reachability `O_k -> D_k` in
    `G_offline = (V, E \\ E_b)` for all `k = 1..K`.
    """
    rng = np.random.default_rng(realization_seed)
    G_sp = G_spatial_base.copy()
    G_sp.graph["od_pairs"] = list(od_pairs)
    G_sp.graph["origin"] = int(od_pairs[0][0])
    G_sp.graph["destination"] = int(od_pairs[0][1])

    boundaries = ("right", "left", "top", "bottom")
    boundary_choice = boundaries[realization_seed % len(boundaries)]
    num_epi = 1 if (realization_seed % 2 == 0) else 2

    G_sp, _ = set_disaster_type(
        G_sp,
        disaster_type=disaster_type,
        num_epicenters=num_epi,
        boundary=boundary_choice,
        seed=realization_seed,
    )

    # Extract undirected segment blockage probabilities q_e
    undir_probs: Dict[Tuple[int, int], float] = {}
    for u, v, d in G_sp.edges(data=True):
        key = (min(int(u), int(v)), max(int(u), int(v)))
        undir_probs[key] = float(d.get("blockage_prob", 0.0))

    # Add subtle episode-level latent variation around posterior mean so repeated
    # tsunami/earthquake realizations explore diverse hazard contours
    all_keys = sorted(undir_probs.keys())
    scale = 1.0
    chosen_blocked_dir: Optional[List[Tuple[int, int]]] = None

    for stage in range(6):
        stage_attempts = max(5, max_attempts // 6)
        for _ in range(stage_attempts):
            blocked_undir = set()
            for key in all_keys:
                q_e = min(0.95, max(0.0, undir_probs[key] * scale))
                if float(rng.random()) < q_e:
                    blocked_undir.add(key)

            # Build candidate directed offline graph
            G_off = G_dir.copy()
            blocked_dir: List[Tuple[int, int]] = []
            for u, v in list(G_dir.edges()):
                key = (min(u, v), max(u, v))
                if key in blocked_undir:
                    G_off.remove_edge(u, v)
                    blocked_dir.append((int(u), int(v)))

            if all(nx.has_path(G_off, o_k, d_k) for o_k, d_k in od_pairs):
                chosen_blocked_dir = blocked_dir
                break
        if chosen_blocked_dir is not None:
            break
        scale *= 0.78

    # Safest-corridor fallback if extreme blockage density disconnected all paths
    if chosen_blocked_dir is None:
        protected_undir = set()
        for o_k, d_k in od_pairs:
            def _risk_w(u: int, v: int, d: dict) -> float:
                q = min(0.999, undir_probs.get((min(u, v), max(u, v)), 0.0))
                return -math.log(1.0 - q) + 1e-3 * float(d["weight"])

            safe_path = nx.dijkstra_path(G_dir, o_k, d_k, weight=_risk_w)
            for a, b in zip(safe_path[:-1], safe_path[1:]):
                protected_undir.add((min(a, b), max(a, b)))

        blocked_undir = set()
        for key in all_keys:
            if key in protected_undir:
                continue
            if float(rng.random()) < undir_probs[key]:
                blocked_undir.add(key)

        chosen_blocked_dir = [
            (int(u), int(v))
            for u, v in G_dir.edges()
            if (min(u, v), max(u, v)) in blocked_undir
        ]

    # Compute exact offline shortest-path oracle paths & deterministic costs on G_offline
    blocked_set = set(chosen_blocked_dir)
    G_off_final = G_dir.copy()
    G_off_final.remove_edges_from(blocked_set)

    oracle_paths: List[List[int]] = []
    oracle_costs: List[float] = []
    for o_k, d_k in od_pairs:
        p_off = nx.dijkstra_path(G_off_final, o_k, d_k, weight="weight")
        c_off = sum(float(G_dir[a][b]["weight"]) for a, b in zip(p_off[:-1], p_off[1:]))
        oracle_paths.append([int(x) for x in p_off])
        oracle_costs.append(float(c_off))

    edge_gp_probs = {
        f"{u}->{v}": round(float(undir_probs.get((min(u, v), max(u, v)), 0.0)), 6)
        for u, v in G_dir.edges()
    }

    return {
        "seed": int(realization_seed),
        "boundary": boundary_choice,
        "num_epicenters": int(num_epi),
        "blocked_edges": [[int(u), int(v)] for u, v in chosen_blocked_dir],
        "num_blocked_directed": int(len(chosen_blocked_dir)),
        "blockage_fraction": round(len(chosen_blocked_dir) / max(1, G_dir.number_of_edges()), 4),
        "oracle_paths": oracle_paths,
        "oracle_costs": oracle_costs,
        "mean_gp_prob": round(float(np.mean(list(undir_probs.values()))), 4),
        "edge_gp_probs": edge_gp_probs,
    }


def reconstruct_realization_gp_probs(
    G_dir: nx.DiGraph,
    disaster_type: str,
    od_pairs: Sequence[Sequence[int]],
    realization: Dict[str, Any],
) -> Dict[Tuple[int, int], float]:
    """
    Deterministically reconstructs the exact simulator GP blockage probability field
    `q_e^GP` for any frozen training or test realization `(G_dir, disaster_type, seed)`
    without mutating `G_dir` or swelling scenario JSON files.
    """
    if "edge_gp_probs" in realization and realization["edge_gp_probs"]:
        out: Dict[Tuple[int, int], float] = {}
        for k, val in realization["edge_gp_probs"].items():
            if isinstance(k, str) and "->" in k:
                u_s, v_s = k.split("->", 1)
                out[(int(u_s), int(v_s))] = float(val)
        if out:
            return out

    G_sp = nx.Graph()
    for n, attr in G_dir.nodes(data=True):
        G_sp.add_node(int(n), **dict(attr))
    for u, v, d in G_dir.edges(data=True):
        if G_sp.has_edge(int(u), int(v)):
            G_sp[int(u)][int(v)]["weight"] = 0.5 * (
                float(G_sp[int(u)][int(v)]["weight"]) + float(d["weight"])
            )
        else:
            G_sp.add_edge(int(u), int(v), weight=float(d["weight"]))

    pairs_clean = [(int(o), int(d)) for o, d in od_pairs]
    G_sp.graph["od_pairs"] = list(pairs_clean)
    G_sp.graph["origin"] = int(pairs_clean[0][0])
    G_sp.graph["destination"] = int(pairs_clean[0][1])

    r_seed = int(realization["seed"])
    boundaries = ("right", "left", "top", "bottom")
    boundary_choice = str(realization.get("boundary", boundaries[r_seed % len(boundaries)]))
    num_epi = int(realization.get("num_epicenters", 1 if (r_seed % 2 == 0) else 2))

    G_sp, _ = set_disaster_type(
        G_sp,
        disaster_type=disaster_type,
        num_epicenters=num_epi,
        boundary=boundary_choice,
        seed=r_seed,
    )

    undir_probs: Dict[Tuple[int, int], float] = {}
    for u, v, d in G_sp.edges(data=True):
        ckey = (min(int(u), int(v)), max(int(u), int(v)))
        undir_probs[ckey] = float(d.get("blockage_prob", 0.0))

    dir_probs: Dict[Tuple[int, int], float] = {}
    for u, v in G_dir.edges():
        ui, vi = int(u), int(v)
        ckey = (min(ui, vi), max(ui, vi))
        dir_probs[(ui, vi)] = float(undir_probs.get(ckey, 0.0))
    return dir_probs


def _export_graph_csv_for_marvel_and_sevac(
    G_dir: nx.DiGraph,
    csv_path: str,
    static_prior_prob: float,
) -> None:
    """
    Exports a standardized road network CSV (`From,To,Cost,sigma,prob`) consumed
    directly by `marvel_modernized.MARVEL.Embedding_dijkandrandom.Node2Vec` and
    `sevac.code.SEVAC.network_operations.create_network` without altering their code.
    """
    rows = []
    for u, v, d in G_dir.edges(data=True):
        rows.append({
            "From": int(u),
            "To": int(v),
            "Cost": float(d["weight"]),
            "sigma": float(d["sigma"]),
            "prob": float(static_prior_prob),
        })
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    pd.DataFrame(rows).to_csv(csv_path, index=False)


def serialize_directed_graph(G_dir: nx.DiGraph) -> Dict[str, Any]:
    nodes_payload = []
    for n, d in sorted(G_dir.nodes(data=True), key=lambda x: x[0]):
        pos = d.get("pos", (0.5, 0.5))
        nodes_payload.append({
            "id": int(n),
            "pos": [float(pos[0]), float(pos[1])],
            "cluster_id": int(d.get("cluster_id", 0)),
        })
    edges_payload = []
    for u, v, d in G_dir.edges(data=True):
        edges_payload.append({
            "u": int(u),
            "v": int(v),
            "weight": float(d["weight"]),
            "sigma": float(d["sigma"]),
            "length": float(d.get("length", d["weight"])),
        })
    return {
        "name": G_dir.graph.get("name", "unknown"),
        "topology_group": G_dir.graph.get("topology_group", "unknown"),
        "is_canonical": bool(G_dir.graph.get("is_canonical", False)),
        "num_nodes": G_dir.number_of_nodes(),
        "num_edges": G_dir.number_of_edges(),
        "nodes": nodes_payload,
        "edges": edges_payload,
    }


def deserialize_directed_graph(payload: Dict[str, Any]) -> nx.DiGraph:
    G_dir = nx.DiGraph()
    G_dir.graph["name"] = payload["name"]
    G_dir.graph["topology_group"] = payload["topology_group"]
    G_dir.graph["is_canonical"] = bool(payload["is_canonical"])
    for nd in payload["nodes"]:
        G_dir.add_node(
            int(nd["id"]),
            pos=(float(nd["pos"][0]), float(nd["pos"][1])),
            cluster_id=int(nd["cluster_id"]),
        )
    for ed in payload["edges"]:
        G_dir.add_edge(
            int(ed["u"]),
            int(ed["v"]),
            weight=float(ed["weight"]),
            travel_time=float(ed["weight"]),
            sigma=float(ed["sigma"]),
            length=float(ed["length"]),
        )
    all_edges = list(G_dir.edges())
    G_dir.graph["all_edges"] = all_edges
    G_dir.graph["edge_to_idx"] = {e: idx for idx, e in enumerate(all_edges)}
    return G_dir


def build_or_load_scenario_bank(
    output_dir: str,
    workspace_root: str,
    cfg: ScenarioBankConfig,
    force_regenerate: bool = False,
) -> Dict[str, Any]:
    """
    Builds or loads the frozen scenario bank at `{output_dir}/scenario_bank/`.
    Returns an in-memory dictionary containing:
      - `config`: ScenarioBankConfig dict
      - `graphs`: `{network_name: {"G_dir": nx.DiGraph, "csv_path": str, "meta": dict}}`
      - `pairs`: list of 57 (or filtered) `(network_name, disaster_type)` scenario bundles
    """
    bank_dir = os.path.join(output_dir, "scenario_bank")
    graphs_dir = os.path.join(bank_dir, "graphs")
    scenarios_dir = os.path.join(bank_dir, "scenarios")
    manifest_path = os.path.join(bank_dir, "manifest.json")

    os.makedirs(graphs_dir, exist_ok=True)
    os.makedirs(scenarios_dir, exist_ok=True)

    # Determine active network list (15 synthetic + 4 canonical = 19 networks by default)
    network_specs: List[Tuple[str, str, Optional[str], int]] = []
    idx_counter = 0
    for regime in SYNTHETIC_TOPOLOGIES:
        label_prefix = {
            "dense": "Dense",
            "sparse": "Sparse",
            "multidistrict": "MultiDistrict",
        }[regime]
        for g_idx in range(cfg.synthetic_graphs_per_topology):
            net_name = f"{label_prefix}_{g_idx}"
            if cfg.selected_networks is None or net_name in cfg.selected_networks:
                network_specs.append((net_name, "synthetic", regime, g_idx))
            idx_counter += 1

    for canon_name in CANONICAL_NETWORKS:
        if cfg.selected_networks is None or canon_name in cfg.selected_networks:
            network_specs.append((canon_name, "canonical", None, idx_counter))
        idx_counter += 1

    active_disasters = [
        d for d in DISASTER_TYPES
        if cfg.selected_disasters is None or d in cfg.selected_disasters
    ]

    # Check if compatible frozen bank already exists on disk
    if not force_regenerate and os.path.exists(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
            saved_cfg = manifest.get("config", {})
            expected_pairs = {(n[0], d) for n in network_specs for d in active_disasters}
            existing_pairs = {
                (p["network_name"], p["disaster_type"]) for p in manifest.get("pairs", [])
            }
            if (
                saved_cfg.get("base_seed") == cfg.base_seed
                and saved_cfg.get("synthetic_num_nodes") == cfg.synthetic_num_nodes
                and saved_cfg.get("num_train_realizations", 0) >= cfg.num_train_realizations
                and saved_cfg.get("num_test_instances", 0) >= cfg.num_test_instances
                and expected_pairs.issubset(existing_pairs)
            ):
                graphs_loaded: Dict[str, Dict[str, Any]] = {}
                for net_name, _, _, _ in network_specs:
                    g_json_path = os.path.join(graphs_dir, f"{net_name}.json")
                    g_csv_path = os.path.join(graphs_dir, f"{net_name}.csv")
                    with open(g_json_path, "r", encoding="utf-8") as gf:
                        g_payload = json.load(gf)
                    graphs_loaded[net_name] = {
                        "G_dir": deserialize_directed_graph(g_payload),
                        "csv_path": g_csv_path,
                        "meta": {
                            "name": g_payload["name"],
                            "topology_group": g_payload["topology_group"],
                            "is_canonical": g_payload["is_canonical"],
                            "num_nodes": g_payload["num_nodes"],
                            "num_edges": g_payload["num_edges"],
                        },
                    }

                pairs_loaded = []
                for p_entry in manifest["pairs"]:
                    key = (p_entry["network_name"], p_entry["disaster_type"])
                    if key in expected_pairs:
                        scen_file = os.path.join(scenarios_dir, p_entry["scenario_file"])
                        with open(scen_file, "r", encoding="utf-8") as sf:
                            scen_data = json.load(sf)
                        scen_data["train_realizations"] = scen_data["train_realizations"][
                            : cfg.num_train_realizations
                        ]
                        scen_data["test_instances"] = scen_data["test_instances"][
                            : cfg.num_test_instances
                        ]
                        pairs_loaded.append(scen_data)

                print(
                    f"[ScenarioBank] Loaded frozen scenario bank from {bank_dir} "
                    f"({len(graphs_loaded)} networks, {len(pairs_loaded)} network-disaster pairs)."
                )
                return {
                    "config": asdict(cfg),
                    "bank_dir": bank_dir,
                    "graphs": graphs_loaded,
                    "pairs": pairs_loaded,
                }
        except Exception as exc:
            print(f"[ScenarioBank] Regenerating scenario bank ({exc})...")

    print(
        f"[ScenarioBank] Generating & freezing scenario bank: "
        f"{len(network_specs)} networks x {len(active_disasters)} GP disasters "
        f"= {len(network_specs) * len(active_disasters)} combinations..."
    )

    graphs_out: Dict[str, Dict[str, Any]] = {}
    spatial_cache: Dict[str, nx.Graph] = {}

    for net_idx, (net_name, kind, regime, g_idx) in enumerate(network_specs):
        graph_seed = cfg.base_seed + 1000 * (net_idx + 1)
        if kind == "synthetic":
            assert regime is not None
            G_dir, G_spatial = _build_synthetic_directed_and_spatial(
                regime=regime,
                graph_idx=g_idx,
                num_nodes=cfg.synthetic_num_nodes,
                seed=graph_seed,
            )
        else:
            G_dir, G_spatial = _load_canonical_directed_and_spatial(
                network_name=net_name,
                workspace_root=workspace_root,
                seed=graph_seed,
            )

        all_edges = list(G_dir.edges())
        G_dir.graph["all_edges"] = all_edges
        G_dir.graph["edge_to_idx"] = {e: idx for idx, e in enumerate(all_edges)}

        g_json_path = os.path.join(graphs_dir, f"{net_name}.json")
        g_csv_path = os.path.join(graphs_dir, f"{net_name}.csv")
        g_payload = serialize_directed_graph(G_dir)
        with open(g_json_path, "w", encoding="utf-8") as gf:
            json.dump(g_payload, gf, indent=2)
        _export_graph_csv_for_marvel_and_sevac(G_dir, g_csv_path, cfg.static_prior_prob)

        graphs_out[net_name] = {
            "G_dir": G_dir,
            "csv_path": g_csv_path,
            "meta": {
                "name": g_payload["name"],
                "topology_group": g_payload["topology_group"],
                "is_canonical": g_payload["is_canonical"],
                "num_nodes": g_payload["num_nodes"],
                "num_edges": g_payload["num_edges"],
            },
        }
        spatial_cache[net_name] = G_spatial

    pairs_out: List[Dict[str, Any]] = []
    manifest_pairs: List[Dict[str, Any]] = []

    for net_idx, (net_name, _, _, _) in enumerate(network_specs):
        G_dir = graphs_out[net_name]["G_dir"]
        G_spatial = spatial_cache[net_name]
        topo_group = graphs_out[net_name]["meta"]["topology_group"]

        for d_idx, disaster_type in enumerate(active_disasters):
            combo_seed = cfg.base_seed + 10000 * (net_idx + 1) + 1000 * (d_idx + 1)

            # Sample perimeter O-D pairs [(O_1, D_1), (O_2, D_2)] for this (graph, disaster_type)
            od_pairs = _sample_directed_connected_od_pairs(
                G_dir=G_dir,
                G_spatial=G_spatial,
                num_agents=cfg.marvel_num_agents,
                seed=combo_seed + 11,
            )

            # Pre-disaster Least Expected Time (LET) paths & travel-time stds per agent
            let_paths: List[List[int]] = []
            let_costs: List[float] = []
            let_sigmas: List[float] = []
            for o_k, d_k in od_pairs:
                p_let = nx.dijkstra_path(G_dir, o_k, d_k, weight="weight")
                c_let = sum(
                    float(G_dir[a][b]["weight"]) for a, b in zip(p_let[:-1], p_let[1:])
                )
                s_let = math.sqrt(
                    sum(
                        float(G_dir[a][b]["sigma"]) ** 2
                        for a, b in zip(p_let[:-1], p_let[1:])
                    )
                )
                let_paths.append([int(x) for x in p_let])
                let_costs.append(float(c_let))
                let_sigmas.append(float(s_let))

            # Disjoint Training GP Disaster Realizations (seed stream: combo_seed + 10_000 + i)
            train_realizations: List[Dict[str, Any]] = []
            for tr_i in range(cfg.num_train_realizations):
                tr_seed = combo_seed + 10_000 + tr_i * 17
                tr_real = _draw_solvable_gp_realization(
                    G_dir=G_dir,
                    G_spatial_base=G_spatial,
                    disaster_type=disaster_type,
                    od_pairs=od_pairs,
                    realization_seed=tr_seed,
                )
                tr_real["split"] = "train"
                tr_real["realization_idx"] = tr_i
                # Compact storage: omit per-edge float dict on train realizations to keep JSON lean
                tr_real.pop("edge_gp_probs", None)
                train_realizations.append(tr_real)

            # Held-Out Unseen Test GP Disaster Realizations (disjoint seed stream: combo_seed + 1_000_000 + j)
            test_instances: List[Dict[str, Any]] = []
            for te_j in range(cfg.num_test_instances):
                te_seed = combo_seed + 1_000_000 + te_j * 31
                te_real = _draw_solvable_gp_realization(
                    G_dir=G_dir,
                    G_spatial_base=G_spatial,
                    disaster_type=disaster_type,
                    od_pairs=od_pairs,
                    realization_seed=te_seed,
                )
                te_real["split"] = "test"
                te_real["instance_idx"] = te_j
                te_real["instance_id"] = f"{net_name}__{disaster_type}__test_{te_j}"
                te_real["rollout_base_seed"] = te_seed + 500_000
                te_real.pop("edge_gp_probs", None)
                test_instances.append(te_real)

            scen_filename = f"{net_name}__{disaster_type}.json"
            scen_bundle = {
                "network_name": net_name,
                "topology_group": topo_group,
                "is_canonical": graphs_out[net_name]["meta"]["is_canonical"],
                "num_nodes": G_dir.number_of_nodes(),
                "num_edges": G_dir.number_of_edges(),
                "disaster_type": disaster_type,
                "combo_seed": combo_seed,
                "od_pairs": [[int(o), int(d)] for o, d in od_pairs],
                "sevac_od": [int(od_pairs[0][0]), int(od_pairs[0][1])],
                "marvel_od_pairs": [[int(o), int(d)] for o, d in od_pairs],
                "let_paths": let_paths,
                "let_costs": let_costs,
                "let_sigmas": let_sigmas,
                "budget_factors": list(BUDGET_FACTORS),
                "marvel_secondary_budget_factor": MARVEL_SECONDARY_BUDGET_FACTOR,
                "static_prior_prob": cfg.static_prior_prob,
                "train_realizations": train_realizations,
                "test_instances": test_instances,
            }

            with open(os.path.join(scenarios_dir, scen_filename), "w", encoding="utf-8") as sf:
                json.dump(scen_bundle, sf, indent=2)

            pairs_out.append(scen_bundle)
            manifest_pairs.append({
                "network_name": net_name,
                "topology_group": topo_group,
                "disaster_type": disaster_type,
                "scenario_file": scen_filename,
                "sevac_od": scen_bundle["sevac_od"],
                "marvel_od_pairs": scen_bundle["marvel_od_pairs"],
                "let_cost_primary": round(let_costs[0], 4),
                "num_train_realizations": len(train_realizations),
                "num_test_instances": len(test_instances),
            })

    manifest_payload = {
        "config": asdict(cfg),
        "num_networks": len(graphs_out),
        "num_pairs": len(pairs_out),
        "pairs": manifest_pairs,
    }
    with open(manifest_path, "w", encoding="utf-8") as mf:
        json.dump(manifest_payload, mf, indent=2)

    print(
        f"[ScenarioBank] Frozen {len(pairs_out)} (network, disaster) scenario bundles to {bank_dir}."
    )
    return {
        "config": asdict(cfg),
        "bank_dir": bank_dir,
        "graphs": graphs_out,
        "pairs": pairs_out,
    }
