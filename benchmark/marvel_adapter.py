"""
benchmark/marvel_adapter.py
Non-intrusive adapter for training and evaluating MARVEL (`marvel_modernized/MARVEL/`)
with K=2 cooperative agents and `predictor=None` (static uniform prior `p_0` on
unobserved edges; zero SEAL blockage predictions) across synthetic procedural graphs
and canonical transportation networks under GP disaster regimes.

Strict non-modification guarantee:
Imports the unmodified `GAT` policy network (`GAT_zzt_725.py`), `Env` (`Env_724.py`),
and `Node2Vec` (`Embedding_dijkandrandom.py`) directly from `marvel_modernized/MARVEL/`
without editing any file inside `marvel_modernized/`.
"""

from __future__ import annotations

from collections import deque
import math
import os
import random
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import networkx as nx
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MARVEL_CODE_DIR = os.path.join(WORKSPACE_ROOT, "marvel_modernized", "MARVEL")
if MARVEL_CODE_DIR not in sys.path:
    sys.path.insert(0, MARVEL_CODE_DIR)

# Import unmodified MARVEL classes directly from marvel_modernized/MARVEL/
from Embedding_dijkandrandom import Node2Vec  # noqa: E402
from Env_724 import Env as BaseMarvelEnv  # noqa: E402
from GAT_zzt_725 import GAT  # noqa: E402

from benchmark.rollout_utils import (  # noqa: E402
    compute_dynamic_adj_entropy,
    compute_graph_entropy,
    compute_rollout_oracle_cost,
    sample_truncated_edge_times,
)
from benchmark.scenario_bank import reconstruct_realization_gp_probs  # noqa: E402


def _scaled_node2vec_params(num_nodes: int) -> Tuple[int, int, int]:
    """
    Computes graph-size-aware walk repetition hyperparameters passed into
    `Node2Vec.__init__(...)` so Skip-Gram corpus generation stays O(1) memory
    and fast across both 24-node SiouxFalls and 1040-node Winnipeg without
    modifying `Embedding_dijkandrandom.py`.
    """
    if num_nodes <= 30:
        return 40, 25, 4
    if num_nodes <= 80:
        return 16, 10, 3
    if num_nodes <= 300:
        return 6, 3, 2
    return 4, 1, 2


class GPDisasterMarvelEnv(BaseMarvelEnv):
    """
    Adapter subclass of `marvel_modernized.MARVEL.Env_724.Env` that binds MARVEL's
    shared belief matrix (`adj_matrix`), entropy reduction (`-Delta H`), and online
    expert guidance to frozen GP disaster realizations with `predictor=None`
    (uniform static prior `p_0` on unobserved roads).
    """

    def __init__(
        self,
        graph_csv_path: str,
        G_dir: nx.DiGraph,
        model_path: str,
        emb_size: int,
        robots: List[Dict[str, Any]],
        device: torch.device,
        static_prior_prob: float = 0.85,
        predictor: Any = None,
        k_hop: int = 2,
        disaster_type: Optional[str] = None,
        belief_eps: float = 1e-3,
        pred_block_threshold: float = 0.70,
    ):
        self.device = device
        self.robots = robots
        self.static_prior_prob = float(static_prior_prob)
        self.G_dir = G_dir
        self.predictor = predictor
        self.k_hop = max(1, int(k_hop))
        self.disaster_type = disaster_type
        self.belief_eps = float(belief_eps)
        self.pred_block_threshold = float(pred_block_threshold)
        for robot in self.robots:
            robot["time_spent"] = torch.tensor(
                float(robot["time_spent"]), dtype=torch.float32, device=self.device
            )

        self.goal_nodes = [int(robot["goal_node"]) for robot in robots]
        n_param, rep_param, iters_param = _scaled_node2vec_params(G_dir.number_of_nodes())

        # Instantiate unmodified Node2Vec using materialized graph CSV
        self.node2vec = Node2Vec(
            data_name=graph_csv_path,
            emb_size=emb_size,
            n=n_param,
            repeat_times=rep_param,
            num_iters=iters_param,
            device=self.device,
        )
        self.num_nodes = self.node2vec.G.number_of_nodes()
        self.node_mapping = {
            int(node): idx for idx, node in enumerate(self.node2vec.G.nodes())
        }
        self.idx_to_node = {idx: int(node) for node, idx in self.node_mapping.items()}

        # Exact edge mean/sigma dictionary matching scenario bank
        self.mean_edge_weights: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]] = {}
        for u, v, d in G_dir.edges(data=True):
            m_t = torch.tensor(float(d["weight"]), dtype=torch.float32, device=self.device)
            s_t = torch.tensor(float(d["sigma"]), dtype=torch.float32, device=self.device)
            self.mean_edge_weights[(int(u), int(v))] = (m_t, s_t)
            if self.node2vec.G.has_edge(int(u), int(v)):
                self.node2vec.G[int(u)][int(v)]["weight"] = float(d["weight"])
                self.node2vec.G[int(u)][int(v)]["probability"] = self.static_prior_prob

        self.initial_adj_matrix = self.generate_adj_matrix().to(self.device)
        self.adj_matrix = self.initial_adj_matrix.clone()

        self.original_node_features = self.generate_node_features(model_path, emb_size).to(
            self.device
        )
        self.node_features = self.original_node_features.clone()
        self.new_node_features = self.node_features.clone()

        self.global_time_spent = torch.tensor(0.0, dtype=torch.float32, device=self.device)
        self.visited_nodes: Set[int] = set()
        self.active_blocked_set: Set[Tuple[int, int]] = set()
        self.observed_directed_edges: Set[Tuple[int, int]] = set()
        self.observed_blocked_edges: Set[Tuple[int, int]] = set()
        self.edge_status_dict: Dict[Tuple[int, int], int] = {}
        self.discovered_blockage_nodes: Set[int] = set()
        self.mapped_directed_edge_indices: List[Tuple[int, int]] = [
            (self.node_mapping[int(u)], self.node_mapping[int(v)])
            for u, v in self.node2vec.G.edges()
        ]
        self.embedding_cache: Dict[frozenset, torch.Tensor] = {
            frozenset(): self.original_node_features.detach().clone()
        }
        self.total_directed_edges: int = self.node2vec.G.number_of_edges()

    def _compute_current_entropy(self) -> float:
        if self.predictor is not None:
            return compute_dynamic_adj_entropy(
                self.adj_matrix, self.mapped_directed_edge_indices
            )
        unobs = self.total_directed_edges - len(self.observed_directed_edges)
        return compute_graph_entropy(unobs, self.static_prior_prob)

    def _apply_local_predictor_belief_update(self) -> None:
        """
        Updates MARVEL's shared local belief matrix `adj_matrix` strictly on unobserved
        edges within `k_hop` of active robot intersections and discovered blockage endpoints
        (`1 - q_hat_e` clamped to `[eps, 1 - eps]`), leaving far-field unobserved edges at
        `static_prior_prob` (`p_0`) and directly observed edges strictly in `{0.0, 1.0}`.
        """
        if self.predictor is None:
            return

        anchor_nodes: Set[int] = {
            int(r["current_node"]) for r in self.robots
        } | set(self.discovered_blockage_nodes)
        if not anchor_nodes:
            return

        q_hat = self.predictor.predict_local_subgraph(
            nx_graph=self.G_dir,
            edge_status_dict=self.edge_status_dict,
            anchor_nodes=anchor_nodes,
            k_hop=self.k_hop,
            disaster_type=self.disaster_type,
        )
        if not q_hat:
            return

        eps = self.belief_eps
        lo, hi = eps, 1.0 - eps
        for (u, v), q_val in q_hat.items():
            ui, vi = int(u), int(v)
            if (ui, vi) in self.observed_directed_edges:
                continue
            if ui in self.node_mapping and vi in self.node_mapping:
                p_pass = float(min(hi, max(lo, 1.0 - float(q_val))))
                self.adj_matrix[self.node_mapping[ui], self.node_mapping[vi]] = p_pass

    def _get_or_compute_node_features(self, model_path: str, emb_size: int) -> torch.Tensor:
        """
        Returns exact Skip-Gram node features for the current set of observed blocked
        edges (`temp_G` in `Node2Vec` depends solely on which edges have `adj_matrix == 0`,
        and `Node2Vec.train` seeds `torch.manual_seed(616)` deterministically).
        """
        cache_key = frozenset(self.observed_blocked_edges)
        cached = self.embedding_cache.get(cache_key)
        if cached is not None:
            return cached.clone().to(self.device)
        with torch.enable_grad():
            feats = self.generate_node_features(model_path, emb_size).detach().to(self.device)
        if len(self.embedding_cache) < 256:
            self.embedding_cache[cache_key] = feats.clone()
        return feats.clone()

    def set_disaster_realization(
        self,
        blocked_edges: Iterable[Tuple[int, int]],
        emb_size: int,
        model_path: str = "",
    ) -> Tuple[float, int]:
        """
        Resets the fleet environment to a specific GP disaster realization and reveals
        incident edges at all robots' starting intersections `O_k` upon deployment (`t=0`).
        Returns `(entropy_at_t0_after_spawn, unobserved_count_at_t0)`.
        """
        self.active_blocked_set = {(int(u), int(v)) for u, v in blocked_edges}
        self.observed_directed_edges = set()
        self.observed_blocked_edges = set()
        if self.predictor is not None:
            self.edge_status_dict = {}
            self.discovered_blockage_nodes = set()
            if hasattr(self.predictor, "reset_episode_cache"):
                self.predictor.reset_episode_cache()
        self.adj_matrix = self.initial_adj_matrix.detach().clone().to(self.device)
        self.node_features = self.original_node_features.detach().clone().to(self.device)
        self.new_node_features = self.node_features.detach().clone().to(self.device)
        self.visited_nodes = set()

        any_blocked_at_spawn = False
        for robot in self.robots:
            start_n = int(robot["start_node"])
            robot["current_node"] = start_n
            robot["time_spent"] = torch.tensor(0.0, dtype=torch.float32, device=self.device)
            _, newly_blk = self.reveal_incident_edges(start_n, trigger_predictor=False)
            self.visited_nodes.add(start_n)
            if newly_blk:
                any_blocked_at_spawn = True

        if self.predictor is not None:
            self._apply_local_predictor_belief_update()

        unobs = self.total_directed_edges - len(self.observed_directed_edges)
        h_start = self._compute_current_entropy()
        return h_start, unobs

    def reveal_incident_edges(
        self,
        node_id: int,
        trigger_predictor: bool = True,
    ) -> Tuple[float, bool]:
        """
        Reveals the realized open/blocked status of all edges incident to `node_id`
        in the fleet's shared belief matrix `adj_matrix` (broadcast instantaneously
        across all agents per Thesis Section 3.2).
        Returns `(delta_H_positive, discovered_any_blocked_edge)`.
        """
        u = int(node_id)
        u_idx = self.node_mapping[u]
        newly_observed = 0
        discovered_blocked = False
        h_before = self._compute_current_entropy() if self.predictor is not None else 0.0

        for _, v in self.node2vec.G.out_edges(u):
            v_int = int(v)
            v_idx = self.node_mapping[v_int]
            if (u, v_int) not in self.observed_directed_edges:
                is_blk = (u, v_int) in self.active_blocked_set
                new_val = 0.0 if is_blk else 1.0
                self.adj_matrix[u_idx, v_idx] = new_val
                self.observed_directed_edges.add((u, v_int))
                newly_observed += 1
                if self.predictor is not None:
                    self.edge_status_dict[(u, v_int)] = 1 if is_blk else 0
                if is_blk:
                    discovered_blocked = True
                    self.observed_blocked_edges.add((u, v_int))
                    if self.predictor is not None:
                        self.discovered_blockage_nodes.add(u)
                        self.discovered_blockage_nodes.add(v_int)

            # Physical road blockages on bidirectional segments are observed symmetrically
            if self.node2vec.G.has_edge(v_int, u) and (v_int, u) not in self.observed_directed_edges:
                is_rev_blk = (v_int, u) in self.active_blocked_set
                self.adj_matrix[v_idx, u_idx] = 0.0 if is_rev_blk else 1.0
                self.observed_directed_edges.add((v_int, u))
                newly_observed += 1
                if self.predictor is not None:
                    self.edge_status_dict[(v_int, u)] = 1 if is_rev_blk else 0
                if is_rev_blk:
                    discovered_blocked = True
                    self.observed_blocked_edges.add((v_int, u))
                    if self.predictor is not None:
                        self.discovered_blockage_nodes.add(u)
                        self.discovered_blockage_nodes.add(v_int)

        if self.predictor is not None:
            if trigger_predictor and newly_observed > 0:
                self._apply_local_predictor_belief_update()
            h_after = self._compute_current_entropy()
            delta_h = max(0.0, h_before - h_after)
        else:
            delta_h = compute_graph_entropy(newly_observed, self.static_prior_prob)
        return delta_h, discovered_blocked

    def _build_gat_edge_index(self) -> Tuple[torch.Tensor, int]:
        """
        Constructs the GAT's `edge_index` from `self.adj_matrix` and returns
        `(edge_index, num_provisionally_pruned_edges)`.
        When `self.predictor is not None`, provisionally prunes unobserved edges with
        predicted blockage `q_hat >= pred_block_threshold` (i.e. passability
        `adj_matrix <= 1.0 - pred_block_threshold`) while always keeping physically
        observed open edges (`adj_matrix == 1.0`).
        """
        pos_mask = self.adj_matrix > 0.0
        if self.predictor is None:
            return torch.stack(torch.where(pos_mask)).to(self.device), 0

        pass_thresh = 1.0 - self.pred_block_threshold
        kept_mask = (self.adj_matrix == 1.0) | (self.adj_matrix > pass_thresh)
        pruned_count = int((pos_mask & ~kept_mask).sum().item())
        if not bool(kept_mask.any().item()):
            return torch.stack(torch.where(pos_mask)).to(self.device), 0
        return torch.stack(torch.where(kept_mask)).to(self.device), pruned_count

    def _select_candidate_next_nodes(self, curr_idx: int) -> torch.Tensor:
        """
        Returns candidate neighbor indices from `curr_idx`.
        Prefers physically open neighbors with `adj_matrix > (1.0 - pred_block_threshold)`
        when `self.predictor is not None`, falling back to all physically open neighbors
        (`adj_matrix == 1.0`) if all exceed the threshold.
        """
        phys_open_mask = self.adj_matrix[curr_idx] == 1.0
        if self.predictor is not None:
            pass_thresh = 1.0 - self.pred_block_threshold
            preferred_mask = phys_open_mask & (self.adj_matrix[curr_idx] > pass_thresh)
            preferred_nodes = torch.where(preferred_mask)[0]
            if len(preferred_nodes) > 0:
                return preferred_nodes
        return torch.where(phys_open_mask)[0]

    def _fast_expert_action(
        self, robot: Dict[str, Any]
    ) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
        """
        Computes MARVEL's exact online expert target `argmax (sum_i lambda_i P_i - H)`
        using only the fleet's current shared belief `adj_matrix` (NEVER peeking at
        unobserved ground-truth GP blockages!) without deep-copying NetworkX graphs.
        """
        current_node = int(robot["current_node"])
        goal_node = int(robot["goal_node"])
        rob_num = int(robot["robot_num"])
        curr_idx = self.node_mapping[current_node]

        next_nodes = self._select_candidate_next_nodes(curr_idx)
        if len(next_nodes) == 0:
            return None, next_nodes
        if len(next_nodes) == 1:
            return next_nodes[0], next_nodes

        adj_cpu = self.adj_matrix.detach().cpu().numpy()

        # Edge weight view over believed-traversable edges (open == 1.0 or unobserved == p_0 > 0)
        def _belief_weight(u: int, v: int, d: dict) -> Optional[float]:
            val = adj_cpu[self.node_mapping[int(u)], self.node_mapping[int(v)]]
            if val <= 0.0:
                return None
            # Penalize unobserved edges slightly by 1/p_0 expected traversal factor
            return float(d["weight"]) if val >= 0.999 else float(d["weight"]) / max(0.2, float(val))

        # Precompute baseline arrival probabilities for non-active peer robots
        peer_prob_sum = 0.0
        for peer in self.robots:
            if int(peer["robot_num"]) == rob_num:
                continue
            p_curr = int(peer["current_node"])
            p_goal = int(peer["goal_node"])
            if p_curr == p_goal:
                peer_prob_sum += float(peer["importance"]) * 1.0
                continue
            try:
                p_path = nx.dijkstra_path(self.node2vec.G, p_curr, p_goal, weight=_belief_weight)
                mu_tot = sum(
                    float(self.mean_edge_weights[(p_path[k], p_path[k + 1])][0].item())
                    for k in range(len(p_path) - 1)
                )
                var_tot = sum(
                    float(self.mean_edge_weights[(p_path[k], p_path[k + 1])][1].item()) ** 2
                    for k in range(len(p_path) - 1)
                )
                rem = float(peer["max_time"]) - float(peer["time_spent"].item())
                z = (rem - mu_tot) / math.sqrt(var_tot + 1e-8)
                peer_prob_sum += float(peer["importance"]) / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
            except nx.NetworkXNoPath:
                pass

        scores: List[float] = []
        for cand_idx_t in next_nodes:
            cand_idx = int(cand_idx_t.item())
            cand_node = self.idx_to_node[cand_idx]

            # Expected entropy reduction bonus (-sum p_e log p_e > 0) for visiting `cand_node`
            if self.predictor is not None:
                entropy_bonus = 0.0
                if cand_node not in self.visited_nodes:
                    for _, nbr in self.node2vec.G.out_edges(cand_node):
                        nbr_int = int(nbr)
                        if (cand_node, nbr_int) not in self.observed_directed_edges:
                            p_uv = float(adj_cpu[cand_idx, self.node_mapping[nbr_int]])
                            if 1e-12 < p_uv < 1.0 - 1e-12:
                                entropy_bonus -= p_uv * math.log(p_uv)
            else:
                unobs_at_cand = 0
                if cand_node not in self.visited_nodes:
                    for _, nbr in self.node2vec.G.out_edges(cand_node):
                        if (cand_node, int(nbr)) not in self.observed_directed_edges:
                            unobs_at_cand += 1
                entropy_bonus = compute_graph_entropy(unobs_at_cand, self.static_prior_prob)

            step_mu = float(self.mean_edge_weights[(current_node, cand_node)][0].item())
            new_spent = float(robot["time_spent"].item()) + step_mu

            if cand_node == goal_node:
                own_prob = 1.0 if new_spent <= float(robot["max_time"]) else (
                    1.0 / (1.0 + math.exp(min(30.0, new_spent - float(robot["max_time"]))))
                )
            else:
                try:
                    r_path = nx.dijkstra_path(
                        self.node2vec.G, cand_node, goal_node, weight=_belief_weight
                    )
                    mu_rem = sum(
                        float(self.mean_edge_weights[(r_path[k], r_path[k + 1])][0].item())
                        for k in range(len(r_path) - 1)
                    )
                    var_rem = sum(
                        float(self.mean_edge_weights[(r_path[k], r_path[k + 1])][1].item()) ** 2
                        for k in range(len(r_path) - 1)
                    )
                    rem_t = float(robot["max_time"]) - new_spent
                    z = (rem_t - mu_rem) / math.sqrt(var_rem + 1e-8)
                    own_prob = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
                except nx.NetworkXNoPath:
                    own_prob = 0.0

            total_score = float(robot["importance"]) * own_prob + peer_prob_sum + 0.05 * entropy_bonus
            scores.append(total_score)

        best_pos = int(np.argmax(scores))
        return next_nodes[best_pos], next_nodes

    def step_gp_episode(
        self,
        model: GAT,
        criterion: nn.Module,
        teacher_forcing_prob: float = 0.0,
        replay_buffer: Optional[deque] = None,
    ) -> Tuple[bool, float, bool, float, int, int, int, int]:
        """
        Executes one multi-agent DAgger rollout step: collects expert-labeled transitions
        into `replay_buffer`, tracks rollout CE loss, GAT expert-match accuracy, and
        provisionally pruned edges, and selects either `_fast_expert_action` (with
        probability `teacher_forcing_prob`) or the GAT's deterministic argmax otherwise.
        Returns `(done, step_loss, ep_joint_success, step_delta_entropy,
                  step_decisions, step_matches, step_pruned_sum, step_pruned_calls)`.
        """
        done = False
        ep_success = False
        step_loss = 0.0
        step_delta_h = 0.0
        step_decisions = 0
        step_matches = 0
        step_pruned_sum = 0
        step_pruned_calls = 0

        model.eval()
        for robot in self.robots:
            if int(robot["current_node"]) == int(robot["goal_node"]):
                continue

            optimal_next_node, next_nodes = self._fast_expert_action(robot)
            curr_node = int(robot["current_node"])
            from_idx = self.node_mapping[curr_node]

            if len(next_nodes) == 0:
                done = True
                break

            self.update_node_features(
                int(robot["robot_num"]), curr_node, int(robot["goal_node"])
            )

            if len(next_nodes) == 1:
                next_node_idx = int(next_nodes[0].item())
                next_node = self.idx_to_node[next_node_idx]
            else:
                # Pass currently believed-traversable subgraph into GAT (with provisional
                # pruning of high-risk unobserved edges when predictor != None)
                edge_index, pruned_cnt = self._build_gat_edge_index()
                step_pruned_sum += pruned_cnt
                step_pruned_calls += 1
                current_node_indices = torch.tensor(
                    [from_idx], dtype=torch.long, device=self.device
                )

                opt_pos_tensor = (next_nodes == optimal_next_node).nonzero(as_tuple=True)[0]
                opt_pos = int(opt_pos_tensor[0].item())

                if replay_buffer is not None:
                    replay_buffer.append((
                        self.node_features.detach().cpu().clone(),
                        edge_index.detach().cpu().clone(),
                        int(from_idx),
                        next_nodes.detach().cpu().clone(),
                        opt_pos,
                    ))

                with torch.no_grad():
                    output = model(self.node_features, edge_index, current_node_indices)
                    selected_values = output[next_nodes]
                    q_values_flattened = selected_values.view(1, -1)
                    target_idx = torch.tensor([opt_pos], dtype=torch.long, device=self.device)
                    loss_val = float(criterion(q_values_flattened, target_idx).item())
                    step_loss += loss_val
                    step_decisions += 1

                    gat_best_pos = int(torch.argmax(selected_values.view(-1)).item())
                    if gat_best_pos == opt_pos:
                        step_matches += 1

                    if random.random() < teacher_forcing_prob:
                        next_node_idx = int(optimal_next_node.item())
                    else:
                        next_node_idx = int(next_nodes[gat_best_pos].item())
                    next_node = self.idx_to_node[next_node_idx]

            t_cost = self.sample_edge_cost(curr_node, next_node)
            robot["time_spent"] = robot["time_spent"] + t_cost

            # Allow up to 1.6x max_time during training so the online expert teaches GAT
            # complete detour trajectories to goal_node while still scoring SOTA at <= max_time
            if float(robot["time_spent"].item()) > 1.6 * float(robot["max_time"]):
                done = True
                break

            robot["current_node"] = next_node
            delta_h, _ = self.reveal_incident_edges(next_node)
            step_delta_h += delta_h
            self.visited_nodes.add(next_node)

        if all(int(r["current_node"]) == int(r["goal_node"]) for r in self.robots):
            ep_success = True
            done = True
        elif any(float(r["time_spent"].item()) > 1.6 * float(r["max_time"]) for r in self.robots):
            done = True

        return (
            done,
            step_loss,
            ep_success,
            step_delta_h,
            step_decisions,
            step_matches,
            step_pruned_sum,
            step_pruned_calls,
        )


def train_marvel_on_pair(
    G_dir: nx.DiGraph,
    graph_csv_path: str,
    scen_bundle: Dict[str, Any],
    checkpoint_dir: str,
    num_episodes: int = 80,
    emb_size: int = 128,
    priority_weights: Tuple[float, float] = (0.7, 0.3),
    device: Optional[torch.device] = None,
    seed: int = 2026,
    predictor: Any = None,
    k_hop: int = 2,
    pred_block_threshold: float = 0.70,
) -> Dict[str, Any]:
    """
    Trains a standalone MARVEL GAT policy network (`K=2` agents) on a single
    `(network_name, disaster_type)` pair across training GP disaster realizations.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)

    network_name = scen_bundle["network_name"]
    topology_group = scen_bundle["topology_group"]
    disaster_type = scen_bundle["disaster_type"]
    od_pairs = scen_bundle["marvel_od_pairs"]
    let_costs = [float(c) for c in scen_bundle["let_costs"]]
    budget_factors = [float(b) for b in scen_bundle["budget_factors"]]
    sec_factor = float(scen_bundle["marvel_secondary_budget_factor"])
    prior_prob = float(scen_bundle["static_prior_prob"])
    train_reals = scen_bundle["train_realizations"]

    lam1, lam2 = float(priority_weights[0]), float(priority_weights[1])
    lam_sum = max(1e-8, lam1 + lam2)
    lam1, lam2 = lam1 / lam_sum, lam2 / lam_sum

    os.makedirs(checkpoint_dir, exist_ok=True)
    ckpt_path = os.path.join(checkpoint_dir, f"marvel_{network_name}__{disaster_type}.pth")

    robots = [
        {
            "robot_num": 1,
            "importance": lam1,
            "max_time": 1.0 * let_costs[0],
            "time_spent": 0.0,
            "start_node": int(od_pairs[0][0]),
            "goal_node": int(od_pairs[0][1]),
            "current_node": int(od_pairs[0][0]),
            "next_node": None,
        },
        {
            "robot_num": 2,
            "importance": lam2,
            "max_time": sec_factor * let_costs[1],
            "time_spent": 0.0,
            "start_node": int(od_pairs[1][0]),
            "goal_node": int(od_pairs[1][1]),
            "current_node": int(od_pairs[1][0]),
            "next_node": None,
        },
    ]

    # Ensure `(emb_size + 40)` is divisible by `heads=6` as required by MARVEL's `GATConv`
    # Note: in `GAT_zzt_725.py`, `emb_size=128` -> `in_channels=168`, `168 / 6 = 28` exact!
    if (emb_size + 40) % 6 != 0:
        emb_size = int(math.ceil((emb_size + 40) / 6.0) * 6 - 40)

    env = GPDisasterMarvelEnv(
        graph_csv_path=graph_csv_path,
        G_dir=G_dir,
        model_path=ckpt_path,
        emb_size=emb_size,
        robots=robots,
        device=device,
        static_prior_prob=prior_prob,
        predictor=predictor,
        k_hop=k_hop,
        disaster_type=disaster_type,
        pred_block_threshold=pred_block_threshold,
    )

    in_channels = emb_size + 40
    hidden_channels = 2 * in_channels
    learning_rate = 1e-3

    # Instantiate unmodified GAT from `marvel_modernized/MARVEL/GAT_zzt_725.py`
    model = GAT(
        data_name=network_name,
        learning_rate=learning_rate,
        in_channels=in_channels,
        hidden_channels=hidden_channels,
        out_channels=1,
        heads=6,
        use_wandb=False,
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.99)
    criterion = nn.CrossEntropyLoss().to(device)

    replay_buffer: deque = deque(maxlen=2000)
    num_grad_steps_per_ep = 6
    batch_size = 32
    decay_eps = max(1, int(0.7 * num_episodes))

    max_ep_steps = max(45, min(200, G_dir.number_of_nodes() * 2))
    training_curve: List[Dict[str, Any]] = []
    recent_team_sota: List[float] = []
    cum_weighted_sota = 0.0
    best_window_sota = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    t_start = time.perf_counter()

    for ep in range(num_episodes):
        ep_t0 = time.perf_counter()
        tr_real = train_reals[ep % len(train_reals)]
        if predictor is not None and getattr(predictor, "name", None) == "gp_oracle":
            gp_map = reconstruct_realization_gp_probs(
                G_dir=G_dir,
                disaster_type=disaster_type,
                od_pairs=od_pairs,
                realization=tr_real,
            )
            predictor.set_oracle_gp_probs(
                gp_map, realization_id=f"{network_name}_{disaster_type}_train_{tr_real['seed']}"
            )
        tf = budget_factors[ep % len(budget_factors)]
        env.robots[0]["max_time"] = tf * let_costs[0]
        env.robots[1]["max_time"] = sec_factor * let_costs[1]

        # DAgger scheduled teacher-forcing probability: linear decay 1.0 -> 0.1 over first 70%
        if ep < decay_eps:
            beta = 1.0 - 0.9 * (ep / float(decay_eps))
        else:
            beta = 0.1

        h_start, _ = env.set_disaster_realization(
            tr_real["blocked_edges"], emb_size=emb_size, model_path=ckpt_path
        )

        done = False
        ep_loss = 0.0
        ep_delta_h = 0.0
        ep_decisions = 0
        ep_matches = 0
        ep_pruned_sum = 0
        ep_pruned_calls = 0
        steps = 0

        while not done and steps < max_ep_steps:
            done, s_loss, _, s_dh, s_dec, s_match, s_pruned_sum, s_pruned_calls = env.step_gp_episode(
                model=model,
                criterion=criterion,
                teacher_forcing_prob=beta,
                replay_buffer=replay_buffer,
            )
            ep_loss += s_loss
            ep_delta_h += s_dh
            ep_decisions += s_dec
            ep_matches += s_match
            ep_pruned_sum += s_pruned_sum
            ep_pruned_calls += s_pruned_calls
            steps += 1

        # End-of-episode mini-batch CE updates from rolling replay buffer
        if len(replay_buffer) > 0:
            model.train()
            buf_list = list(replay_buffer)
            eff_bs = min(batch_size, len(buf_list))
            for _ in range(num_grad_steps_per_ep):
                batch = random.sample(buf_list, eff_bs)
                optimizer.zero_grad()
                batch_loss = torch.tensor(0.0, device=device)
                for x_b, ei_b, from_idx_b, nn_b, opt_pos_b in batch:
                    x_dev = x_b.to(device)
                    ei_dev = ei_b.to(device)
                    nn_dev = nn_b.to(device)
                    c_idx = torch.tensor([from_idx_b], dtype=torch.long, device=device)
                    out = model(x_dev, ei_dev, c_idx)
                    logits = out[nn_dev].view(1, -1)
                    tgt = torch.tensor([opt_pos_b], dtype=torch.long, device=device)
                    batch_loss = batch_loss + criterion(logits, tgt)
                (batch_loss / float(eff_bs)).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

        scheduler.step()

        mean_step_ce = ep_loss / float(max(1, ep_decisions))
        expert_match_acc = ep_matches / float(max(1, ep_decisions))
        ep_avg_pruned = ep_pruned_sum / float(max(1, ep_pruned_calls))

        p1_succ = float(
            int(env.robots[0]["current_node"]) == int(env.robots[0]["goal_node"])
            and float(env.robots[0]["time_spent"].item()) <= float(env.robots[0]["max_time"])
        )
        p2_succ = float(
            int(env.robots[1]["current_node"]) == int(env.robots[1]["goal_node"])
            and float(env.robots[1]["time_spent"].item()) <= float(env.robots[1]["max_time"])
        )
        weighted_sota = lam1 * p1_succ + lam2 * p2_succ
        cum_weighted_sota += weighted_sota
        recent_team_sota.append(weighted_sota)
        if len(recent_team_sota) > 20:
            recent_team_sota.pop(0)
        window_sota = float(np.mean(recent_team_sota))

        warmup_ep = min(num_episodes - 1, decay_eps)
        if ep >= warmup_ep and window_sota >= best_window_sota:
            best_window_sota = window_sota
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        training_curve.append({
            "predictor": getattr(predictor, "name", "none") if predictor is not None else "none",
            "algorithm": "MARVEL",
            "network_name": network_name,
            "topology_group": topology_group,
            "disaster_type": disaster_type,
            "episode": ep + 1,
            "budget_factor_train": tf,
            "episode_weighted_sota": round(weighted_sota, 4),
            "agent1_sota": p1_succ,
            "agent2_sota": p2_succ,
            "window_sota_rate": round(window_sota, 4),
            "cumulative_sota_rate": round(cum_weighted_sota / float(ep + 1), 4),
            "total_loss": round(ep_loss, 5),
            "mean_step_ce": round(mean_step_ce, 5),
            "expert_match_acc": round(expert_match_acc, 4),
            "avg_pruned_edges": round(ep_avg_pruned, 3),
            "entropy_start": round(h_start, 4),
            "delta_entropy": round(ep_delta_h, 4),
            "steps": steps,
            "episode_wall_time_ms": round((time.perf_counter() - ep_t0) * 1000.0, 3),
        })

    train_wall_sec = time.perf_counter() - t_start
    model.load_state_dict(best_state)
    torch.save(model.state_dict(), ckpt_path)

    return {
        "model": model,
        "env": env,
        "emb_size": emb_size,
        "priority_weights": (lam1, lam2),
        "checkpoint_path": ckpt_path,
        "train_wall_time_sec": float(train_wall_sec),
        "training_curve": training_curve,
    }


def load_marvel_checkpoint_for_eval(
    G_dir: nx.DiGraph,
    graph_csv_path: str,
    scen_bundle: Dict[str, Any],
    checkpoint_dir: str,
    emb_size: int = 128,
    priority_weights: Tuple[float, float] = (0.7, 0.3),
    device: Optional[torch.device] = None,
    predictor: Any = None,
    k_hop: int = 2,
    pred_block_threshold: float = 0.70,
) -> Dict[str, Any]:
    """
    Reconstructs `GPDisasterMarvelEnv` and loads a saved MARVEL `GAT` checkpoint from
    `checkpoint_dir` for `--mode eval`.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    network_name = scen_bundle["network_name"]
    disaster_type = scen_bundle["disaster_type"]
    od_pairs = scen_bundle["marvel_od_pairs"]
    let_costs = [float(c) for c in scen_bundle["let_costs"]]
    sec_factor = float(scen_bundle["marvel_secondary_budget_factor"])
    prior_prob = float(scen_bundle["static_prior_prob"])

    lam1, lam2 = float(priority_weights[0]), float(priority_weights[1])
    lam_sum = max(1e-8, lam1 + lam2)
    lam1, lam2 = lam1 / lam_sum, lam2 / lam_sum

    if (emb_size + 40) % 6 != 0:
        emb_size = int(math.ceil((emb_size + 40) / 6.0) * 6 - 40)

    ckpt_path = os.path.join(checkpoint_dir, f"marvel_{network_name}__{disaster_type}.pth")
    robots = [
        {
            "robot_num": 1,
            "importance": lam1,
            "max_time": 1.0 * let_costs[0],
            "time_spent": 0.0,
            "start_node": int(od_pairs[0][0]),
            "goal_node": int(od_pairs[0][1]),
            "current_node": int(od_pairs[0][0]),
            "next_node": None,
        },
        {
            "robot_num": 2,
            "importance": lam2,
            "max_time": sec_factor * let_costs[1],
            "time_spent": 0.0,
            "start_node": int(od_pairs[1][0]),
            "goal_node": int(od_pairs[1][1]),
            "current_node": int(od_pairs[1][0]),
            "next_node": None,
        },
    ]

    env = GPDisasterMarvelEnv(
        graph_csv_path=graph_csv_path,
        G_dir=G_dir,
        model_path=ckpt_path,
        emb_size=emb_size,
        robots=robots,
        device=device,
        static_prior_prob=prior_prob,
        predictor=predictor,
        k_hop=k_hop,
        disaster_type=disaster_type,
        pred_block_threshold=pred_block_threshold,
    )

    in_channels = emb_size + 40
    hidden_channels = 2 * in_channels
    model = GAT(
        data_name=network_name,
        learning_rate=1e-3,
        in_channels=in_channels,
        hidden_channels=hidden_channels,
        out_channels=1,
        heads=6,
        use_wandb=False,
    ).to(device)

    if os.path.exists(ckpt_path):
        state_dict = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(state_dict)
    model.eval()

    return {
        "model": model,
        "env": env,
        "emb_size": emb_size,
        "priority_weights": (lam1, lam2),
        "checkpoint_path": ckpt_path,
        "train_wall_time_sec": 0.0,
        "training_curve": [],
    }


def _rollout_marvel_test_instance(
    env: GPDisasterMarvelEnv,
    model: GAT,
    emb_size: int,
    blocked_edges: List[List[int]],
    edge_times: Dict[Tuple[int, int], float],
    budget_T1: float,
    budget_T2: float,
    lam1: float,
    lam2: float,
) -> Dict[str, Any]:
    """
    Executes a synchronous K=2 MARVEL evaluation rollout on a frozen held-out test
    realization using greedy GAT logit selection (`argmax` over revealed open edges,
    matching `marvel_modernized/MARVEL/test.py` lines 113-119, with non-dead-end
    reverse-edge cycle prevention on bidirectional road segments).
    """
    model.eval()
    env.robots[0]["max_time"] = float(budget_T1)
    env.robots[1]["max_time"] = float(budget_T2)

    h_start, _ = env.set_disaster_realization(blocked_edges, emb_size=emb_size)

    prev_node: Dict[int, Optional[int]] = {1: None, 2: None}
    edge_visits: Dict[int, Dict[Tuple[int, int], int]] = {1: {}, 2: {}}
    time_spent = {1: 0.0, 2: 0.0}
    steps_per_agent = {1: 0, 2: 0}

    max_steps = max(60, min(300, env.num_nodes * 2))
    step_count = 0
    decision_time_ns = 0
    pruned_edges_sum = 0
    pruned_edges_calls = 0

    while (
        not all(int(r["current_node"]) == int(r["goal_node"]) for r in env.robots)
        and step_count < max_steps
    ):
        progressed = False
        for robot in env.robots:
            r_num = int(robot["robot_num"])
            curr_node = int(robot["current_node"])
            goal_node = int(robot["goal_node"])
            if curr_node == goal_node:
                continue

            curr_idx = env.node_mapping[curr_node]
            next_nodes = env._select_candidate_next_nodes(curr_idx)

            if len(next_nodes) == 0:
                continue

            t_dec0 = time.perf_counter_ns()
            if len(next_nodes) == 1:
                chosen_idx = int(next_nodes[0].item())
                next_node = env.idx_to_node[chosen_idx]
            else:
                env.update_node_features(r_num, curr_node, goal_node)
                edge_index, pruned_cnt = env._build_gat_edge_index()
                pruned_edges_sum += pruned_cnt
                pruned_edges_calls += 1
                current_node_indices = torch.tensor(
                    [curr_idx], dtype=torch.long, device=env.device
                )
                with torch.no_grad():
                    output = model(env.node_features, edge_index, current_node_indices)

                # Multi-node cycle prevention: restrict to minimum edge-visit candidates
                # (excluding immediate U-turn when another min-visit candidate exists),
                # then select GAT argmax within that subset.
                cand_indices = [int(x.item()) for x in next_nodes]
                r_visits = edge_visits[r_num]
                min_visits = min(r_visits.get((curr_idx, ci), 0) for ci in cand_indices)
                min_cands = [
                    ci for ci in cand_indices
                    if r_visits.get((curr_idx, ci), 0) == min_visits
                ]
                if len(min_cands) > 1:
                    non_uturn = [
                        ci for ci in min_cands
                        if env.idx_to_node[ci] != prev_node[r_num]
                    ]
                    active_cands = non_uturn if non_uturn else min_cands
                else:
                    active_cands = min_cands
                cand_tensor = torch.tensor(active_cands, dtype=torch.long, device=env.device)
                cand_scores = output[cand_tensor]
                best_pos = int(torch.argmax(cand_scores).item())
                chosen_idx = active_cands[best_pos]
                next_node = env.idx_to_node[chosen_idx]
            decision_time_ns += time.perf_counter_ns() - t_dec0

            step_cost = float(edge_times[(curr_node, next_node)])
            time_spent[r_num] += step_cost
            robot["time_spent"] = torch.tensor(
                time_spent[r_num], dtype=torch.float32, device=env.device
            )
            edge_visits[r_num][(curr_idx, chosen_idx)] = (
                edge_visits[r_num].get((curr_idx, chosen_idx), 0) + 1
            )
            prev_node[r_num] = curr_node
            robot["current_node"] = next_node
            steps_per_agent[r_num] += 1
            progressed = True

            env.reveal_incident_edges(next_node)
            env.visited_nodes.add(next_node)

        step_count += 1
        if not progressed:
            break

    if env.predictor is not None:
        h_end = env._compute_current_entropy()
    else:
        unobs_end = env.total_directed_edges - len(env.observed_directed_edges)
        h_end = compute_graph_entropy(unobs_end, env.static_prior_prob)
    delta_h = max(0.0, h_start - h_end)

    r1_goal = int(int(env.robots[0]["current_node"]) == int(env.robots[0]["goal_node"]))
    r2_goal = int(int(env.robots[1]["current_node"]) == int(env.robots[1]["goal_node"]))
    t1 = time_spent[1] if r1_goal else max(time_spent[1], 3.0 * budget_T1)
    t2 = time_spent[2] if r2_goal else max(time_spent[2], 3.0 * budget_T2)

    p1_sota = int(r1_goal == 1 and t1 <= budget_T1)
    p2_sota = int(r2_goal == 1 and t2 <= budget_T2)
    team_weighted_sota = float(lam1 * p1_sota + lam2 * p2_sota)
    joint_goal = int(r1_goal == 1 and r2_goal == 1)
    total_decisions = max(1, steps_per_agent[1] + steps_per_agent[2])

    return {
        "agent1_goal_reached": r1_goal,
        "agent2_goal_reached": r2_goal,
        "joint_goal_reached": joint_goal,
        "agent1_sota": p1_sota,
        "agent2_sota": p2_sota,
        "team_weighted_sota": team_weighted_sota,
        "team_joint_sota": int(p1_sota == 1 and p2_sota == 1),
        "agent1_travel_time": float(t1),
        "agent2_travel_time": float(t2),
        "agent1_remaining_budget": float(budget_T1 - t1),
        "fleet_travel_cost": float(t1 + t2),
        "team_makespan": float(max(t1, t2)),
        "entropy_start": float(h_start),
        "entropy_end": float(h_end),
        "delta_entropy": float(delta_h),
        "steps_rounds": int(step_count),
        "total_agent_steps": int(steps_per_agent[1] + steps_per_agent[2]),
        "agent1_steps": int(steps_per_agent[1]),
        "decision_latency_ms": float(decision_time_ns / 1e6),
        "latency_per_step_ms": float((decision_time_ns / 1e6) / total_decisions),
        "avg_pruned_edges": float(pruned_edges_sum / max(1, pruned_edges_calls)),
    }


def evaluate_marvel_on_pair(
    G_dir: nx.DiGraph,
    scen_bundle: Dict[str, Any],
    marvel_artifact: Dict[str, Any],
    eval_rollouts: int = 20,
) -> List[Dict[str, Any]]:
    """
    Evaluates a frozen trained MARVEL GAT model (`K=2`) across all held-out unseen
    GP disaster realizations and budget schedules `T_1 in {0.95, 1.0, 1.05} * t_LET_1`
    (with secondary exploratory agent budget `T_2 = 1.2 * t_LET_2`).
    """
    network_name = scen_bundle["network_name"]
    topology_group = scen_bundle["topology_group"]
    disaster_type = scen_bundle["disaster_type"]
    od_pairs = scen_bundle["marvel_od_pairs"]
    let_costs = [float(c) for c in scen_bundle["let_costs"]]
    budget_factors = [float(b) for b in scen_bundle["budget_factors"]]
    sec_factor = float(scen_bundle["marvel_secondary_budget_factor"])

    env: GPDisasterMarvelEnv = marvel_artifact["env"]
    model: GAT = marvel_artifact["model"]
    emb_size: int = int(marvel_artifact["emb_size"])
    lam1, lam2 = marvel_artifact["priority_weights"]
    train_wall_sec = float(marvel_artifact["train_wall_time_sec"])

    o1, d1 = int(od_pairs[0][0]), int(od_pairs[0][1])
    o2, d2 = int(od_pairs[1][0]), int(od_pairs[1][1])
    budget_T2 = sec_factor * let_costs[1]

    rollout_rows: List[Dict[str, Any]] = []

    for inst in scen_bundle["test_instances"]:
        inst_id = inst["instance_id"]
        inst_seed = int(inst["seed"])
        if env.predictor is not None and getattr(env.predictor, "name", None) == "gp_oracle":
            gp_map = reconstruct_realization_gp_probs(
                G_dir=G_dir,
                disaster_type=disaster_type,
                od_pairs=od_pairs,
                realization=inst,
            )
            env.predictor.set_oracle_gp_probs(
                gp_map, realization_id=inst_id
            )
        rollout_base_seed = int(inst["rollout_base_seed"])
        blocked_set = {(int(u), int(v)) for u, v in inst["blocked_edges"]}
        rollout_edge_times = [
            sample_truncated_edge_times(G_dir, rollout_base_seed + r_idx)
            for r_idx in range(eval_rollouts)
        ]
        rollout_ora_c1 = [
            compute_rollout_oracle_cost(G_dir, blocked_set, rollout_edge_times[r_idx], o1, d1)[1]
            for r_idx in range(eval_rollouts)
        ]
        rollout_ora_c2 = [
            compute_rollout_oracle_cost(G_dir, blocked_set, rollout_edge_times[r_idx], o2, d2)[1]
            for r_idx in range(eval_rollouts)
        ]

        # Notice: Under deterministic greedy GAT argmax on a given (instance, rollout_idx),
        # physical trajectory depends on edge_times & revealed blockages; evaluate per budget T_1
        for bf in budget_factors:
            budget_T1 = bf * let_costs[0]
            for r_idx in range(eval_rollouts):
                res = _rollout_marvel_test_instance(
                    env=env,
                    model=model,
                    emb_size=emb_size,
                    blocked_edges=inst["blocked_edges"],
                    edge_times=rollout_edge_times[r_idx],
                    budget_T1=budget_T1,
                    budget_T2=budget_T2,
                    lam1=lam1,
                    lam2=lam2,
                )
                ora_c1 = rollout_ora_c1[r_idx]
                ora_c2 = rollout_ora_c2[r_idx]
                comp_ratio_agent1 = max(1.0, float(res["agent1_travel_time"] / ora_c1))
                comp_ratio_fleet = max(1.0, float(res["fleet_travel_cost"] / (ora_c1 + ora_c2)))

                rollout_rows.append({
                    "predictor": getattr(env.predictor, "name", "none") if env.predictor is not None else "none",
                    "algorithm": "MARVEL",
                    "algorithm_family": "DRL_MultiAgent",
                    "network_name": network_name,
                    "topology_group": topology_group,
                    "is_canonical": bool(scen_bundle["is_canonical"]),
                    "disaster_type": disaster_type,
                    "instance_id": inst_id,
                    "instance_seed": inst_seed,
                    "rollout_idx": r_idx,
                    "od_primary": f"{o1}->{d1}",
                    "od_secondary": f"{o2}->{d2}",
                    "budget_factor": bf,
                    "budget_T": round(budget_T1, 5),
                    "let_cost": round(let_costs[0], 5),
                    "oracle_cost": round(ora_c1, 5),
                    # Overlapping primary metrics (Team weighted SOTA + primary corridor cost/CR)
                    "sota_success": round(res["team_weighted_sota"], 5),
                    "goal_reached": res["joint_goal_reached"],
                    "travel_time": round(res["agent1_travel_time"], 5),
                    "remaining_budget": round(res["agent1_remaining_budget"], 5),
                    "competitive_ratio": round(comp_ratio_agent1, 5),
                    "fleet_competitive_ratio": round(comp_ratio_fleet, 5),
                    "steps": res["steps_rounds"],
                    "decision_latency_ms": round(res["decision_latency_ms"], 4),
                    "latency_per_step_ms": round(res["latency_per_step_ms"], 5),
                    "train_wall_time_sec": round(train_wall_sec, 4),
                    # Full K=2 MARVEL-specific metrics
                    "team_weighted_sota": round(res["team_weighted_sota"], 5),
                    "team_joint_sota": res["team_joint_sota"],
                    "agent1_sota": float(res["agent1_sota"]),
                    "agent2_sota": float(res["agent2_sota"]),
                    "agent1_goal_reached": res["agent1_goal_reached"],
                    "agent2_goal_reached": res["agent2_goal_reached"],
                    "agent1_travel_time": round(res["agent1_travel_time"], 5),
                    "agent2_travel_time": round(res["agent2_travel_time"], 5),
                    "fleet_travel_cost": round(res["fleet_travel_cost"], 5),
                    "team_makespan": round(res["team_makespan"], 5),
                    "entropy_start": round(res["entropy_start"], 5),
                    "entropy_end": round(res["entropy_end"], 5),
                    "delta_entropy": round(res["delta_entropy"], 5),
                    "avg_pruned_edges": round(res["avg_pruned_edges"], 3),
                })

    return rollout_rows
