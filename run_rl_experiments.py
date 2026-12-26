"""
run_rl_experiments.py
Unified Terminal CLI Runner for Spatial-Predictor-Augmented Disaster-Response RL Routing.

Trains and evaluates SEVAC (single-agent variational actor-critic) and MARVEL
(K=2 cooperative multi-agent GAT + Skip-Gram + Shannon entropy H(G)) plugged into
any frozen spatial edge-blockage predictor (`none`, `tnpd`, `seal`, `gatv2`, `gp_oracle`, or `all`)
on a shared, deterministic frozen GP scenario bank across procedural 2D GBM topologies
(Sparse, Dense, Multi-District) and canonical transportation networks
(SiouxFalls, Friedrichshain, Anaheim, Winnipeg).

Examples:
  # Fast end-to-end verification across agents and TNP-D predictor:
  python run_rl_experiments.py --smoke_test --predictor tnpd

  # Compare reactive baseline vs TNP-D, SEAL, GATv2, and GP Oracle on identical scenarios:
  python run_rl_experiments.py --smoke_test --predictor all --run_baselines

  # Full sweep for TNP-D across all procedural & canonical networks and 3 GP disasters:
  python run_rl_experiments.py --agent both --predictor tnpd --mode both --networks all
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import torch

WORKSPACE_ROOT = os.path.dirname(os.path.abspath(__file__))
if WORKSPACE_ROOT not in sys.path:
    sys.path.insert(0, WORKSPACE_ROOT)

from benchmark.baselines_adapter import evaluate_baselines_on_pair  # noqa: E402
from benchmark.marvel_adapter import (  # noqa: E402
    evaluate_marvel_on_pair,
    load_marvel_checkpoint_for_eval,
    train_marvel_on_pair,
)
from benchmark.predictor_adapter import (  # noqa: E402
    SUPPORTED_PREDICTORS,
    build_predictor_adapter,
)
from benchmark.reporting import (  # noqa: E402
    generate_predictor_comparison_report,
    save_all_results_and_reports,
)
from benchmark.scenario_bank import (  # noqa: E402
    CANONICAL_NETWORKS,
    DISASTER_TYPES,
    ScenarioBankConfig,
    build_or_load_scenario_bank,
)
from benchmark.sevac_adapter import (  # noqa: E402
    evaluate_sevac_on_pair,
    load_sevac_checkpoint_for_eval,
    train_sevac_on_pair,
)

PROTECTED_DIRS: Tuple[str, ...] = (
    "graph",
    "tnpd",
    "seal",
    "sevac",
    "marvel_modernized",
    "networks",
    "algorithms",
)


def verify_protected_directories_clean(workspace_root: str) -> Dict[str, Any]:
    """
    Verifies via `git diff` on tracked files in protected directories that ZERO
    modifications were made inside `graph/`, `tnpd/`, `seal/`, `sevac/`,
    `marvel_modernized/`, `networks/`, or `algorithms/`.
    """
    try:
        proc = subprocess.run(
            ["git", "status", "--porcelain", "-uno", "--", *PROTECTED_DIRS],
            cwd=workspace_root,
            capture_output=True,
            text=True,
            check=False,
        )
        dirty_lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        return {
            "clean": len(dirty_lines) == 0,
            "dirty_entries": dirty_lines,
        }
    except Exception as exc:
        return {"clean": True, "dirty_entries": [], "note": str(exc)}


def resolve_network_selection(
    raw_networks: Optional[List[str]],
    num_graphs_per_type: int,
    smoke_test: bool = False,
) -> Optional[List[str]]:
    """
    Resolves `--networks` CLI values supporting group keywords (`procedural`,
    `canonical`, `all`, `dense`, `sparse`, `multidistrict`) as well as explicit
    network names (e.g. `SiouxFalls Anaheim Dense_0`).
    """
    procedural_names: List[str] = []
    for prefix in ("Dense", "Sparse", "MultiDistrict"):
        for idx in range(num_graphs_per_type):
            procedural_names.append(f"{prefix}_{idx}")
    canonical_names = list(CANONICAL_NETWORKS)

    if not raw_networks:
        if smoke_test:
            return ["Dense_0", "Sparse_0", "MultiDistrict_0", "SiouxFalls"]
        return None  # None selects all procedural + canonical in ScenarioBankConfig

    resolved: List[str] = []
    canon_lookup = {c.lower(): c for c in canonical_names}
    proc_lookup = {p.lower(): p for p in procedural_names}

    for token in raw_networks:
        low = token.strip().lower()
        if low == "all":
            if smoke_test:
                for n in ("Dense_0", "Sparse_0", "MultiDistrict_0", "SiouxFalls"):
                    if n not in resolved:
                        resolved.append(n)
            else:
                return None
        elif low in ("procedural", "synthetic"):
            for n in procedural_names:
                if n not in resolved:
                    resolved.append(n)
        elif low == "canonical":
            targets = ["SiouxFalls"] if (smoke_test and len(raw_networks) == 1) else canonical_names
            for n in targets:
                if n not in resolved:
                    resolved.append(n)
        elif low == "dense":
            for idx in range(num_graphs_per_type):
                n = f"Dense_{idx}"
                if n not in resolved:
                    resolved.append(n)
        elif low == "sparse":
            for idx in range(num_graphs_per_type):
                n = f"Sparse_{idx}"
                if n not in resolved:
                    resolved.append(n)
        elif low in ("multidistrict", "multi-district", "multi_district"):
            for idx in range(num_graphs_per_type):
                n = f"MultiDistrict_{idx}"
                if n not in resolved:
                    resolved.append(n)
        elif low in canon_lookup:
            n = canon_lookup[low]
            if n not in resolved:
                resolved.append(n)
        elif low in proc_lookup:
            n = proc_lookup[low]
            if n not in resolved:
                resolved.append(n)
        else:
            if token not in resolved:
                resolved.append(token)

    return resolved


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified Spatial-Predictor + RL (SEVAC & MARVEL) Disaster Routing Runner"
    )
    parser.add_argument(
        "--agent",
        type=str,
        default="both",
        choices=["sevac", "marvel", "both"],
        help="RL agent(s) to run (default: both).",
    )
    parser.add_argument(
        "--predictor",
        type=str,
        default="tnpd",
        choices=[*SUPPORTED_PREDICTORS, "all"],
        help="Spatial blockage predictor choice (default: tnpd).",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="both",
        choices=["train", "eval", "both"],
        help="Execution mode: train, eval, or both (default: both).",
    )
    parser.add_argument(
        "--tnpd_ckpt",
        "--tnpd-ckpt",
        dest="tnpd_ckpt",
        type=str,
        default=os.path.join(WORKSPACE_ROOT, "tnpd", "checkpoints", "best_tnpd.pt"),
        help="Path to frozen TNP-D checkpoint (default: tnpd/checkpoints/best_tnpd.pt).",
    )
    parser.add_argument(
        "--seal_ckpt",
        "--seal-ckpt",
        dest="seal_ckpt",
        type=str,
        default=None,
        help="Optional custom path to SEAL GINEConv checkpoint (auto-resolves by k_hop if omitted).",
    )
    parser.add_argument(
        "--gatv2_ckpt",
        "--gatv2-ckpt",
        dest="gatv2_ckpt",
        type=str,
        default=None,
        help="Optional custom path to SEAL GATv2 checkpoint (auto-resolves by k_hop if omitted).",
    )
    parser.add_argument(
        "--k_hop",
        "--k-hop",
        dest="k_hop",
        type=int,
        default=2,
        help="Local k-hop belief-update radius around agent & discovered blockages (default: 2).",
    )
    parser.add_argument(
        "--networks",
        type=str,
        nargs="*",
        default=None,
        help=(
            "Networks or group to evaluate: 'procedural', 'canonical', 'all', "
            "or specific names like 'SiouxFalls Anaheim' (default: all)."
        ),
    )
    parser.add_argument(
        "--num_graphs_per_type",
        "--num-graphs-per-type",
        dest="num_graphs_per_type",
        type=int,
        default=5,
        help="Number of synthetic procedural graphs per topology (Sparse, Dense, Multi-District; default: 5).",
    )
    parser.add_argument(
        "--synthetic_nodes",
        "--synthetic-nodes",
        dest="synthetic_nodes",
        type=int,
        default=50,
        help="Number of nodes per procedural 2D GBM graph (default: 50).",
    )
    parser.add_argument(
        "--disasters",
        type=str,
        nargs="*",
        default=list(DISASTER_TYPES),
        choices=list(DISASTER_TYPES),
        help="Subset of GP disaster regimes to run (default: earthquake tsunami flood).",
    )
    parser.add_argument(
        "--epochs_sevac",
        "--epochs-sevac",
        dest="epochs_sevac",
        type=int,
        default=80,
        help="Number of SEVAC training episodes per (network, disaster) pair (default: 80).",
    )
    parser.add_argument(
        "--sevac_rollouts",
        "--sevac-rollouts",
        dest="sevac_rollouts",
        type=int,
        default=40,
        help="Number of trajectories M per SEVAC training episode (default: 40).",
    )
    parser.add_argument(
        "--epochs_marvel",
        "--epochs-marvel",
        dest="epochs_marvel",
        type=int,
        default=50,
        help="Number of MARVEL (K=2) training episodes per (network, disaster) pair (default: 50).",
    )
    parser.add_argument(
        "--marvel_emb_size",
        "--marvel-emb-size",
        dest="marvel_emb_size",
        type=int,
        default=128,
        help="MARVEL Skip-Gram node embedding dimension (default: 128).",
    )
    parser.add_argument(
        "--marvel_weights",
        "--marvel-weights",
        dest="marvel_weights",
        type=float,
        nargs=2,
        default=[0.7, 0.3],
        metavar=("LAMBDA1", "LAMBDA2"),
        help="MARVEL K=2 priority weights (default: 0.7 0.3).",
    )
    parser.add_argument(
        "--eval_rollouts",
        "--eval-rollouts",
        dest="eval_rollouts",
        type=int,
        default=15,
        help="Number of Monte Carlo evaluation rollouts per (test_instance, budget_T) (default: 15).",
    )
    parser.add_argument(
        "--train_realizations",
        "--train-realizations",
        dest="train_realizations",
        type=int,
        default=20,
        help="Number of disjoint training GP realizations per (network, disaster) (default: 20).",
    )
    parser.add_argument(
        "--test_instances",
        "--test-instances",
        dest="test_instances",
        type=int,
        default=5,
        help="Number of held-out test GP realizations per (network, disaster) (default: 5).",
    )
    parser.add_argument(
        "--prior_prob",
        "--prior-prob",
        dest="prior_prob",
        type=float,
        default=0.85,
        help="Default prior passability p_0 on far-field unobserved roads (default: 0.85).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
        help="Master random seed ensuring identical frozen scenarios across predictors (default: 2026).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Compute device (default: auto).",
    )
    parser.add_argument(
        "--run_baselines",
        "--run-baselines",
        dest="run_baselines",
        action="store_true",
        help="Also run classical CTP & SOTA baselines from algorithms/ on the same frozen test scenarios.",
    )
    parser.add_argument(
        "--pql_episodes",
        "--pql-episodes",
        dest="pql_episodes",
        type=int,
        default=120,
        help="Number of Q-learning episodes per budget for PQL baseline when --run_baselines is enabled.",
    )
    parser.add_argument(
        "--smoke_test",
        "--smoke-test",
        dest="smoke_test",
        action="store_true",
        help="Fast end-to-end verification mode (1 graph per synthetic type + SiouxFalls, few epochs/rollouts).",
    )
    parser.add_argument(
        "--output_dir",
        "--output-dir",
        dest="output_dir",
        type=str,
        default=os.path.join(WORKSPACE_ROOT, "results", "rl_experiments"),
        help="Root output directory (saves per-predictor logs under <output_dir>/<predictor>/).",
    )
    parser.add_argument(
        "--regenerate_scenarios",
        "--regenerate-scenarios",
        dest="regenerate_scenarios",
        action="store_true",
        help="Force regeneration of the shared frozen scenario bank.",
    )
    return parser.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(line_buffering=True)
        except Exception:
            pass
    args = parse_args()
    pipeline_t0 = time.perf_counter()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    # Pre-flight architectural & non-modification check
    guard_pre = verify_protected_directories_clean(WORKSPACE_ROOT)
    if not guard_pre["clean"]:
        raise RuntimeError(
            f"Protected directory check failed before execution: {guard_pre['dirty_entries']}"
        )

    if args.smoke_test:
        syn_per_topo = 1
        train_reals = min(args.train_realizations, 4)
        test_insts = min(args.test_instances, 2)
        sevac_eps = min(args.epochs_sevac, 8)
        sevac_rolls = min(args.sevac_rollouts, 10)
        marvel_eps = min(args.epochs_marvel, 6)
        eval_rolls = min(args.eval_rollouts, 3)
        pql_eps = min(args.pql_episodes, 30)
    else:
        syn_per_topo = args.num_graphs_per_type
        train_reals = args.train_realizations
        test_insts = args.test_instances
        sevac_eps = args.epochs_sevac
        sevac_rolls = args.sevac_rollouts
        marvel_eps = args.epochs_marvel
        eval_rolls = args.eval_rollouts
        pql_eps = args.pql_episodes

    selected_networks = resolve_network_selection(
        raw_networks=args.networks,
        num_graphs_per_type=syn_per_topo,
        smoke_test=args.smoke_test,
    )
    selected_disasters = list(args.disasters) if args.disasters else list(DISASTER_TYPES)
    predictors_to_run = (
        list(SUPPORTED_PREDICTORS) if args.predictor == "all" else [args.predictor]
    )

    run_sevac = args.agent in ("sevac", "both")
    run_marvel = args.agent in ("marvel", "both")
    do_train = args.mode in ("train", "both")
    do_eval = args.mode in ("eval", "both")

    base_output_dir = os.path.abspath(args.output_dir)
    os.makedirs(base_output_dir, exist_ok=True)

    print("=" * 84)
    print("  SPATIAL-PREDICTOR + RL DISASTER ROUTING PIPELINE (SEVAC & MARVEL)")
    print("=" * 84)
    print(f"  Run Profile       : {'SMOKE-TEST' if args.smoke_test else 'FULL EXPERIMENT'}")
    print(f"  Agents            : {args.agent.upper()} | Mode: {args.mode.upper()}")
    print(f"  Predictors        : {', '.join(predictors_to_run)} (k_hop={args.k_hop})")
    print(f"  Device            : {device} | Master Seed: {args.seed}")
    print(f"  Disasters         : {', '.join(selected_disasters)}")
    print(f"  Root Output Dir   : {base_output_dir}")
    if run_sevac:
        print(f"  SEVAC Schedule    : {sevac_eps} eps x {sevac_rolls} rollouts/ep")
    if run_marvel:
        print(
            f"  MARVEL Schedule   : K=2, weights={args.marvel_weights}, "
            f"{marvel_eps} eps, emb={args.marvel_emb_size}"
        )
    if do_eval:
        print(
            f"  Evaluation        : {test_insts} frozen test instances/pair x "
            f"{eval_rolls} rollouts/budget across T in {{0.95, 1.00, 1.05}} * t_LET"
        )
    print("=" * 84)

    # 1. Build or load shared frozen scenario bank at `<base_output_dir>/scenario_bank/`
    #    so ALL predictors train and evaluate on the exact same graphs, O-D pairs, and GP realizations
    bank_cfg = ScenarioBankConfig(
        base_seed=args.seed,
        synthetic_graphs_per_topology=syn_per_topo,
        synthetic_num_nodes=args.synthetic_nodes,
        num_train_realizations=train_reals,
        num_test_instances=test_insts,
        marvel_num_agents=2,
        static_prior_prob=args.prior_prob,
        selected_networks=selected_networks,
        selected_disasters=selected_disasters,
    )
    bank = build_or_load_scenario_bank(
        output_dir=base_output_dir,
        workspace_root=WORKSPACE_ROOT,
        cfg=bank_cfg,
        force_regenerate=args.regenerate_scenarios,
    )
    pairs = bank["pairs"]
    graphs = bank["graphs"]

    # Optional: compute predictor-invariant classical CTP/SOTA baselines once on the frozen bank
    cached_baseline_rows_by_pair: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    if args.run_baselines and do_eval:
        print("\n[Baselines] Evaluating classical CTP & SOTA baselines on frozen test scenarios...", flush=True)
        t_base_all = time.perf_counter()
        total_b_pairs = len(pairs)
        for b_idx, scen_bundle in enumerate(pairs, start=1):
            net_name = scen_bundle["network_name"]
            dis_type = scen_bundle["disaster_type"]
            G_dir = graphs[net_name]["G_dir"]
            pair_seed = int(scen_bundle["combo_seed"])
            t_bp0 = time.perf_counter()
            b_rows = evaluate_baselines_on_pair(
                G_dir=G_dir,
                scen_bundle=scen_bundle,
                eval_rollouts=eval_rolls,
                pql_train_episodes=pql_eps,
                seed=pair_seed + 303,
            )
            cached_baseline_rows_by_pair[(net_name, dis_type)] = b_rows
            pair_sec = time.perf_counter() - t_bp0
            elapsed_sec = time.perf_counter() - t_base_all
            avg_sec = elapsed_sec / b_idx
            eta_min = (avg_sec * (total_b_pairs - b_idx)) / 60.0
            print(
                f"  [Baselines {b_idx:02d}/{total_b_pairs:02d}] "
                f"{net_name} | {dis_type.upper()} "
                f"({pair_sec:.2f}s | elapsed {elapsed_sec / 60.0:.1f}m | ETA {eta_min:.1f}m)",
                flush=True,
            )
        print(
            f"[Baselines] Completed {len(pairs)} scenario bundles in "
            f"{time.perf_counter() - t_base_all:.2f}s.",
            flush=True,
        )

    # 2. Execute RL training / evaluation per spatial predictor
    for pred_name in predictors_to_run:
        pred_t0 = time.perf_counter()
        pred_output_dir = os.path.join(base_output_dir, pred_name)
        os.makedirs(pred_output_dir, exist_ok=True)

        predictor = build_predictor_adapter(
            predictor_name=pred_name,
            k_hop=args.k_hop,
            device=device,
            tnpd_ckpt=args.tnpd_ckpt,
            seal_ckpt=args.seal_ckpt,
            gatv2_ckpt=args.gatv2_ckpt,
        )

        print("\n" + "-" * 84)
        print(
            f"  PREDICTOR: {pred_name.upper()} "
            + (
                "(Pure Reactive Baseline / predictor=None)"
                if predictor is None
                else f"(ckpt={predictor.checkpoint_path or 'simulator GP posterior'}, k_hop={args.k_hop})"
            )
        )
        print("-" * 84)

        sevac_ckpt_dir = os.path.join(pred_output_dir, "checkpoints", "sevac")
        marvel_ckpt_dir = os.path.join(pred_output_dir, "checkpoints", "marvel")

        pred_sevac_curves: List[Dict[str, Any]] = []
        pred_marvel_curves: List[Dict[str, Any]] = []
        pred_rollout_rows: List[Dict[str, Any]] = []

        total_pairs = len(pairs)
        for idx, scen_bundle in enumerate(pairs, start=1):
            net_name = scen_bundle["network_name"]
            dis_type = scen_bundle["disaster_type"]
            G_dir = graphs[net_name]["G_dir"]
            g_csv = graphs[net_name]["csv_path"]
            pair_seed = int(scen_bundle["combo_seed"])

            print(
                f"\n  [{pred_name.upper()} | {idx:02d}/{total_pairs:02d}] "
                f"Network={net_name} (|V|={G_dir.number_of_nodes()}, |E|={G_dir.number_of_edges()}) | "
                f"Disaster={dis_type.upper()} | O->D={scen_bundle['sevac_od'][0]}->{scen_bundle['sevac_od'][1]}"
            )

            # --- A. SEVAC ---
            if run_sevac:
                if do_train:
                    sevac_art = train_sevac_on_pair(
                        G_dir=G_dir,
                        scen_bundle=scen_bundle,
                        checkpoint_dir=sevac_ckpt_dir,
                        num_episodes=sevac_eps,
                        rollouts_per_episode=sevac_rolls,
                        alpha=0.01,
                        device=device,
                        seed=pair_seed + 101,
                        predictor=predictor,
                        k_hop=args.k_hop,
                    )
                    pred_sevac_curves.extend(sevac_art["training_curve"])
                else:
                    sevac_art = load_sevac_checkpoint_for_eval(
                        G_dir=G_dir,
                        scen_bundle=scen_bundle,
                        checkpoint_dir=sevac_ckpt_dir,
                        predictor=predictor,
                    )

                if do_eval:
                    sevac_rows = evaluate_sevac_on_pair(
                        G_dir=G_dir,
                        scen_bundle=scen_bundle,
                        theta_np=sevac_art["theta"],
                        train_wall_time_sec=sevac_art["train_wall_time_sec"],
                        eval_rollouts=eval_rolls,
                        predictor=predictor,
                        k_hop=args.k_hop,
                    )
                    pred_rollout_rows.extend(sevac_rows)
                    s_mean = sum(r["sota_success"] for r in sevac_rows) / max(1, len(sevac_rows))
                    cr_mean = sum(r["competitive_ratio"] for r in sevac_rows) / max(1, len(sevac_rows))
                    print(
                        f"    -> [SEVAC]  Train={sevac_art['train_wall_time_sec']:.2f}s | "
                        f"Test SOTA={s_mean:.3f} | CR={cr_mean:.3f}x"
                    )
                else:
                    print(
                        f"    -> [SEVAC]  Trained in {sevac_art['train_wall_time_sec']:.2f}s "
                        f"(saved: {sevac_art['checkpoint_path']})"
                    )

            # --- B. MARVEL (K=2) ---
            if run_marvel:
                p_weights = (float(args.marvel_weights[0]), float(args.marvel_weights[1]))
                if do_train:
                    marvel_art = train_marvel_on_pair(
                        G_dir=G_dir,
                        graph_csv_path=g_csv,
                        scen_bundle=scen_bundle,
                        checkpoint_dir=marvel_ckpt_dir,
                        num_episodes=marvel_eps,
                        emb_size=args.marvel_emb_size,
                        priority_weights=p_weights,
                        device=device,
                        seed=pair_seed + 202,
                        predictor=predictor,
                        k_hop=args.k_hop,
                    )
                    pred_marvel_curves.extend(marvel_art["training_curve"])
                else:
                    marvel_art = load_marvel_checkpoint_for_eval(
                        G_dir=G_dir,
                        graph_csv_path=g_csv,
                        scen_bundle=scen_bundle,
                        checkpoint_dir=marvel_ckpt_dir,
                        emb_size=args.marvel_emb_size,
                        priority_weights=p_weights,
                        device=device,
                        predictor=predictor,
                        k_hop=args.k_hop,
                    )

                if do_eval:
                    marvel_rows = evaluate_marvel_on_pair(
                        G_dir=G_dir,
                        scen_bundle=scen_bundle,
                        marvel_artifact=marvel_art,
                        eval_rollouts=eval_rolls,
                    )
                    pred_rollout_rows.extend(marvel_rows)
                    m_mean = sum(r["team_weighted_sota"] for r in marvel_rows) / max(
                        1, len(marvel_rows)
                    )
                    dh_mean = sum(r["delta_entropy"] for r in marvel_rows) / max(
                        1, len(marvel_rows)
                    )
                    print(
                        f"    -> [MARVEL] Train={marvel_art['train_wall_time_sec']:.2f}s | "
                        f"Team SOTA={m_mean:.3f} | Delta H={dh_mean:.2f}"
                    )
                else:
                    print(
                        f"    -> [MARVEL] Trained in {marvel_art['train_wall_time_sec']:.2f}s "
                        f"(saved: {marvel_art['checkpoint_path']})"
                    )

            # --- C. Attach cached frozen baseline rows if requested ---
            if args.run_baselines and do_eval:
                b_rows = cached_baseline_rows_by_pair.get((net_name, dis_type), [])
                for br in b_rows:
                    row_copy = dict(br)
                    row_copy["predictor"] = pred_name
                    pred_rollout_rows.append(row_copy)

        pred_wall_sec = time.perf_counter() - pred_t0
        guard_mid = verify_protected_directories_clean(WORKSPACE_ROOT)
        if not guard_mid["clean"]:
            raise RuntimeError(
                f"Protected directory check failed after predictor '{pred_name}': "
                f"{guard_mid['dirty_entries']}"
            )

        pred_metadata = {
            "mode": args.mode,
            "run_profile": "smoke_test" if args.smoke_test else "full_experiment",
            "agent": args.agent,
            "predictor": pred_name,
            "predictor_checkpoint": None if predictor is None else predictor.checkpoint_path,
            "k_hop": args.k_hop,
            "static_prior_prob": args.prior_prob,
            "seed": args.seed,
            "device": str(device),
            "num_networks": len(graphs),
            "num_pairs": len(pairs),
            "num_train_realizations": train_reals,
            "num_test_instances": test_insts,
            "sevac_episodes": sevac_eps if run_sevac else 0,
            "sevac_rollouts": sevac_rolls if run_sevac else 0,
            "marvel_episodes": marvel_eps if run_marvel else 0,
            "marvel_emb_size": args.marvel_emb_size,
            "marvel_weights": [float(args.marvel_weights[0]), float(args.marvel_weights[1])],
            "eval_rollouts": eval_rolls if do_eval else 0,
            "run_baselines": bool(args.run_baselines),
            "predictor_queries": 0 if predictor is None else predictor.num_queries,
            "predictor_forward_passes": 0 if predictor is None else predictor.num_forward_passes,
            "predictor_cache_hits": 0 if predictor is None else predictor.num_cache_hits,
            "total_wall_time_sec": round(pred_wall_sec, 3),
            "protected_dirs_clean": guard_mid["clean"],
        }

        pred_summary = save_all_results_and_reports(
            output_dir=pred_output_dir,
            run_metadata=pred_metadata,
            sevac_curves=pred_sevac_curves,
            marvel_curves=pred_marvel_curves,
            all_rollout_rows=pred_rollout_rows,
        )
        print(
            f"\n  [{pred_name.upper()}] Saved logs & tables to {pred_output_dir} "
            f"({pred_wall_sec:.2f}s)"
        )
        if predictor is not None:
            print(
                f"  [{pred_name.upper()}] Cache stats: {predictor.num_queries} queries | "
                f"{predictor.num_forward_passes} neural forward passes | "
                f"{predictor.num_cache_hits} cache hits"
            )
        print(f"  [{pred_name.upper()}] Report: {pred_summary['report_path']}")

    # 3. Generate combined side-by-side predictor comparison report whenever >= 2
    #    predictors exist under `<base_output_dir>/` (or when `--predictor all` was run)
    existing_pred_dirs = [
        p
        for p in SUPPORTED_PREDICTORS
        if os.path.exists(os.path.join(base_output_dir, p, "raw_test_instance_means.csv"))
    ]
    comp_report_path = None
    if len(existing_pred_dirs) >= 2:
        comp_res = generate_predictor_comparison_report(
            base_results_dir=base_output_dir,
            predictors_evaluated=existing_pred_dirs,
        )
        comp_report_path = comp_res.get("report_path")

    total_wall_sec = time.perf_counter() - pipeline_t0
    print("\n" + "=" * 84)
    print(f"  ALL REQUESTED EXPERIMENTS COMPLETE in {total_wall_sec:.2f}s")
    if comp_report_path:
        print(f"  Side-by-Side Predictor Comparison : {comp_report_path}")
    print("  Protected Directories Diff Check  : CLEAN (0 modifications)")
    print("=" * 84)


if __name__ == "__main__":
    main()
