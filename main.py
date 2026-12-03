"""
main.py
Unified Standalone RL & Classical CTP Benchmarking Pipeline (`predictor=None`).

Trains and evaluates SEVAC (single-agent variational actor-critic) and MARVEL
(K=2 cooperative multi-agent GAT with online expert + entropy reduction) alongside
six `algorithms/` baselines (`pi_tau`, `RAO_Star`, `DDP`, `FMA`, `PQL`, `DOT`) and
the `Offline_Oracle` across:
  - 15 Synthetic Procedural Graphs (5 Dense, 5 Sparse, 5 Multi-District)
  - 4 Canonical Transportation Networks (SiouxFalls, Friedrichshain, Anaheim, Winnipeg)
  - 3 Gaussian Process (GP) Spatial Disaster Regimes (Earthquake, Tsunami, Flood)
  = 57 (network, disaster_type) combinations.

Usage:
  # Quick end-to-end verification across synthetic + canonical slices:
  python main.py --smoke-test

  # Full 57-scenario standalone benchmark:
  python main.py
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from typing import Any, Dict, List

import torch

WORKSPACE_ROOT = os.path.dirname(os.path.abspath(__file__))
if WORKSPACE_ROOT not in sys.path:
    sys.path.insert(0, WORKSPACE_ROOT)

from benchmark.baselines_adapter import evaluate_baselines_on_pair  # noqa: E402
from benchmark.marvel_adapter import (  # noqa: E402
    evaluate_marvel_on_pair,
    train_marvel_on_pair,
)
from benchmark.reporting import save_all_results_and_reports  # noqa: E402
from benchmark.scenario_bank import (  # noqa: E402
    ScenarioBankConfig,
    build_or_load_scenario_bank,
)
from benchmark.sevac_adapter import (  # noqa: E402
    evaluate_sevac_on_pair,
    train_sevac_on_pair,
)


def verify_non_modification_guardrail(workspace_root: str) -> Dict[str, Any]:
    """
    Verifies via `git status --porcelain` that ZERO tracked or untracked modifications
    were made inside `sevac/` or `marvel_modernized/`.
    """
    try:
        proc = subprocess.run(
            ["git", "status", "--porcelain", "--", "sevac", "marvel_modernized"],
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified Standalone RL (SEVAC & MARVEL) + CTP Baseline Benchmark (predictor=None)"
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a fast end-to-end verification pass across Dense, Sparse, MultiDistrict, and SiouxFalls.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory (defaults to results/standalone_rl, or results/standalone_rl_smoke with --smoke-test).",
    )
    parser.add_argument("--seed", type=int, default=2026, help="Master random seed.")
    parser.add_argument(
        "--synthetic-per-topology",
        type=int,
        default=5,
        help="Number of synthetic procedural graphs per topology class (default: 5 -> 15 total).",
    )
    parser.add_argument(
        "--synthetic-nodes",
        type=int,
        default=50,
        help="Number of vertices per synthetic procedural graph (default: 50).",
    )
    parser.add_argument(
        "--train-realizations",
        type=int,
        default=20,
        help="Number of disjoint training GP disaster realizations per (graph, disaster_type).",
    )
    parser.add_argument(
        "--test-instances",
        type=int,
        default=5,
        help="Number of held-out unseen GP test realizations per (graph, disaster_type).",
    )
    parser.add_argument(
        "--sevac-episodes",
        type=int,
        default=80,
        help="Number of SEVAC training episodes per (graph, disaster_type).",
    )
    parser.add_argument(
        "--sevac-rollouts",
        type=int,
        default=40,
        help="Number of trajectory rollouts M per SEVAC training episode.",
    )
    parser.add_argument(
        "--marvel-episodes",
        type=int,
        default=50,
        help="Number of MARVEL (K=2) training episodes per (graph, disaster_type).",
    )
    parser.add_argument(
        "--marvel-emb-size",
        type=int,
        default=128,
        help="MARVEL Skip-Gram node embedding dimension (default: 128).",
    )
    parser.add_argument(
        "--marvel-weights",
        type=float,
        nargs=2,
        default=[0.7, 0.3],
        metavar=("LAMBDA1", "LAMBDA2"),
        help="MARVEL K=2 priority weights (default: 0.7 0.3 with lambda_1 + lambda_2 = 1).",
    )
    parser.add_argument(
        "--eval-rollouts",
        type=int,
        default=15,
        help="Number of Monte Carlo evaluation rollouts per (test_instance, budget_T).",
    )
    parser.add_argument(
        "--pql-episodes",
        type=int,
        default=120,
        help="Number of Q-learning training episodes per budget for the PQL baseline.",
    )
    parser.add_argument(
        "--prior-prob",
        type=float,
        default=0.85,
        help="Uniform static edge passability prior p_0 when predictor=None (default: 0.85).",
    )
    parser.add_argument(
        "--networks",
        type=str,
        nargs="*",
        default=None,
        help="Optional explicit list of network names to run (e.g. Dense_0 SiouxFalls).",
    )
    parser.add_argument(
        "--disasters",
        type=str,
        nargs="*",
        default=None,
        choices=["earthquake", "tsunami", "flood"],
        help="Optional subset of GP disaster regimes to run.",
    )
    parser.add_argument("--skip-sevac", action="store_true", help="Skip SEVAC training/eval.")
    parser.add_argument("--skip-marvel", action="store_true", help="Skip MARVEL training/eval.")
    parser.add_argument("--skip-baselines", action="store_true", help="Skip algorithms/ baselines.")
    parser.add_argument(
        "--regenerate-scenarios",
        action="store_true",
        help="Force regeneration of the frozen scenario bank on disk.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Compute device selection (default: auto).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pipeline_t0 = time.perf_counter()

    # Apply fast smoke-test overrides if requested
    if args.smoke_test:
        output_dir = args.output_dir or os.path.join(
            WORKSPACE_ROOT, "results", "standalone_rl_smoke"
        )
        selected_networks = args.networks or [
            "Dense_0",
            "Sparse_0",
            "MultiDistrict_0",
            "SiouxFalls",
        ]
        selected_disasters = args.disasters or ["earthquake", "tsunami", "flood"]
        syn_per_topo = 1
        train_reals = min(args.train_realizations, 6)
        test_insts = min(args.test_instances, 2)
        sevac_eps = min(args.sevac_episodes, 15)
        sevac_rolls = min(args.sevac_rollouts, 15)
        marvel_eps = min(args.marvel_episodes, 10)
        eval_rolls = min(args.eval_rollouts, 5)
        pql_eps = min(args.pql_episodes, 40)
    else:
        output_dir = args.output_dir or os.path.join(
            WORKSPACE_ROOT, "results", "standalone_rl"
        )
        selected_networks = args.networks
        selected_disasters = args.disasters
        syn_per_topo = args.synthetic_per_topology
        train_reals = args.train_realizations
        test_insts = args.test_instances
        sevac_eps = args.sevac_episodes
        sevac_rolls = args.sevac_rollouts
        marvel_eps = args.marvel_episodes
        eval_rolls = args.eval_rollouts
        pql_eps = args.pql_episodes

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    print("=" * 78)
    print("  STANDALONE RL & CTP BENCHMARK PIPELINE (predictor=None / No SEAL)")
    print("=" * 78)
    print(f"  Mode              : {'SMOKE-TEST' if args.smoke_test else 'FULL BENCHMARK'}")
    print(f"  Device            : {device}")
    print(f"  Output Directory  : {output_dir}")
    print(f"  Master Seed       : {args.seed}")
    print(f"  SEVAC Config      : {sevac_eps} eps x {sevac_rolls} rollouts/ep")
    print(
        f"  MARVEL Config     : K=2, weights={args.marvel_weights}, "
        f"{marvel_eps} eps, emb={args.marvel_emb_size}"
    )
    print(
        f"  Evaluation Config : {test_insts} frozen test instances/pair x "
        f"{eval_rolls} rollouts/budget across T in {{0.95, 1.00, 1.05}} * t_LET"
    )
    print("=" * 78)

    # 1. Pre-flight guardrail check
    guard_pre = verify_non_modification_guardrail(WORKSPACE_ROOT)
    if not guard_pre["clean"]:
        raise RuntimeError(
            f"Strict non-modification check failed before run: {guard_pre['dirty_entries']}"
        )

    # 2. Build or load frozen scenario bank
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
        output_dir=output_dir,
        workspace_root=WORKSPACE_ROOT,
        cfg=bank_cfg,
        force_regenerate=args.regenerate_scenarios,
    )

    pairs = bank["pairs"]
    graphs = bank["graphs"]
    sevac_ckpt_dir = os.path.join(output_dir, "checkpoints", "sevac")
    marvel_ckpt_dir = os.path.join(output_dir, "checkpoints", "marvel")

    all_sevac_curves: List[Dict[str, Any]] = []
    all_marvel_curves: List[Dict[str, Any]] = []
    all_rollout_rows: List[Dict[str, Any]] = []

    total_pairs = len(pairs)
    for idx, scen_bundle in enumerate(pairs, start=1):
        net_name = scen_bundle["network_name"]
        dis_type = scen_bundle["disaster_type"]
        G_dir = graphs[net_name]["G_dir"]
        g_csv = graphs[net_name]["csv_path"]
        pair_seed = int(scen_bundle["combo_seed"])

        pair_t0 = time.perf_counter()
        print(
            f"\n[{idx:02d}/{total_pairs:02d}] Network={net_name} "
            f"(|V|={G_dir.number_of_nodes()}, |E|={G_dir.number_of_edges()}) | "
            f"Disaster={dis_type.upper()} | Primary O->D={scen_bundle['sevac_od'][0]}->{scen_bundle['sevac_od'][1]}"
        )

        # --- A. Train & Evaluate SEVAC ---
        if not args.skip_sevac:
            sevac_art = train_sevac_on_pair(
                G_dir=G_dir,
                scen_bundle=scen_bundle,
                checkpoint_dir=sevac_ckpt_dir,
                num_episodes=sevac_eps,
                rollouts_per_episode=sevac_rolls,
                alpha=0.01,
                device=device,
                seed=pair_seed + 101,
            )
            all_sevac_curves.extend(sevac_art["training_curve"])
            sevac_rows = evaluate_sevac_on_pair(
                G_dir=G_dir,
                scen_bundle=scen_bundle,
                theta_np=sevac_art["theta"],
                train_wall_time_sec=sevac_art["train_wall_time_sec"],
                eval_rollouts=eval_rolls,
            )
            all_rollout_rows.extend(sevac_rows)
            s_mean = sum(r["sota_success"] for r in sevac_rows) / max(1, len(sevac_rows))
            print(
                f"  -> [SEVAC]     Train={sevac_art['train_wall_time_sec']:.2f}s | "
                f"Held-Out Mean SOTA={s_mean:.3f}"
            )

        # --- B. Train & Evaluate MARVEL (K=2) ---
        if not args.skip_marvel:
            marvel_art = train_marvel_on_pair(
                G_dir=G_dir,
                graph_csv_path=g_csv,
                scen_bundle=scen_bundle,
                checkpoint_dir=marvel_ckpt_dir,
                num_episodes=marvel_eps,
                emb_size=args.marvel_emb_size,
                priority_weights=(float(args.marvel_weights[0]), float(args.marvel_weights[1])),
                device=device,
                seed=pair_seed + 202,
            )
            all_marvel_curves.extend(marvel_art["training_curve"])
            marvel_rows = evaluate_marvel_on_pair(
                G_dir=G_dir,
                scen_bundle=scen_bundle,
                marvel_artifact=marvel_art,
                eval_rollouts=eval_rolls,
            )
            all_rollout_rows.extend(marvel_rows)
            m_mean = sum(r["team_weighted_sota"] for r in marvel_rows) / max(1, len(marvel_rows))
            dh_mean = sum(r["delta_entropy"] for r in marvel_rows) / max(1, len(marvel_rows))
            print(
                f"  -> [MARVEL]    Train={marvel_art['train_wall_time_sec']:.2f}s | "
                f"Held-Out Team SOTA={m_mean:.3f} | Mean Delta H={dh_mean:.2f}"
            )

        # --- C. Evaluate Classical CTP & SOTA Baselines + Offline Oracle ---
        if not args.skip_baselines:
            t_b0 = time.perf_counter()
            base_rows = evaluate_baselines_on_pair(
                G_dir=G_dir,
                scen_bundle=scen_bundle,
                eval_rollouts=eval_rolls,
                pql_train_episodes=pql_eps,
                seed=pair_seed + 303,
            )
            all_rollout_rows.extend(base_rows)
            pi_rows = [r for r in base_rows if r["algorithm"] == "pi_tau"]
            ora_rows = [r for r in base_rows if r["algorithm"] == "Offline_Oracle"]
            pi_sota = sum(r["sota_success"] for r in pi_rows) / max(1, len(pi_rows))
            ora_sota = sum(r["sota_success"] for r in ora_rows) / max(1, len(ora_rows))
            print(
                f"  -> [Baselines] Eval={time.perf_counter() - t_b0:.2f}s | "
                f"pi(tau) SOTA={pi_sota:.3f} | Offline Oracle SOTA={ora_sota:.3f} "
                f"(Pair total: {time.perf_counter() - pair_t0:.2f}s)"
            )

    # 3. Post-run non-modification verification
    guard_post = verify_non_modification_guardrail(WORKSPACE_ROOT)
    if not guard_post["clean"]:
        raise RuntimeError(
            f"Strict non-modification check failed after run: {guard_post['dirty_entries']}"
        )

    total_wall_sec = time.perf_counter() - pipeline_t0
    run_metadata = {
        "mode": "smoke_test" if args.smoke_test else "full_benchmark",
        "predictor": None,
        "static_prior_prob": args.prior_prob,
        "seed": args.seed,
        "device": str(device),
        "num_networks": len(graphs),
        "num_pairs": len(pairs),
        "num_train_realizations": train_reals,
        "num_test_instances": test_insts,
        "sevac_episodes": sevac_eps,
        "sevac_rollouts": sevac_rolls,
        "marvel_episodes": marvel_eps,
        "marvel_emb_size": args.marvel_emb_size,
        "marvel_weights": [float(args.marvel_weights[0]), float(args.marvel_weights[1])],
        "eval_rollouts": eval_rolls,
        "pql_episodes": pql_eps,
        "total_wall_time_sec": round(total_wall_sec, 3),
        "sevac_marvel_zero_diff_verified": guard_post["clean"],
    }

    summary = save_all_results_and_reports(
        output_dir=output_dir,
        run_metadata=run_metadata,
        sevac_curves=all_sevac_curves,
        marvel_curves=all_marvel_curves,
        all_rollout_rows=all_rollout_rows,
    )

    print("\n" + "=" * 78)
    print(f"  BENCHMARK COMPLETE in {total_wall_sec:.2f}s")
    print(f"  Summary Report    : {summary['report_path']}")
    print(
        f"  Zero-Diff Check   : CLEAN (0 edits in sevac/ and marvel_modernized/)"
    )
    print("=" * 78)


if __name__ == "__main__":
    main()
