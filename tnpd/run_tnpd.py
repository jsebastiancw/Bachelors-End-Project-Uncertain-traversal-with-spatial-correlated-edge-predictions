"""
tnpd/run_tnpd.py
Deliverable 4: Unified Training & Evaluation CLI Orchestration Runner for the
Diagonal Transformer Neural Process (TNP-D), mirroring `seal/run_seal.py`.

Supports:
  - `--mode {train, eval, both}` (default: `both`)
  - Configurable procedural graph counts (`--num_sparse`, `--num_dense`,
    `--num_multidistrict`, `--num_graphs_per_type`)
  - Model hyperparameters (`--d_model`, `--num_layers`, `--nhead`,
    `--dim_feedforward`, `--dropout`, `--use_disaster_type` / `--no_disaster_type`)
  - Optimization flags (`--epochs`, `--batch_size`, `--lr`, `--weight_decay`,
    `--lambda_bce`, `--pos_weight`, `--seed`, `--device`)
  - CUDA OOM retry safeguards and end-to-end summary table export.
"""

import os
import sys
import csv
import json
import traceback
import argparse
from typing import Any, Dict, List, Optional

import torch

WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if WORKSPACE_ROOT not in sys.path:
    sys.path.insert(0, WORKSPACE_ROOT)

from tnpd.train_tnpd import train_tnpd
from tnpd.test_tnpd import run_diagnostics


def _clear_accelerator_memory() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _fmt_num(val: Any, fmt: str = "7.4f", fallback: str = "--") -> str:
    if isinstance(val, (int, float)):
        return format(val, fmt)
    width = int(fmt.split(".")[0]) if "." in fmt else int(fmt.rstrip("dfs"))
    return f"{fallback:>{width}}"


def print_tnpd_summary_table(
    records: List[Dict[str, Any]],
    summary_txt_path: Optional[str] = None,
) -> str:
    lines: List[str] = []

    def out(line: str = "") -> None:
        print(line)
        lines.append(line)

    header = (
        f"{'Variant':<14} | {'Status':<8} | "
        f"{'ROC-AUC':>7} {'AP':>7} {'MSE(GP)':>7} {'Brier':>7} {'ECE':>7} | "
        f"{'Best-F1':>7} {'MCC':>7} | "
        f"{'FldAUC':>7} {'CanAUC':>7} | "
        f"{'ms/Qry':>8} {'ms/Pass':>8} {'VRAM(MB)':>8} {'Train(s)':>9}"
    )

    out("\n" + "=" * len(header))
    out("FINAL TNP-D ORCHESTRATION SUMMARY TABLE (Nguyen & Grover, ICML 2022)")
    out("=" * len(header))
    out(header)
    out("-" * len(header))

    for rec in records:
        variant = rec.get("variant", "tnpd")
        status = rec.get("status", "SKIPPED")
        ev = rec.get("eval_results") or {}
        ov = ev.get("overall") or {}
        eff = ev.get("efficiency") or {}
        pd_map = ev.get("per_disaster") or {}
        fl = pd_map.get("flood") or {}
        cn = ev.get("canonical") or {}

        train_sec = rec.get("train_wall_time_sec")
        if train_sec is None:
            train_sec = eff.get("train_wall_time_sec")

        peak_vram = eff.get("peak_gpu_mem_mb")
        if peak_vram is None:
            peak_vram = rec.get("train_peak_gpu_mem_mb")

        out(
            f"{variant:<14} | {status:<8} | "
            f"{_fmt_num(ov.get('roc_auc'), '7.4f')} "
            f"{_fmt_num(ov.get('ap'), '7.4f')} "
            f"{_fmt_num(ov.get('mse_gp'), '7.4f')} "
            f"{_fmt_num(ov.get('brier'), '7.4f')} "
            f"{_fmt_num(ov.get('ece'), '7.4f')} | "
            f"{_fmt_num(ov.get('best_f1'), '7.4f')} "
            f"{_fmt_num(ov.get('best_f1_mcc'), '7.4f')} | "
            f"{_fmt_num(fl.get('roc_auc'), '7.4f')} "
            f"{_fmt_num(cn.get('roc_auc'), '7.4f')} | "
            f"{_fmt_num(ov.get('latency_mean_ms'), '8.4f')} "
            f"{_fmt_num(ov.get('full_pass_mean_ms'), '8.3f')} "
            f"{_fmt_num(peak_vram, '8.2f')} "
            f"{_fmt_num(train_sec, '9.2f')}"
        )

    out("=" * len(header))
    full_text = "\n".join(lines) + "\n"
    if summary_txt_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(summary_txt_path)), exist_ok=True)
        with open(summary_txt_path, "w", encoding="utf-8") as f:
            f.write(full_text)
    return full_text


def save_tnpd_summary_csv(records: List[Dict[str, Any]], csv_path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    fieldnames = [
        "variant",
        "use_disaster_type",
        "status",
        "trainable_params",
        "overall_roc_auc",
        "overall_ap",
        "overall_mse_gp",
        "overall_mae_gp",
        "overall_pearson_r",
        "overall_spearman_rho",
        "overall_brier",
        "overall_bce_logloss",
        "overall_ece",
        "best_f1",
        "mcc",
        "earthquake_roc_auc",
        "tsunami_roc_auc",
        "flood_roc_auc",
        "procedural_roc_auc",
        "canonical_roc_auc",
        "traj_5pct_roc_auc",
        "latency_per_query_ms",
        "latency_per_full_pass_ms",
        "peak_vram_mb",
        "training_time_sec",
        "best_epoch",
        "best_val_mse",
        "checkpoint_path",
        "eval_report_path",
        "eval_summary_path",
    ]

    rows = []
    for rec in records:
        ev = rec.get("eval_results") or {}
        eff = ev.get("efficiency") or {}
        ov = ev.get("overall") or {}
        pd_map = ev.get("per_disaster") or {}
        obs_map = ev.get("per_observability") or {}
        pr = ev.get("procedural") or {}
        cn = ev.get("canonical") or {}

        rows.append({
            "variant": rec.get("variant"),
            "use_disaster_type": rec.get("use_disaster_type"),
            "status": rec.get("status"),
            "trainable_params": eff.get("trainable_params") or rec.get("trainable_params"),
            "overall_roc_auc": ov.get("roc_auc"),
            "overall_ap": ov.get("ap"),
            "overall_mse_gp": ov.get("mse_gp"),
            "overall_mae_gp": ov.get("mae_gp"),
            "overall_pearson_r": ov.get("pearson_r"),
            "overall_spearman_rho": ov.get("spearman_rho"),
            "overall_brier": ov.get("brier"),
            "overall_bce_logloss": ov.get("bce_logloss"),
            "overall_ece": ov.get("ece"),
            "best_f1": ov.get("best_f1"),
            "mcc": ov.get("best_f1_mcc"),
            "earthquake_roc_auc": (pd_map.get("earthquake") or {}).get("roc_auc"),
            "tsunami_roc_auc": (pd_map.get("tsunami") or {}).get("roc_auc"),
            "flood_roc_auc": (pd_map.get("flood") or {}).get("roc_auc"),
            "procedural_roc_auc": pr.get("roc_auc"),
            "canonical_roc_auc": cn.get("roc_auc"),
            "traj_5pct_roc_auc": (obs_map.get("traj_5pct") or {}).get("roc_auc"),
            "latency_per_query_ms": ov.get("latency_mean_ms"),
            "latency_per_full_pass_ms": ov.get("full_pass_mean_ms"),
            "peak_vram_mb": eff.get("peak_gpu_mem_mb") or rec.get("train_peak_gpu_mem_mb"),
            "training_time_sec": rec.get("train_wall_time_sec") or eff.get("train_wall_time_sec"),
            "best_epoch": rec.get("best_epoch"),
            "best_val_mse": rec.get("best_val_mse"),
            "checkpoint_path": rec.get("checkpoint_path"),
            "eval_report_path": rec.get("eval_report_path"),
            "eval_summary_path": rec.get("eval_json_path"),
        })

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_tnpd_pipeline(
    mode: str = "both",
    num_sparse: int = 300,
    num_dense: int = 300,
    num_multidistrict: int = 300,
    num_graphs_per_type: Optional[int] = None,
    val_ratio: float = 0.15,
    proc_per_regime: int = 4,
    d_model: int = 128,
    num_layers: int = 4,
    nhead: int = 4,
    dim_feedforward: int = 256,
    dropout: float = 0.1,
    use_disaster_type: bool = True,
    epochs: int = 40,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    lambda_bce: float = 0.20,
    pos_weight: float = 1.0,
    masks_per_scenario: int = 2,
    eval_k_hop: int = 2,
    checkpoint_path: Optional[str] = None,
    seed: int = 42,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    if num_graphs_per_type is not None:
        eff_sparse = eff_dense = eff_multi = int(num_graphs_per_type)
    else:
        eff_sparse, eff_dense, eff_multi = int(num_sparse), int(num_dense), int(num_multidistrict)

    tnpd_dir = os.path.dirname(os.path.abspath(__file__))
    ckpt_dir = os.path.join(tnpd_dir, "checkpoints")
    results_dir = os.path.join(tnpd_dir, "results")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    variant_name = "tnpd_hazard" if use_disaster_type else "tnpd_blind"
    default_ckpt = os.path.join(ckpt_dir, "best_tnpd.pt" if use_disaster_type else "best_tnpd_blind.pt")
    resolved_ckpt = checkpoint_path if checkpoint_path is not None else default_ckpt
    metrics_path = os.path.join(
        ckpt_dir,
        "training_metrics_tnpd.json" if use_disaster_type else "training_metrics_tnpd_blind.json",
    )

    eval_report_txt = os.path.join(results_dir, "eval_report_tnpd.txt")
    eval_summary_json = os.path.join(results_dir, "eval_summary_tnpd.json")

    print("#" * 120)
    print("UNIFIED TNP-D ORCHESTRATION RUNNER — DIAGONAL TRANSFORMER NEURAL PROCESS")
    print("#" * 120)
    print(f"Execution Mode           : {mode.upper()}")
    print(f"Variant                  : {variant_name} (use_disaster_type={use_disaster_type})")
    print(f"Procedural Graph Counts  : sparse={eff_sparse}, dense={eff_dense}, multidistrict={eff_multi} (val_ratio={val_ratio:.2f})")
    print(f"Model Hyperparameters    : d_model={d_model}, num_layers={num_layers}, nhead={nhead}, ffn={dim_feedforward}, dropout={dropout}")
    print(f"Training Hyperparameters : epochs={epochs}, batch_size={batch_size}, lr={lr}, lambda_bce={lambda_bce}, pos_weight={pos_weight}, seed={seed}")
    print(f"Checkpoints Directory    : {ckpt_dir}")
    print(f"Results Directory        : {results_dir}")
    print("#" * 120)

    run_info: Dict[str, Any] = {
        "variant": variant_name,
        "use_disaster_type": use_disaster_type,
        "status": "OK",
        "checkpoint_path": resolved_ckpt,
        "train_metrics_path": metrics_path,
        "eval_report_path": eval_report_txt,
        "eval_json_path": eval_summary_json,
        "trainable_params": None,
        "train_wall_time_sec": None,
        "train_peak_gpu_mem_mb": None,
        "best_epoch": None,
        "best_val_mse": None,
        "eval_results": None,
        "error": None,
    }

    # -------------------------------------------------------------------------
    # Phase 1: Training
    # -------------------------------------------------------------------------
    if mode in ("train", "both"):
        _clear_accelerator_memory()
        try:
            _, saved_ckpt, train_summary = train_tnpd(
                num_sparse=eff_sparse,
                num_dense=eff_dense,
                num_multidistrict=eff_multi,
                val_ratio=val_ratio,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                weight_decay=weight_decay,
                lambda_bce=lambda_bce,
                pos_weight=pos_weight,
                d_model=d_model,
                num_layers=num_layers,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                use_disaster_type=use_disaster_type,
                masks_per_scenario=masks_per_scenario,
                seed=seed,
                save_dir=ckpt_dir,
                checkpoint_path=resolved_ckpt,
                metrics_path=metrics_path,
                device=device,
                return_summary=True,
            )
            run_info["checkpoint_path"] = saved_ckpt
            run_info["trainable_params"] = train_summary.get("trainable_params")
            run_info["train_wall_time_sec"] = train_summary.get("train_wall_time_sec")
            run_info["train_peak_gpu_mem_mb"] = train_summary.get("train_peak_gpu_mem_mb")
            run_info["best_epoch"] = train_summary.get("best_epoch")
            run_info["best_val_mse"] = train_summary.get("best_val_mse")
        except RuntimeError as err:
            if "out of memory" in str(err).lower():
                print("[WARNING] CUDA OOM during TNP-D training. Clearing cache and retrying with halved batch_size...")
                _clear_accelerator_memory()
                fallback_bs = max(4, batch_size // 2)
                _, saved_ckpt, train_summary = train_tnpd(
                    num_sparse=eff_sparse,
                    num_dense=eff_dense,
                    num_multidistrict=eff_multi,
                    val_ratio=val_ratio,
                    epochs=epochs,
                    batch_size=fallback_bs,
                    lr=lr,
                    weight_decay=weight_decay,
                    lambda_bce=lambda_bce,
                    pos_weight=pos_weight,
                    d_model=d_model,
                    num_layers=num_layers,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                    use_disaster_type=use_disaster_type,
                    masks_per_scenario=masks_per_scenario,
                    seed=seed,
                    save_dir=ckpt_dir,
                    checkpoint_path=resolved_ckpt,
                    metrics_path=metrics_path,
                    device=device,
                    return_summary=True,
                )
                run_info["checkpoint_path"] = saved_ckpt
                run_info["trainable_params"] = train_summary.get("trainable_params")
                run_info["train_wall_time_sec"] = train_summary.get("train_wall_time_sec")
                run_info["train_peak_gpu_mem_mb"] = train_summary.get("train_peak_gpu_mem_mb")
                run_info["best_epoch"] = train_summary.get("best_epoch")
                run_info["best_val_mse"] = train_summary.get("best_val_mse")
                run_info["status"] = "OK(Retry)"
            else:
                run_info["status"] = "TRAIN_ERR"
                run_info["error"] = str(err)
                traceback.print_exc()
                return run_info

    # -------------------------------------------------------------------------
    # Phase 2: Evaluation & Diagnostic Report Generation
    # -------------------------------------------------------------------------
    if mode in ("eval", "both"):
        _clear_accelerator_memory()
        try:
            eval_results = run_diagnostics(
                checkpoint_path=run_info["checkpoint_path"],
                num_procedural_per_regime=proc_per_regime,
                seed=seed + 2000,
                eval_k_hop=eval_k_hop,
                device=device,
                use_disaster_type=use_disaster_type,
                d_model=d_model,
                num_layers=num_layers,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                report_txt_path=eval_report_txt,
                results_json_path=eval_summary_json,
                train_wall_time_sec=run_info["train_wall_time_sec"],
            )
            run_info["eval_results"] = eval_results
        except Exception as err:
            run_info["status"] = "EVAL_ERR"
            run_info["error"] = str(err)
            traceback.print_exc()

    _clear_accelerator_memory()

    # -------------------------------------------------------------------------
    # Phase 3: Summary Table & CSV Export
    # -------------------------------------------------------------------------
    summary_txt = os.path.join(results_dir, "run_summary_tnpd.txt")
    summary_csv = os.path.join(results_dir, "run_summary_tnpd.csv")
    print_tnpd_summary_table([run_info], summary_txt_path=summary_txt)
    save_tnpd_summary_csv([run_info], csv_path=summary_csv)
    print(f"Saved Run Summary (CSV)         : {summary_csv}")
    print(f"Saved Run Summary (TXT)         : {summary_txt}")
    return run_info


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified TNP-D Training & Evaluation CLI Runner (mirroring seal/run_seal.py)"
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["train", "eval", "both"],
        default="both",
        help="Execution mode: 'train', 'eval', or 'both' (default: 'both')",
    )

    # Graph count flags
    parser.add_argument("--num_sparse", "--num-sparse", dest="num_sparse", type=int, default=300,
                        help="Number of procedural sparse training graphs (default: 300)")
    parser.add_argument("--num_dense", "--num-dense", dest="num_dense", type=int, default=300,
                        help="Number of procedural dense training graphs (default: 300)")
    parser.add_argument("--num_multidistrict", "--num-multidistrict", dest="num_multidistrict", type=int, default=300,
                        help="Number of procedural multi-district training graphs (default: 300)")
    parser.add_argument("--num_graphs_per_type", "--num-graphs-per-type", dest="num_graphs_per_type",
                        type=int, default=None,
                        help="Optional int overriding --num_sparse, --num_dense, and --num_multidistrict")
    parser.add_argument("--val_ratio", "--val-ratio", dest="val_ratio", type=float, default=0.15,
                        help="Fraction of generated base graphs held out for validation (default: 0.15)")
    parser.add_argument("--proc_per_regime", "--proc-per-regime", dest="proc_per_regime", type=int, default=4,
                        help="Held-out procedural graphs per topology during evaluation (default: 4)")

    # Model flags
    parser.add_argument("--d_model", "--d-model", dest="d_model", type=int, default=128,
                        help="Transformer token embedding dimension (default: 128)")
    parser.add_argument("--num_layers", "--num-layers", dest="num_layers", type=int, default=4,
                        help="Number of Pre-LN TNP-D Transformer encoder layers (default: 4)")
    parser.add_argument("--nhead", type=int, default=4,
                        help="Number of multi-head attention heads (default: 4)")
    parser.add_argument("--dim_feedforward", "--dim-feedforward", dest="dim_feedforward", type=int, default=256,
                        help="Transformer feedforward dimension (default: 256)")
    parser.add_argument("--dropout", type=float, default=0.1,
                        help="Dropout rate (default: 0.1)")

    dis_group = parser.add_mutually_exclusive_group()
    dis_group.add_argument("--use_disaster_type", "--use-disaster-type", dest="use_disaster_type",
                           action="store_true", default=True,
                           help="Condition edge tokens on one-hot [Earthquake, Tsunami, Flood] (default: True)")
    dis_group.add_argument("--no_disaster_type", "--no-disaster-type", dest="use_disaster_type",
                           action="store_false",
                           help="Disable disaster one-hot vector for blind hazard inference")

    # Training & evaluation flags
    parser.add_argument("--epochs", type=int, default=40,
                        help="Number of training epochs (default: 40)")
    parser.add_argument("--batch_size", "--batch-size", dest="batch_size", type=int, default=32,
                        help="Training mini-batch size (default: 32)")
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="Peak learning rate (default: 1e-3)")
    parser.add_argument("--weight_decay", "--weight-decay", dest="weight_decay", type=float, default=1e-4,
                        help="AdamW weight decay (default: 1e-4)")
    parser.add_argument("--lambda_bce", "--lambda-bce", dest="lambda_bce", type=float, default=0.20,
                        help="Weight on BCEWithLogits calibration loss (default: 0.20)")
    parser.add_argument("--pos_weight", "--pos-weight", dest="pos_weight", type=float, default=1.0,
                        help="Positive class weight for BCEWithLogitsLoss (default: 1.0)")
    parser.add_argument("--masks_per_scenario", "--masks-per-scenario", dest="masks_per_scenario",
                        type=int, default=2,
                        help="Dynamic context masks sampled per scenario per epoch (default: 2)")
    parser.add_argument("--k_hop", "--k-hop", dest="k_hop", type=int, default=2,
                        help="Local subgraph hop radius for RL compatibility check (default: 2)")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Optional explicit checkpoint path override")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42)")
    parser.add_argument("--device", type=str, default=None,
                        help="Compute device ('cuda', 'cpu', or None for auto-detect)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_tnpd_pipeline(
        mode=args.mode,
        num_sparse=args.num_sparse,
        num_dense=args.num_dense,
        num_multidistrict=args.num_multidistrict,
        num_graphs_per_type=args.num_graphs_per_type,
        val_ratio=args.val_ratio,
        proc_per_regime=args.proc_per_regime,
        d_model=args.d_model,
        num_layers=args.num_layers,
        nhead=args.nhead,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
        use_disaster_type=args.use_disaster_type,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        lambda_bce=args.lambda_bce,
        pos_weight=args.pos_weight,
        masks_per_scenario=args.masks_per_scenario,
        eval_k_hop=args.k_hop,
        checkpoint_path=args.checkpoint,
        seed=args.seed,
        device=args.device,
    )
