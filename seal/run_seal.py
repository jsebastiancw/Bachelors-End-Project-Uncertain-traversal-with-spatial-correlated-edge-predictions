"""
seal/run_seal.py
Unified Training & Evaluation Orchestration Runner for Inductive SEAL (`seal`, GINEConv)
and Edge-Aware GATv2 (`gatv2`, GATv2Conv) across Multi-k-Hop Sweeps (e.g. k in {2, 3, 4}).

Features:
  - Unified `--model_type {seal,gatv2,both}` selection: when `both` is selected, runs
    both architectures sequentially under identical random seeds and test scenarios for
    a strictly apples-to-apples ablation.
  - Supports `--k_hops` (e.g. `--k_hops 2 3 4`, plus `1` if requested) and `--mode {train,eval,both}`.
  - Exposes `--heads` (default 4) and `--attn_dropout` (default 0.1) for `gatv2` while
    preserving full backward compatibility with all existing CLI flags.
  - Isolated checkpoints (`seal/checkpoints/best_{model_type}_k{k}.pt`) and evaluation
    outputs (`seal/results/eval_report_{model_type}_k{k}.txt`,
    `seal/results/eval_summary_{model_type}_k{k}.json`).
  - Graceful CUDA OOM safeguards + `torch.cuda.empty_cache()` between `(model_type, k)` runs.
  - Side-by-side Cross-Model x Cross-k-Hop Comparison Table exported to
    `seal/results/comparison_summary.csv`.
"""

import os
import sys
import csv
import json
import traceback
import argparse
from typing import Any, Dict, List, Optional, Tuple

import torch

WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if WORKSPACE_ROOT not in sys.path:
    sys.path.insert(0, WORKSPACE_ROOT)

from seal.train_seal import train_seal
from seal.test_seal import run_diagnostics


def _resolve_effective_batch_size(base_batch_size: int, k_hop: int, auto_scale: bool = True) -> int:
    """
    Scales down batch size for larger k-hop radii (k >= 3) to prevent GPU/RAM spikes
    when enclosing subgraphs expand across high-degree hub intersections.
    """
    if not auto_scale or k_hop <= 2:
        return max(8, int(base_batch_size))
    scale_factor = 2 ** (k_hop - 2)  # k=3 -> /2, k=4 -> /4
    return max(16, int(base_batch_size) // scale_factor)


def _clear_accelerator_memory():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _fmt_num(val: Any, fmt: str = "7.4f", fallback: str = "--") -> str:
    if isinstance(val, (int, float)):
        return format(val, fmt)
    width = int(fmt.split(".")[0]) if "." in fmt else int(fmt.rstrip("dfs"))
    return f"{fallback:>{width}}"


def print_cross_model_k_comparison_table(
    run_order: List[Tuple[str, int]],
    sweep_records: Dict[Tuple[str, int], Dict[str, Any]],
    summary_txt_path: Optional[str] = None,
) -> str:
    """
    Prints a clean side-by-side Cross-Model x Cross-k-Hop Comparison Table covering:
      Overall ROC-AUC, AP, MSE(GP), Brier, ECE, Best-F1, MCC,
      Flood ROC-AUC & AP, Canonical Zero-Shot ROC-AUC,
      Latency/Query (ms), Peak VRAM (MB), and Training Time (s).
    """
    lines: List[str] = []

    def out(line: str = ""):
        print(line)
        lines.append(line)

    header_main = (
        f"{'Model':<7} {'k':>2} | {'Status':<8} | "
        f"{'ROC-AUC':>7} {'AP':>7} {'MSE(GP)':>7} {'Brier':>7} {'ECE':>7} | "
        f"{'Best-F1':>7} {'MCC':>7} | "
        f"{'FldAUC':>7} {'FldAP':>7} | {'CanAUC':>7} | "
        f"{'Lat(ms)':>8} {'p95(ms)':>8} {'VRAM(MB)':>8} {'Train(s)':>9}"
    )

    out("\n" + "=" * len(header_main))
    out("FINAL CROSS-MODEL x CROSS-k-HOP COMPARISON TABLE — SEAL (GINEConv) vs. GATv2 (GATv2Conv)")
    out("=" * len(header_main))
    out(header_main)
    out("-" * len(header_main))

    for m_type, k in run_order:
        rec = sweep_records.get((m_type, k), {})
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
            f"{m_type:<7} {k:>2d} | {status:<8} | "
            f"{_fmt_num(ov.get('roc_auc'), '7.4f')} "
            f"{_fmt_num(ov.get('ap'), '7.4f')} "
            f"{_fmt_num(ov.get('mse_gp'), '7.4f')} "
            f"{_fmt_num(ov.get('brier'), '7.4f')} "
            f"{_fmt_num(ov.get('ece'), '7.4f')} | "
            f"{_fmt_num(ov.get('best_f1'), '7.4f')} "
            f"{_fmt_num(ov.get('best_f1_mcc'), '7.4f')} | "
            f"{_fmt_num(fl.get('roc_auc'), '7.4f')} "
            f"{_fmt_num(fl.get('ap'), '7.4f')} | "
            f"{_fmt_num(cn.get('roc_auc'), '7.4f')} | "
            f"{_fmt_num(ov.get('latency_mean_ms'), '8.3f')} "
            f"{_fmt_num(ov.get('latency_p95_ms'), '8.3f')} "
            f"{_fmt_num(peak_vram, '8.2f')} "
            f"{_fmt_num(train_sec, '9.2f')}"
        )

    # Secondary detail table for correlations, log-loss, earthquake/tsunami, and parameter counts
    header_detail = (
        f"{'Model':<7} {'k':>2} | {'Params':>9} | "
        f"{'MAE(GP)':>7} {'Pearson':>7} {'Spearmn':>7} {'LogLoss':>7} | "
        f"{'QuakeAUC':>8} {'TsunAUC':>8} | "
        f"{'ProcAUC':>7} {'AdjAUC':>7} {'FarAUC':>7} | {'Checkpoint':<34}"
    )
    out("\n" + "-" * len(header_detail))
    out("EXTENDED DIAGNOSTIC BREAKDOWN (Correlations, Log-Loss, Quake/Tsunami, Adjacent vs. Far)")
    out("-" * len(header_detail))
    out(header_detail)
    out("-" * len(header_detail))

    for m_type, k in run_order:
        rec = sweep_records.get((m_type, k), {})
        ev = rec.get("eval_results") or {}
        ov = ev.get("overall") or {}
        eff = ev.get("efficiency") or {}
        pd_map = ev.get("per_disaster") or {}
        eq = pd_map.get("earthquake") or {}
        ts = pd_map.get("tsunami") or {}
        pr = ev.get("procedural") or {}
        hb = ev.get("hop_breakdown") or {}
        adj = hb.get("obs_dist_adjacent_eq1") or {}
        far = hb.get("obs_dist_far_ge2") or {}

        n_params = eff.get("trainable_params") or rec.get("trainable_params")
        ckpt_rel = (
            os.path.relpath(rec.get("checkpoint_path", ""), WORKSPACE_ROOT)
            if rec.get("checkpoint_path")
            else "N/A"
        )
        params_str = f"{int(n_params):9,d}" if isinstance(n_params, (int, float)) else f"{'--':>9}"

        out(
            f"{m_type:<7} {k:>2d} | {params_str} | "
            f"{_fmt_num(ov.get('mae_gp'), '7.4f')} "
            f"{_fmt_num(ov.get('pearson_r'), '7.4f')} "
            f"{_fmt_num(ov.get('spearman_rho'), '7.4f')} "
            f"{_fmt_num(ov.get('bce_logloss'), '7.4f')} | "
            f"{_fmt_num(eq.get('roc_auc'), '8.4f')} "
            f"{_fmt_num(ts.get('roc_auc'), '8.4f')} | "
            f"{_fmt_num(pr.get('roc_auc'), '7.4f')} "
            f"{_fmt_num(adj.get('roc_auc'), '7.4f')} "
            f"{_fmt_num(far.get('roc_auc'), '7.4f')} | "
            f"{ckpt_rel:<34}"
        )

    out("=" * len(header_main))

    full_text = "\n".join(lines) + "\n"
    if summary_txt_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(summary_txt_path)), exist_ok=True)
        with open(summary_txt_path, "w", encoding="utf-8") as f:
            f.write(full_text)
    return full_text


def save_comparison_csv_and_json(
    run_order: List[Tuple[str, int]],
    sweep_records: Dict[Tuple[str, int], Dict[str, Any]],
    csv_path: str,
    json_path: str,
):
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(json_path)), exist_ok=True)

    fieldnames = [
        "model_type",
        "k_hop",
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
        "tau_best_f1",
        "best_f1",
        "mcc",
        "tau_youden",
        "youden_f1",
        "youden_mcc",
        "flood_roc_auc",
        "flood_ap",
        "flood_mse_gp",
        "earthquake_roc_auc",
        "earthquake_ap",
        "tsunami_roc_auc",
        "tsunami_ap",
        "procedural_roc_auc",
        "procedural_ap",
        "canonical_roc_auc",
        "canonical_ap",
        "obs_adj_roc_auc",
        "obs_far_roc_auc",
        "latency_per_query_ms",
        "latency_p95_ms",
        "peak_vram_mb",
        "training_time_sec",
        "best_epoch",
        "best_val_mse",
        "checkpoint_path",
        "eval_report_path",
        "eval_summary_path",
    ]

    rows = []
    json_runs: Dict[str, Any] = {}

    for m_type, k in run_order:
        rec = sweep_records.get((m_type, k), {})
        ev = rec.get("eval_results") or {}
        eff = ev.get("efficiency") or {}
        ov = ev.get("overall") or {}
        pd_map = ev.get("per_disaster") or {}
        fl = pd_map.get("flood") or {}
        eq = pd_map.get("earthquake") or {}
        ts = pd_map.get("tsunami") or {}
        pr = ev.get("procedural") or {}
        cn = ev.get("canonical") or {}
        hb = ev.get("hop_breakdown") or {}
        adj = hb.get("obs_dist_adjacent_eq1") or {}
        far = hb.get("obs_dist_far_ge2") or {}

        train_sec = rec.get("train_wall_time_sec")
        if train_sec is None:
            train_sec = eff.get("train_wall_time_sec")

        peak_vram = eff.get("peak_gpu_mem_mb")
        if peak_vram is None:
            peak_vram = rec.get("train_peak_gpu_mem_mb")

        n_params = eff.get("trainable_params") or rec.get("trainable_params")

        row = {
            "model_type": m_type,
            "k_hop": k,
            "status": rec.get("status", "UNKNOWN"),
            "trainable_params": n_params,
            "overall_roc_auc": ov.get("roc_auc"),
            "overall_ap": ov.get("ap"),
            "overall_mse_gp": ov.get("mse_gp"),
            "overall_mae_gp": ov.get("mae_gp"),
            "overall_pearson_r": ov.get("pearson_r"),
            "overall_spearman_rho": ov.get("spearman_rho"),
            "overall_brier": ov.get("brier"),
            "overall_bce_logloss": ov.get("bce_logloss"),
            "overall_ece": ov.get("ece"),
            "tau_best_f1": ov.get("tau_best_f1"),
            "best_f1": ov.get("best_f1"),
            "mcc": ov.get("best_f1_mcc"),
            "tau_youden": ov.get("tau_youden"),
            "youden_f1": ov.get("youden_f1"),
            "youden_mcc": ov.get("youden_mcc"),
            "flood_roc_auc": fl.get("roc_auc"),
            "flood_ap": fl.get("ap"),
            "flood_mse_gp": fl.get("mse_gp"),
            "earthquake_roc_auc": eq.get("roc_auc"),
            "earthquake_ap": eq.get("ap"),
            "tsunami_roc_auc": ts.get("roc_auc"),
            "tsunami_ap": ts.get("ap"),
            "procedural_roc_auc": pr.get("roc_auc"),
            "procedural_ap": pr.get("ap"),
            "canonical_roc_auc": cn.get("roc_auc"),
            "canonical_ap": cn.get("ap"),
            "obs_adj_roc_auc": adj.get("roc_auc"),
            "obs_far_roc_auc": far.get("roc_auc"),
            "latency_per_query_ms": ov.get("latency_mean_ms"),
            "latency_p95_ms": ov.get("latency_p95_ms"),
            "peak_vram_mb": peak_vram,
            "training_time_sec": train_sec,
            "best_epoch": rec.get("best_epoch"),
            "best_val_mse": rec.get("best_val_mse"),
            "checkpoint_path": rec.get("checkpoint_path"),
            "eval_report_path": rec.get("eval_report_path"),
            "eval_summary_path": rec.get("eval_json_path"),
        }
        rows.append(row)
        json_runs[f"{m_type}_k{k}"] = rec

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "run_order": [{"model_type": m, "k_hop": k} for m, k in run_order],
                "runs": json_runs,
            },
            f,
            indent=2,
        )


def run_seal_sweep(
    k_hops: List[int],
    mode: str = "both",
    model_type: str = "seal",
    epochs: int = 25,
    batch_size: int = 128,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-4,
    num_train_graphs: int = 36,
    num_val_graphs: int = 12,
    proc_per_regime: int = 4,
    hidden_dim: int = 64,
    num_layers: int = 3,
    sortpool_k: int = 16,
    heads: int = 4,
    attn_dropout: float = 0.1,
    max_nodes_per_subgraph: Optional[int] = 150,
    auto_scale_batch: bool = True,
    seed: int = 42,
    device: Optional[str] = None,
) -> Dict[Tuple[str, int], Dict[str, Any]]:
    model_type_clean = model_type.strip().lower()
    if model_type_clean == "both":
        model_types = ["seal", "gatv2"]
    elif model_type_clean in ("seal", "gatv2"):
        model_types = [model_type_clean]
    else:
        raise ValueError(f"model_type must be one of 'seal', 'gatv2', or 'both'; got '{model_type}'.")

    seal_dir = os.path.dirname(os.path.abspath(__file__))
    ckpt_dir = os.path.join(seal_dir, "checkpoints")
    results_dir = os.path.join(seal_dir, "results")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    eff_max_nodes = (
        max_nodes_per_subgraph
        if (max_nodes_per_subgraph is not None and max_nodes_per_subgraph > 0)
        else None
    )

    run_order: List[Tuple[str, int]] = [
        (m_type, int(k))
        for m_type in model_types
        for k in k_hops
    ]
    sweep_records: Dict[Tuple[str, int], Dict[str, Any]] = {}

    print("#" * 120)
    print("UNIFIED SEAL / GATv2 ORCHESTRATION RUNNER — MULTI-MODEL & MULTI-k-HOP SPATIAL PREDICTION SWEEP")
    print("#" * 120)
    print(f"Selected Model(s)        : {model_types}")
    print(f"Requested k_hops         : {k_hops}")
    print(f"Execution Mode           : {mode.upper()}")
    print(
        f"Training Hyperparameters : epochs={epochs}, base_batch_size={batch_size}, lr={lr}, "
        f"train_graphs={num_train_graphs}, val_graphs={num_val_graphs}, seed={seed}"
    )
    if "gatv2" in model_types:
        print(f"GATv2 Hyperparameters    : heads={heads}, head_dim={hidden_dim // heads}, attn_dropout={attn_dropout}")
    print(
        f"Hub / Memory Safeguards  : max_nodes_per_subgraph={eff_max_nodes if eff_max_nodes else 'Unbounded'}, "
        f"auto_scale_batch={auto_scale_batch}"
    )
    print(f"Checkpoints Directory    : {ckpt_dir}")
    print(f"Results Directory        : {results_dir}")
    print("#" * 120)

    total_runs = len(run_order)
    for run_idx, (m_type, k) in enumerate(run_order, start=1):
        ckpt_path = os.path.join(ckpt_dir, f"best_{m_type}_k{k}.pt")
        train_metrics_path = os.path.join(ckpt_dir, f"training_metrics_{m_type}_k{k}.json")
        eval_report_txt = os.path.join(results_dir, f"eval_report_{m_type}_k{k}.txt")
        eval_summary_json = os.path.join(results_dir, f"eval_summary_{m_type}_k{k}.json")

        eff_batch_size = _resolve_effective_batch_size(batch_size, k, auto_scale=auto_scale_batch)

        print(
            f"\n>>> [{run_idx}/{total_runs}] STARTING RUN: model_type='{m_type}', k_hop={k} "
            f"(effective_batch_size={eff_batch_size}, max_sub_nodes={eff_max_nodes}) <<<"
        )

        run_info: Dict[str, Any] = {
            "model_type": m_type,
            "k_hop": int(k),
            "status": "OK",
            "checkpoint_path": ckpt_path,
            "train_metrics_path": train_metrics_path,
            "eval_report_path": eval_report_txt,
            "eval_json_path": eval_summary_json,
            "effective_batch_size": eff_batch_size,
            "max_nodes_per_subgraph": eff_max_nodes,
            "trainable_params": None,
            "train_wall_time_sec": None,
            "train_peak_gpu_mem_mb": None,
            "best_epoch": None,
            "best_val_mse": None,
            "eval_results": None,
            "error": None,
        }

        # ---------------------------------------------------------------------
        # Phase 1: Training (if mode in {'train', 'both'})
        # ---------------------------------------------------------------------
        if mode in ("train", "both"):
            _clear_accelerator_memory()
            try:
                _, saved_ckpt, train_summary = train_seal(
                    epochs=epochs,
                    num_train_graphs=num_train_graphs,
                    num_val_graphs=num_val_graphs,
                    batch_size=eff_batch_size,
                    lr=lr,
                    weight_decay=weight_decay,
                    hidden_dim=hidden_dim,
                    num_layers=num_layers,
                    sortpool_k=sortpool_k,
                    k_hop=k,
                    seed=seed,
                    save_dir=ckpt_dir,
                    checkpoint_path=ckpt_path,
                    metrics_path=train_metrics_path,
                    device=device,
                    max_sub_nodes=eff_max_nodes,
                    return_summary=True,
                    model_type=m_type,
                    heads=heads,
                    attn_dropout=attn_dropout,
                )
                run_info["checkpoint_path"] = saved_ckpt
                run_info["trainable_params"] = train_summary.get("trainable_params")
                run_info["train_wall_time_sec"] = train_summary.get("train_wall_time_sec")
                run_info["train_peak_gpu_mem_mb"] = train_summary.get("train_peak_gpu_mem_mb")
                run_info["best_epoch"] = train_summary.get("best_epoch")
                run_info["best_val_mse"] = train_summary.get("best_val_mse")

            except RuntimeError as err:
                is_oom = "out of memory" in str(err).lower()
                if is_oom:
                    print(
                        f"[WARNING] CUDA Out-Of-Memory during {m_type} training at k={k}. "
                        f"Clearing cache and retrying with reduced batch & subgraph cap..."
                    )
                    _clear_accelerator_memory()
                    try:
                        fallback_bs = max(8, eff_batch_size // 2)
                        fallback_nodes = min(eff_max_nodes or 100, 100)
                        _, saved_ckpt, train_summary = train_seal(
                            epochs=epochs,
                            num_train_graphs=num_train_graphs,
                            num_val_graphs=num_val_graphs,
                            batch_size=fallback_bs,
                            lr=lr,
                            weight_decay=weight_decay,
                            hidden_dim=hidden_dim,
                            num_layers=num_layers,
                            sortpool_k=sortpool_k,
                            k_hop=k,
                            seed=seed,
                            save_dir=ckpt_dir,
                            checkpoint_path=ckpt_path,
                            metrics_path=train_metrics_path,
                            device=device,
                            max_sub_nodes=fallback_nodes,
                            return_summary=True,
                            model_type=m_type,
                            heads=heads,
                            attn_dropout=attn_dropout,
                        )
                        run_info["checkpoint_path"] = saved_ckpt
                        run_info["trainable_params"] = train_summary.get("trainable_params")
                        run_info["train_wall_time_sec"] = train_summary.get("train_wall_time_sec")
                        run_info["train_peak_gpu_mem_mb"] = train_summary.get("train_peak_gpu_mem_mb")
                        run_info["best_epoch"] = train_summary.get("best_epoch")
                        run_info["best_val_mse"] = train_summary.get("best_val_mse")
                        run_info["status"] = "OK(Retry)"
                    except Exception as retry_err:
                        run_info["status"] = "OOM_FAIL"
                        run_info["error"] = str(retry_err)
                        print(f"[ERROR] Training retry failed for ({m_type}, k={k}): {retry_err}")
                        sweep_records[(m_type, k)] = run_info
                        _clear_accelerator_memory()
                        continue
                else:
                    run_info["status"] = "TRAIN_ERR"
                    run_info["error"] = str(err)
                    print(f"[ERROR] Training failed for ({m_type}, k={k}): {err}")
                    traceback.print_exc()
                    sweep_records[(m_type, k)] = run_info
                    _clear_accelerator_memory()
                    continue
            except Exception as err:
                run_info["status"] = "TRAIN_ERR"
                run_info["error"] = str(err)
                print(f"[ERROR] Unexpected error during training for ({m_type}, k={k}): {err}")
                traceback.print_exc()
                sweep_records[(m_type, k)] = run_info
                _clear_accelerator_memory()
                continue
        else:
            # In 'eval'-only mode, load existing training metadata if available
            if os.path.exists(train_metrics_path):
                try:
                    with open(train_metrics_path, "r", encoding="utf-8") as f:
                        t_meta = json.load(f)
                    run_info["trainable_params"] = t_meta.get("trainable_params")
                    run_info["train_wall_time_sec"] = t_meta.get("train_wall_time_sec")
                    run_info["train_peak_gpu_mem_mb"] = t_meta.get("train_peak_gpu_mem_mb")
                    run_info["best_epoch"] = t_meta.get("best_epoch")
                    run_info["best_val_mse"] = t_meta.get("best_val_mse")
                except Exception:
                    pass
            if not os.path.exists(ckpt_path):
                fallback_default = os.path.join(ckpt_dir, f"best_{m_type}_model.pt")
                if os.path.exists(fallback_default):
                    print(
                        f"[INFO] {ckpt_path} not found; falling back to {fallback_default} "
                        f"for ({m_type}, k={k}) evaluation."
                    )
                    ckpt_path = fallback_default
                    run_info["checkpoint_path"] = ckpt_path
                else:
                    print(
                        f"[WARNING] No trained checkpoint found at {ckpt_path}; "
                        f"evaluating ({m_type}, k={k}) with initialized weights."
                    )

        # ---------------------------------------------------------------------
        # Phase 2: Evaluation (if mode in {'eval', 'both'})
        # ---------------------------------------------------------------------
        if mode in ("eval", "both"):
            _clear_accelerator_memory()
            try:
                eval_batch_size = max(16, eff_batch_size * 2)
                eval_results = run_diagnostics(
                    checkpoint_path=ckpt_path,
                    num_procedural_per_regime=proc_per_regime,
                    seed=seed + 2000,
                    eval_k_hop=k,
                    device=device,
                    batch_size=eval_batch_size,
                    max_sub_nodes=eff_max_nodes,
                    report_txt_path=eval_report_txt,
                    results_json_path=eval_summary_json,
                    model_type=m_type,
                    heads=heads,
                    attn_dropout=attn_dropout,
                    train_wall_time_sec=run_info["train_wall_time_sec"],
                )
                run_info["eval_results"] = eval_results
            except RuntimeError as err:
                is_oom = "out of memory" in str(err).lower()
                if is_oom:
                    print(
                        f"[WARNING] CUDA Out-Of-Memory during {m_type} evaluation at k={k}. "
                        f"Clearing cache and retrying with smaller batch & subgraph cap..."
                    )
                    _clear_accelerator_memory()
                    try:
                        eval_results = run_diagnostics(
                            checkpoint_path=ckpt_path,
                            num_procedural_per_regime=proc_per_regime,
                            seed=seed + 2000,
                            eval_k_hop=k,
                            device=device,
                            batch_size=32,
                            max_sub_nodes=min(eff_max_nodes or 100, 100),
                            report_txt_path=eval_report_txt,
                            results_json_path=eval_summary_json,
                            model_type=m_type,
                            heads=heads,
                            attn_dropout=attn_dropout,
                            train_wall_time_sec=run_info["train_wall_time_sec"],
                        )
                        run_info["eval_results"] = eval_results
                        run_info["status"] = "OK(Retry)"
                    except Exception as retry_err:
                        run_info["status"] = "EVAL_OOM"
                        run_info["error"] = str(retry_err)
                        print(f"[ERROR] Evaluation retry failed for ({m_type}, k={k}): {retry_err}")
                else:
                    run_info["status"] = "EVAL_ERR"
                    run_info["error"] = str(err)
                    print(f"[ERROR] Evaluation failed for ({m_type}, k={k}): {err}")
                    traceback.print_exc()
            except Exception as err:
                run_info["status"] = "EVAL_ERR"
                run_info["error"] = str(err)
                print(f"[ERROR] Unexpected error during evaluation for ({m_type}, k={k}): {err}")
                traceback.print_exc()

        sweep_records[(m_type, k)] = run_info
        _clear_accelerator_memory()

    # -------------------------------------------------------------------------
    # Phase 3: Cross-Model x Cross-k-Hop Comparison Table & CSV Export
    # -------------------------------------------------------------------------
    comparison_csv_path = os.path.join(results_dir, "comparison_summary.csv")
    comparison_txt_path = os.path.join(results_dir, "comparison_summary.txt")
    comparison_json_path = os.path.join(results_dir, "comparison_summary.json")

    if mode in ("eval", "both") or len(run_order) >= 1:
        print_cross_model_k_comparison_table(
            run_order=run_order,
            sweep_records=sweep_records,
            summary_txt_path=comparison_txt_path,
        )
        save_comparison_csv_and_json(
            run_order=run_order,
            sweep_records=sweep_records,
            csv_path=comparison_csv_path,
            json_path=comparison_json_path,
        )
        print(f"Saved Comparison Summary (CSV)  : {comparison_csv_path}")
        print(f"Saved Comparison Summary (TXT)  : {comparison_txt_path}")
        print(f"Saved Comparison Summary (JSON) : {comparison_json_path}")

    return sweep_records


def parse_args():
    parser = argparse.ArgumentParser(
        description="Unified SEAL & GATv2 Training/Evaluation Runner with Multi-k-Hop Sweep"
    )
    parser.add_argument(
        "--model_type",
        "--model-type",
        dest="model_type",
        type=str,
        choices=["seal", "gatv2", "both"],
        default="seal",
        help="Architecture selection: 'seal' (GINEConv), 'gatv2' (GATv2Conv), or 'both' (default: 'seal')",
    )
    parser.add_argument(
        "--k_hops",
        "--k-hops",
        dest="k_hops",
        type=int,
        nargs="+",
        default=[2],
        help="One or more k-hop subgraph radii to train/evaluate (e.g. --k_hops 2 3 4; default: 2)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["train", "eval", "both"],
        default="both",
        help="Execution mode: 'train', 'eval', or 'both' (default: 'both')",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=25,
        help="Number of training epochs per configuration (default: 25)",
    )
    parser.add_argument(
        "--batch_size",
        "--batch-size",
        dest="batch_size",
        type=int,
        default=128,
        help="Base PyG subgraph batch size (default: 128)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1.5e-3,
        help="Initial learning rate (default: 1.5e-3)",
    )
    parser.add_argument(
        "--weight_decay",
        "--weight-decay",
        dest="weight_decay",
        type=float,
        default=1e-4,
        help="AdamW weight decay (default: 1e-4)",
    )
    parser.add_argument(
        "--num_train_graphs",
        "--train-graphs",
        dest="num_train_graphs",
        type=int,
        default=36,
        help="Number of procedural training graphs per run (default: 36)",
    )
    parser.add_argument(
        "--num_val_graphs",
        "--val-graphs",
        dest="num_val_graphs",
        type=int,
        default=12,
        help="Number of procedural validation graphs per run (default: 12)",
    )
    parser.add_argument(
        "--proc_per_regime",
        "--proc-per-regime",
        dest="proc_per_regime",
        type=int,
        default=4,
        help="Number of held-out procedural graphs per regime during evaluation (default: 4)",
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
        help="SortPooling node count k (default: 16)",
    )
    parser.add_argument(
        "--heads",
        type=int,
        default=4,
        help="Number of attention heads for gatv2 (default: 4; must divide hidden_dim)",
    )
    parser.add_argument(
        "--attn_dropout",
        "--attn-dropout",
        dest="attn_dropout",
        type=float,
        default=0.1,
        help="Attention dropout probability for gatv2 (default: 0.1)",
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
        "--no_auto_scale_batch",
        action="store_true",
        help="Disable automatic batch size scaling for k >= 3",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Compute device ('cuda', 'cpu', or None for auto-detect)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_seal_sweep(
        k_hops=args.k_hops,
        mode=args.mode,
        model_type=args.model_type,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        num_train_graphs=args.num_train_graphs,
        num_val_graphs=args.num_val_graphs,
        proc_per_regime=args.proc_per_regime,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        sortpool_k=args.sortpool_k,
        heads=args.heads,
        attn_dropout=args.attn_dropout,
        max_nodes_per_subgraph=args.max_nodes_per_subgraph,
        auto_scale_batch=not args.no_auto_scale_batch,
        seed=args.seed,
        device=args.device,
    )
