import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np
import torch

from data.preprocess_data import make_datasets
from model import RULPredictor
from train import (
    ALIGNED_START_CYCLE,
    compute_metrics,
    config_name,
    count_parameters,
    evaluate,
    experiment_configs,
    resolve_device,
    run_name,
    to_tensor,
)

PUBLISHED_BASELINES = [
    ("Standard LSTM (Tang, 2026)", 14.53),
    ("CAELSTM (Elsherif et al., 2025)", 14.44),
    ("Transformer + LSTM (Chen, 2024)", 13.14),
    ("GAN + CNN-LSTM (Tang, 2026)", 12.15),
]

RUL_BINS = [
    ("<=50", 0.0, 50.0),
    ("51-100", 50.0, 100.0),
    ("101-125", 100.0, 125.0),
    (">125", 125.0, float("inf")),
]


def measure_inference_ms(model, X_test, device, warmup=3, repeats=20):
    X_dev = to_tensor(X_test).to(device)
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            model(X_dev)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(repeats):
            model(X_dev)
        if device.type == "cuda":
            torch.cuda.synchronize()
    return 1000.0 * (time.perf_counter() - t0) / repeats


def nasa_per_engine(y_pred, y_true):
    diff = np.asarray(y_pred, dtype=np.float64) - np.asarray(y_true, dtype=np.float64)
    return np.where(diff < 0.0, np.exp(-diff / 13.0) - 1.0, np.exp(diff / 10.0) - 1.0)


def load_checkpoint_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = RULPredictor(
        cell_type=ckpt["cell_type"],
        input_size=14,
        hidden_size=ckpt["hidden_size"],
        num_layers=ckpt.get("num_layers", 2),
        dropout=ckpt.get("dropout", 0.2),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def mean_std(values):
    arr = np.asarray(values, dtype=np.float64)
    m = float(np.mean(arr))
    s = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return m, s


def evaluate_all(
    seeds=(0, 1, 2, 3, 4),
    split_seed=42,
    ckpt_dir="checkpoints",
    results_dir="results",
    device=None,
    threads=1,
):
    if threads is not None:
        torch.set_num_threads(threads)
    device = resolve_device(device)
    configs = experiment_configs()
    dataset_cache = {}

    run_rows = []
    summary_rows = []
    pred_rows = []
    regime_rows = []

    for cfg in configs:
        key = (cfg["W"], cfg["R_max"])
        if key not in dataset_cache:
            dataset_cache[key] = make_datasets(W=cfg["W"], R_max=cfg["R_max"], seed=split_seed)
        ds = dataset_cache[key]

        X_val = to_tensor(ds["X_val"])
        y_val = to_tensor(ds["y_val"])
        aligned_mask = torch.from_numpy(ds["val_window_cycles"] >= ALIGNED_START_CYCLE)
        X_test = to_tensor(ds["X_test"])
        y_test = to_tensor(ds["y_test"])
        y_test_np = y_test.numpy()

        cname = config_name(cfg)
        cfg_runs = []
        seed_preds = []

        for seed in seeds:
            rname = run_name(cfg, seed)
            ckpt_path = os.path.join(ckpt_dir, f"{rname}.pt")
            if not os.path.exists(ckpt_path):
                raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

            model, ckpt = load_checkpoint_model(ckpt_path, device)
            num_params = ckpt.get("num_params", count_parameters(model))

            val_rmse, val_nasa, y_val_pred = evaluate(model, X_val, y_val, cfg["R_max"], device)
            val_nasa_mean = val_nasa / len(y_val)
            val_rmse_aligned, val_nasa_aligned = compute_metrics(
                y_val_pred[aligned_mask], y_val[aligned_mask]
            )
            val_nasa_mean_aligned = val_nasa_aligned / int(aligned_mask.sum().item())

            test_rmse, test_nasa, y_test_pred = evaluate(model, X_test, y_test, cfg["R_max"], device)
            infer_ms = measure_inference_ms(model, X_test, device)

            pred_np = y_test_pred.numpy()
            seed_preds.append(pred_np)
            diff = pred_np - y_test_np

            row = {
                "config": cname,
                "cell_type": cfg["cell_type"],
                "hidden_size": cfg["hidden_size"],
                "W": cfg["W"],
                "R_max": cfg["R_max"],
                "seed": seed,
                "num_params": num_params,
                "best_epoch": ckpt.get("best_epoch", 0),
                "epochs_run": ckpt.get("epochs_run", len(ckpt.get("history", {}).get("train_mse", []))),
                "train_time_sec": ckpt.get("train_time_sec", float("nan")),
                "sec_per_epoch": ckpt.get("sec_per_epoch", float("nan")),
                "infer_ms": infer_ms,
                "val_rmse": val_rmse,
                "val_nasa_mean": val_nasa_mean,
                "val_rmse_aligned": val_rmse_aligned,
                "val_nasa_mean_aligned": val_nasa_mean_aligned,
                "test_rmse": test_rmse,
                "test_nasa": test_nasa,
                "test_mae": float(np.mean(np.abs(diff))),
                "test_bias": float(np.mean(diff)),
                "early_count": int(np.sum(diff < 0.0)),
                "late_count": int(np.sum(diff >= 0.0)),
                "max_early_err": float(np.min(diff)),
                "max_late_err": float(np.max(diff)),
                "min_pred": float(np.min(pred_np)),
                "max_pred": float(np.max(pred_np)),
                "neg_pred_count": int(np.sum(pred_np < 0.0)),
            }
            cfg_runs.append(row)
            run_rows.append(row)

        summary = {
            "config": cname,
            "cell_type": cfg["cell_type"],
            "hidden_size": cfg["hidden_size"],
            "W": cfg["W"],
            "R_max": cfg["R_max"],
            "num_params": cfg_runs[0]["num_params"],
        }
        for metric in (
            "test_rmse",
            "test_nasa",
            "test_mae",
            "test_bias",
            "val_rmse",
            "val_rmse_aligned",
            "val_nasa_mean_aligned",
            "best_epoch",
            "epochs_run",
            "train_time_sec",
            "sec_per_epoch",
            "infer_ms",
            "late_count",
            "neg_pred_count",
        ):
            m, s = mean_std([r[metric] for r in cfg_runs])
            summary[f"{metric}_mean"] = m
            summary[f"{metric}_std"] = s
        summary_rows.append(summary)

        preds_mat = np.stack(seed_preds, axis=0)
        nasa_mat = np.stack([nasa_per_engine(p, y_test_np) for p in seed_preds], axis=0)
        pred_mean = np.mean(preds_mat, axis=0)
        pred_std = np.std(preds_mat, axis=0, ddof=1) if len(seeds) > 1 else np.zeros_like(pred_mean)
        nasa_mean = np.mean(nasa_mat, axis=0)

        for idx in range(len(y_test_np)):
            prow = {
                "config": cname,
                "unit": idx + 1,
                "true_rul": float(y_test_np[idx]),
                "pred_mean": float(pred_mean[idx]),
                "pred_std": float(pred_std[idx]),
                "error_mean": float(pred_mean[idx] - y_test_np[idx]),
                "nasa_mean": float(nasa_mean[idx]),
            }
            for s_idx, seed in enumerate(seeds):
                prow[f"pred_seed{seed}"] = float(preds_mat[s_idx, idx])
            pred_rows.append(prow)

        if cfg["cell_type"] == "lstm" and cfg["hidden_size"] == 64 and cfg["W"] == 30:
            for label, lo, hi in RUL_BINS:
                if lo == 0.0:
                    mask = (y_test_np >= lo) & (y_test_np <= hi)
                else:
                    mask = (y_test_np > lo) & (y_test_np <= hi)
                bin_rmses, bin_biases, bin_nasas = [], [], []
                for p in seed_preds:
                    d = p[mask] - y_test_np[mask]
                    bin_rmses.append(float(np.sqrt(np.mean(d ** 2))))
                    bin_biases.append(float(np.mean(d)))
                    bin_nasas.append(float(np.sum(nasa_per_engine(p[mask], y_test_np[mask]))))
                rm_m, rm_s = mean_std(bin_rmses)
                bi_m, bi_s = mean_std(bin_biases)
                na_m, na_s = mean_std(bin_nasas)
                regime_rows.append({
                    "config": cname,
                    "R_max": cfg["R_max"],
                    "rul_bin": label,
                    "n_engines": int(np.sum(mask)),
                    "rmse_mean": rm_m,
                    "rmse_std": rm_s,
                    "bias_mean": bi_m,
                    "bias_std": bi_s,
                    "nasa_mean": na_m,
                    "nasa_std": na_s,
                })

    Path(results_dir).mkdir(parents=True, exist_ok=True)
    for fname, data_rows in (
        ("test_runs.csv", run_rows),
        ("summary.csv", summary_rows),
        ("test_predictions.csv", pred_rows),
        ("cap_regime_errors.csv", regime_rows),
    ):
        out_path = Path(results_dir) / fname
        with open(out_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data_rows[0].keys()))
            writer.writeheader()
            writer.writerows(data_rows)

    print("\n=== Test Results Summary (mean +/- std across seeds) ===")
    header = (
        f"{'Config':22s} | {'Params':>6s} | {'Test RMSE':>14s} | {'Test NASA S':>16s} | "
        f"{'Val RMSE*':>12s} | {'Ep':>5s} | {'Train(s)':>9s} | {'Inf(ms)':>7s}"
    )
    print(header)
    print("-" * len(header))
    for s in summary_rows:
        print(
            f"{s['config']:22s} | {s['num_params']:6d} | "
            f"{s['test_rmse_mean']:5.2f} +/- {s['test_rmse_std']:4.2f} | "
            f"{s['test_nasa_mean']:6.1f} +/- {s['test_nasa_std']:5.1f} | "
            f"{s['val_rmse_aligned_mean']:5.2f} +/- {s['val_rmse_aligned_std']:4.2f} | "
            f"{s['best_epoch_mean']:5.1f} | {s['train_time_sec_mean']:9.1f} | "
            f"{s['infer_ms_mean']:7.2f}"
        )
    print("* Val RMSE computed on cycle-aligned validation windows (cycle >= 30).")

    print("\n=== Published FD001 Reference Points (Test RMSE) ===")
    for name, rmse in PUBLISHED_BASELINES:
        print(f"  {name:36s}: {rmse:.2f}")

    return summary_rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    evaluate_all(
        seeds=tuple(args.seeds),
        split_seed=args.split_seed,
        ckpt_dir=args.ckpt_dir,
        results_dir=args.results_dir,
        device=args.device,
        threads=args.threads,
    )
