import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from pathlib import Path

import numpy as np
import torch

from data.preprocess_data import make_datasets
from train import train_model


def _run_tune_job(job):
    if job["threads"] is not None:
        torch.set_num_threads(job["threads"])
    cand = job["cand"]
    _, info, _ = train_model(
        cell_type="lstm",
        hidden_size=64,
        W=30,
        R_max=125,
        dropout=cand["dropout"],
        lr=cand["lr"],
        batch_size=cand["batch_size"],
        patience=cand["patience"],
        seed=job["seed"],
        split_seed=job["split_seed"],
        raw_data=job.get("raw_data"),
        device=job["device"],
    )
    return job["order"], {
        "candidate": cand["name"],
        "lr": cand["lr"],
        "dropout": cand["dropout"],
        "batch_size": cand["batch_size"],
        "patience": cand["patience"],
        "seed": job["seed"],
        "best_epoch": info["best_epoch"],
        "epochs_run": info["epochs_run"],
        "val_rmse": info["val_rmse"],
        "val_nasa_mean": info["val_nasa_mean"],
        "train_time_sec": info["train_time_sec"],
    }


def run_tuning(seeds=(0, 1, 2), split_seed=42, results_dir="results", device=None, workers=1, threads=None):
    candidates = [
        {"name": "default", "lr": 1e-3, "dropout": 0.2, "batch_size": 64, "patience": 10},
        {"name": "lr_5e-4", "lr": 5e-4, "dropout": 0.2, "batch_size": 64, "patience": 10},
        {"name": "lr_2e-3", "lr": 2e-3, "dropout": 0.2, "batch_size": 64, "patience": 10},
        {"name": "drop_0.1", "lr": 1e-3, "dropout": 0.1, "batch_size": 64, "patience": 10},
        {"name": "drop_0.3", "lr": 1e-3, "dropout": 0.3, "batch_size": 64, "patience": 10},
        {"name": "bs_32", "lr": 1e-3, "dropout": 0.2, "batch_size": 32, "patience": 10},
        {"name": "bs_128", "lr": 1e-3, "dropout": 0.2, "batch_size": 128, "patience": 10},
        {"name": "pat_15", "lr": 1e-3, "dropout": 0.2, "batch_size": 64, "patience": 15},
    ]

    jobs = []
    order = 0
    for cand in candidates:
        for seed in seeds:
            jobs.append({
                "order": order,
                "cand": cand,
                "seed": seed,
                "split_seed": split_seed,
                "device": device,
                "threads": threads,
            })
            order += 1

    ordered = {}
    if workers <= 1:
        if threads is not None:
            torch.set_num_threads(threads)
        raw_data = make_datasets(W=30, R_max=125, seed=split_seed)
        for job in jobs:
            job["raw_data"] = raw_data
            idx, row = _run_tune_job(job)
            ordered[idx] = row
            print(
                f"{row['candidate']:10s} seed={row['seed']} | val_rmse={row['val_rmse']:.2f} | "
                f"val_nasa_mean={row['val_nasa_mean']:.3f} | ep={row['best_epoch']}/{row['epochs_run']} | "
                f"time={row['train_time_sec']:.1f}s",
                flush=True,
            )
    else:
        worker_threads = threads if threads is not None else 1
        for job in jobs:
            job["threads"] = worker_threads
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(_run_tune_job, job) for job in jobs]
            for fut in as_completed(futures):
                idx, row = fut.result()
                ordered[idx] = row
                print(
                    f"{row['candidate']:10s} seed={row['seed']} | val_rmse={row['val_rmse']:.2f} | "
                    f"val_nasa_mean={row['val_nasa_mean']:.3f} | ep={row['best_epoch']}/{row['epochs_run']} | "
                    f"time={row['train_time_sec']:.1f}s",
                    flush=True,
                )

    rows = [ordered[i] for i in range(len(jobs))]
    summary_rows = []
    print("\n=== Validation Tuning Summary ===")
    for cand in candidates:
        c_rows = [r for r in rows if r["candidate"] == cand["name"]]
        rmses = [r["val_rmse"] for r in c_rows]
        nasas = [r["val_nasa_mean"] for r in c_rows]
        epochs = [r["best_epoch"] for r in c_rows]
        times = [r["train_time_sec"] for r in c_rows]
        summary = {
            "candidate": cand["name"],
            "lr": cand["lr"],
            "dropout": cand["dropout"],
            "batch_size": cand["batch_size"],
            "patience": cand["patience"],
            "val_rmse_mean": float(np.mean(rmses)),
            "val_rmse_std": float(np.std(rmses, ddof=1)) if len(rmses) > 1 else 0.0,
            "val_nasa_mean": float(np.mean(nasas)),
            "val_nasa_std": float(np.std(nasas, ddof=1)) if len(nasas) > 1 else 0.0,
            "best_epoch_mean": float(np.mean(epochs)),
            "train_time_mean": float(np.mean(times)),
        }
        summary_rows.append(summary)
        print(
            f"{cand['name']:10s} | val_rmse={summary['val_rmse_mean']:.2f} +/- {summary['val_rmse_std']:.2f} | "
            f"val_nasa_mean={summary['val_nasa_mean']:.3f} +/- {summary['val_nasa_std']:.3f} | "
            f"best_ep={summary['best_epoch_mean']:.1f} | time={summary['train_time_mean']:.1f}s",
            flush=True,
        )

    Path(results_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(results_dir) / "validation_tuning_runs.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open(Path(results_dir) / "validation_tuning_summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    return summary_rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--threads", type=int, default=None)
    args = parser.parse_args()
    run_tuning(
        seeds=tuple(args.seeds),
        split_seed=args.split_seed,
        results_dir=args.results_dir,
        device=args.device,
        workers=args.workers,
        threads=args.threads,
    )
