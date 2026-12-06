import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import csv
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from data.preprocess_data import make_datasets
from model import RULPredictor

ALIGNED_START_CYCLE = 30

SUMMARY_FIELDS = (
    "cell_type",
    "hidden_size",
    "W",
    "R_max",
    "dropout",
    "lr",
    "batch_size",
    "patience",
    "grad_clip",
    "seed",
    "split_seed",
    "num_params",
    "best_epoch",
    "epochs_run",
    "train_time_sec",
    "sec_per_epoch",
    "val_rmse",
    "val_nasa_mean",
    "val_rmse_aligned",
    "val_nasa_mean_aligned",
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def to_tensor(arr):
    if isinstance(arr, torch.Tensor):
        return arr.to(dtype=torch.float32)
    return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def resolve_device(device=None):
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def compute_metrics(y_pred, y_true):
    diff = (y_pred - y_true).to(dtype=torch.float64)
    rmse = torch.sqrt(torch.mean(diff ** 2)).item()

    nasa_terms = torch.where(
        diff < 0,
        torch.exp(-diff / 13.0) - 1.0,
        torch.exp(diff / 10.0) - 1.0,
    )
    nasa_score = torch.sum(nasa_terms).item()
    return rmse, nasa_score


def evaluate(model, X, y_cycles, R_max, device, batch_size=512):
    X_t = to_tensor(X)
    y_t = to_tensor(y_cycles)

    model.eval()
    preds = []
    with torch.no_grad():
        for start in range(0, len(X_t), batch_size):
            batch = X_t[start : start + batch_size].to(device)
            preds.append(model(batch).cpu())
    z_hat = torch.cat(preds, dim=0)
    y_pred = R_max * z_hat
    rmse, nasa_score = compute_metrics(y_pred, y_t)
    return rmse, nasa_score, y_pred


def experiment_configs():
    configs = []
    for cell in ("rnn", "gru", "lstm"):
        for w in (10, 20, 30):
            configs.append({"cell_type": cell, "hidden_size": 64, "W": w, "R_max": 125})

    configs.append({"cell_type": "rnn", "hidden_size": 128, "W": 30, "R_max": 125})

    for r_max in (100, 150):
        configs.append({"cell_type": "lstm", "hidden_size": 64, "W": 30, "R_max": r_max})
    return configs


def config_name(cfg):
    return f"{cfg['cell_type']}_H{cfg['hidden_size']}_W{cfg['W']}_R{cfg['R_max']}"


def run_name(cfg, seed):
    return f"{config_name(cfg)}_seed{seed}"


def _prepare_data(raw_data):
    return {
        "X_train": to_tensor(raw_data["X_train"]),
        "y_train": to_tensor(raw_data["y_train"]),
        "X_val": to_tensor(raw_data["X_val"]),
        "y_val": to_tensor(raw_data["y_val"]),
        "y_val_uncapped": to_tensor(raw_data["y_val_uncapped"]),
        "val_window_units": raw_data["val_window_units"],
        "val_window_cycles": raw_data["val_window_cycles"],
        "X_test": to_tensor(raw_data["X_test"]),
        "y_test": to_tensor(raw_data["y_test"]),
        "R_max": raw_data["R_max"],
    }


def train_model(
    cell_type="lstm",
    hidden_size=64,
    W=30,
    R_max=125,
    num_layers=2,
    dropout=0.2,
    lr=1e-3,
    batch_size=64,
    max_epochs=100,
    patience=10,
    grad_clip=1.0,
    seed=0,
    split_seed=42,
    save_path=None,
    raw_data=None,
    device=None,
):
    set_seed(seed)
    device = resolve_device(device)

    if raw_data is None:
        raw_data = make_datasets(W=W, R_max=R_max, seed=split_seed)
    data = _prepare_data(raw_data)

    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]

    loader_gen = torch.Generator()
    loader_gen.manual_seed(seed)
    train_loader = DataLoader(
        TensorDataset(X_train, y_train / R_max),
        batch_size=batch_size,
        shuffle=True,
        generator=loader_gen,
    )

    model = RULPredictor(
        cell_type=cell_type,
        input_size=X_train.shape[-1],
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
    ).to(device)
    num_params = count_parameters(model)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_loss = float("inf")
    best_weights = copy.deepcopy(model.state_dict())
    best_epoch = 0
    epochs_no_improve = 0
    epochs_run = 0
    history = {
        "train_mse": [],
        "val_mse": [],
        "val_rmse": [],
        "val_nasa_mean": [],
    }

    t_start = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        epochs_run = epoch
        model.train()
        total_loss = 0.0

        for x_batch, z_batch in train_loader:
            x_batch, z_batch = x_batch.to(device), z_batch.to(device)

            optimizer.zero_grad()
            z_pred = model(x_batch)
            loss = criterion(z_pred, z_batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()

            total_loss += loss.item() * len(x_batch)

        train_mse = total_loss / len(X_train)

        val_rmse, val_nasa, y_val_pred = evaluate(model, X_val, y_val, R_max, device)
        val_mse = criterion(y_val_pred / R_max, y_val / R_max).item()
        val_nasa_mean = val_nasa / len(y_val)

        history["train_mse"].append(train_mse)
        history["val_mse"].append(val_mse)
        history["val_rmse"].append(val_rmse)
        history["val_nasa_mean"].append(val_nasa_mean)

        if val_mse < best_val_loss:
            best_val_loss = val_mse
            best_weights = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= patience:
            break

    train_time_sec = time.perf_counter() - t_start
    model.load_state_dict(best_weights)

    val_rmse, val_nasa, y_val_pred = evaluate(model, X_val, y_val, R_max, device)
    val_nasa_mean = val_nasa / len(y_val)

    aligned_mask = torch.from_numpy(data["val_window_cycles"] >= ALIGNED_START_CYCLE)
    val_rmse_aligned, val_nasa_aligned = compute_metrics(
        y_val_pred[aligned_mask], y_val[aligned_mask]
    )
    val_nasa_mean_aligned = val_nasa_aligned / int(aligned_mask.sum().item())

    run_info = {
        "cell_type": cell_type,
        "hidden_size": hidden_size,
        "W": W,
        "R_max": R_max,
        "num_layers": num_layers,
        "dropout": dropout,
        "lr": lr,
        "batch_size": batch_size,
        "max_epochs": max_epochs,
        "patience": patience,
        "grad_clip": grad_clip,
        "seed": seed,
        "split_seed": split_seed,
        "num_params": num_params,
        "best_epoch": best_epoch,
        "epochs_run": epochs_run,
        "train_time_sec": train_time_sec,
        "sec_per_epoch": train_time_sec / max(epochs_run, 1),
        "val_rmse": val_rmse,
        "val_nasa_mean": val_nasa_mean,
        "val_rmse_aligned": val_rmse_aligned,
        "val_nasa_mean_aligned": val_nasa_mean_aligned,
        "history": history,
    }

    if save_path is not None:
        save_dir = os.path.dirname(save_path)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        torch.save({**run_info, "state_dict": model.state_dict()}, save_path)

    return model, run_info, data


def _run_single_job(job):
    if job["threads"] is not None:
        torch.set_num_threads(job["threads"])

    cfg = job["cfg"]
    seed = job["seed"]
    name = run_name(cfg, seed)
    ckpt_path = os.path.join(job["ckpt_dir"], f"{name}.pt")

    if job["skip_existing"] and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        row = {k: ckpt[k] for k in SUMMARY_FIELDS}
        return job["order"], name, row, True

    _, info, _ = train_model(
        cell_type=cfg["cell_type"],
        hidden_size=cfg["hidden_size"],
        W=cfg["W"],
        R_max=cfg["R_max"],
        dropout=job["dropout"],
        lr=job["lr"],
        batch_size=job["batch_size"],
        max_epochs=job["max_epochs"],
        patience=job["patience"],
        grad_clip=job["grad_clip"],
        seed=seed,
        split_seed=job["split_seed"],
        save_path=ckpt_path,
        raw_data=job.get("raw_data"),
        device=job["device"],
    )
    row = {k: info[k] for k in SUMMARY_FIELDS}
    return job["order"], name, row, False


def run_experiments(
    seeds=(0, 1, 2, 3, 4),
    dropout=0.2,
    lr=1e-3,
    batch_size=64,
    max_epochs=100,
    patience=10,
    grad_clip=1.0,
    split_seed=42,
    ckpt_dir="checkpoints",
    results_dir="results",
    skip_existing=False,
    device=None,
    workers=1,
    threads=None,
):
    configs = experiment_configs()
    jobs = []
    order = 0
    for cfg in configs:
        for seed in seeds:
            jobs.append({
                "order": order,
                "cfg": cfg,
                "seed": seed,
                "dropout": dropout,
                "lr": lr,
                "batch_size": batch_size,
                "max_epochs": max_epochs,
                "patience": patience,
                "grad_clip": grad_clip,
                "split_seed": split_seed,
                "ckpt_dir": ckpt_dir,
                "skip_existing": skip_existing,
                "device": device,
                "threads": threads,
            })
            order += 1

    ordered_results = {}
    if workers <= 1:
        if threads is not None:
            torch.set_num_threads(threads)
        dataset_cache = {}
        for job in jobs:
            key = (job["cfg"]["W"], job["cfg"]["R_max"])
            if key not in dataset_cache:
                dataset_cache[key] = make_datasets(
                    W=job["cfg"]["W"], R_max=job["cfg"]["R_max"], seed=split_seed
                )
            job["raw_data"] = dataset_cache[key]
            idx, name, row, skipped = _run_single_job(job)
            ordered_results[idx] = row
            tag = "[skip] " if skipped else ""
            print(
                f"{tag}{name}: val_rmse={row['val_rmse']:.2f}, "
                f"val_nasa_mean={row['val_nasa_mean']:.3f}, "
                f"best_ep={row['best_epoch']}/{row['epochs_run']}, "
                f"time={row['train_time_sec']:.1f}s",
                flush=True,
            )
    else:
        worker_threads = threads if threads is not None else 1
        for job in jobs:
            job["threads"] = worker_threads
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(_run_single_job, job) for job in jobs]
            for fut in as_completed(futures):
                idx, name, row, skipped = fut.result()
                ordered_results[idx] = row
                tag = "[skip] " if skipped else ""
                print(
                    f"{tag}{name}: val_rmse={row['val_rmse']:.2f}, "
                    f"val_nasa_mean={row['val_nasa_mean']:.3f}, "
                    f"best_ep={row['best_epoch']}/{row['epochs_run']}, "
                    f"time={row['train_time_sec']:.1f}s",
                    flush=True,
                )

    rows = [ordered_results[i] for i in range(len(jobs))]
    Path(results_dir).mkdir(parents=True, exist_ok=True)
    out_csv = Path(results_dir) / "train_runs.csv"
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(SUMMARY_FIELDS))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved training summary to {out_csv}", flush=True)
    return rows


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--threads", type=int, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_experiments(
        seeds=tuple(args.seeds),
        dropout=args.dropout,
        lr=args.lr,
        batch_size=args.batch_size,
        max_epochs=args.max_epochs,
        patience=args.patience,
        grad_clip=args.grad_clip,
        split_seed=args.split_seed,
        ckpt_dir=args.ckpt_dir,
        results_dir=args.results_dir,
        skip_existing=args.skip_existing,
        device=args.device,
        workers=args.workers,
        threads=args.threads,
    )
