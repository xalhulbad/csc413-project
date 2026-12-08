"""
Non-recurrent baselines for C-MAPSS FD001 RUL estimation.

These put the recurrent models from train.py in context. Every baseline uses the same
data pipeline, engine split, capped training target, and test protocol (final window of
each test engine, scored against uncapped labels) as the default LSTM (W=30, R_max=125):

    constant        predicts the mean capped training target for every window
    linear_last     least-squares regression on the 14 sensors of the final cycle only
    linear_window   ridge regression on the flattened window (W x 14 features);
                    the ridge strength is chosen on the validation engines
    mlp_window      fully connected network on the flattened window, trained with the
                    same optimizer settings and early stopping as the recurrent models

Writes results/baselines.csv and results/baseline_predictions.csv.

    python baselines.py
"""

import argparse
import copy
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from data.preprocess_data import make_datasets
from evaluate import mean_std, nasa_per_engine
from train import count_parameters, evaluate, resolve_device, set_seed, to_tensor

RIDGE_LAMBDAS = (0.0, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)


def score(y_pred, y_true):
    """RMSE, summed NASA score, and mean signed error (prediction minus truth), in cycles."""
    diff = np.asarray(y_pred, dtype=np.float64) - np.asarray(y_true, dtype=np.float64)
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    nasa = float(np.sum(nasa_per_engine(y_pred, y_true)))
    return rmse, nasa, float(np.mean(diff))


def fit_ridge(X, y, lam):
    """Closed-form ridge regression with an unpenalized intercept."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x_mean, y_mean = X.mean(axis=0), y.mean()
    Xc = X - x_mean
    gram = Xc.T @ Xc + lam * np.eye(X.shape[1])
    weights = np.linalg.lstsq(gram, Xc.T @ (y - y_mean), rcond=None)[0]
    return weights, float(y_mean - x_mean @ weights)


def predict_linear(X, weights, intercept):
    return np.asarray(X, dtype=np.float64) @ weights + intercept


class WindowMLP(nn.Module):
    """Fully connected network over the flattened window: (W * 14) -> hidden -> 32 -> 1."""

    def __init__(self, window, n_sensors=14, hidden_size=128, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(window * n_sensors, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_mlp(ds, seed, hidden_size, dropout, lr, batch_size, max_epochs, patience, grad_clip, device):
    """Train WindowMLP with the same recipe as train.train_model (Adam, MSE on z = y / R_max)."""
    set_seed(seed)
    r_max = ds["R_max"]
    X_train, y_train = to_tensor(ds["X_train"]), to_tensor(ds["y_train"])
    X_val, y_val = to_tensor(ds["X_val"]), to_tensor(ds["y_val"])

    loader_gen = torch.Generator()
    loader_gen.manual_seed(seed)
    loader = DataLoader(
        TensorDataset(X_train, y_train / r_max),
        batch_size=batch_size,
        shuffle=True,
        generator=loader_gen,
    )

    model = WindowMLP(ds["W"], X_train.shape[-1], hidden_size, dropout).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_mse = float("inf")
    best_weights = copy.deepcopy(model.state_dict())
    best_epoch = 0
    epochs_no_improve = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        for x_batch, z_batch in loader:
            x_batch, z_batch = x_batch.to(device), z_batch.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x_batch), z_batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()

        _, _, y_val_pred = evaluate(model, X_val, y_val, r_max, device)
        val_mse = criterion(y_val_pred / r_max, y_val / r_max).item()
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_weights = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
        if epochs_no_improve >= patience:
            break

    model.load_state_dict(best_weights)
    return model, best_epoch


def run_baselines(
    W=30,
    R_max=125,
    seeds=(0, 1, 2, 3, 4),
    split_seed=42,
    hidden_size=128,
    dropout=0.2,
    lr=1e-3,
    batch_size=64,
    max_epochs=100,
    patience=10,
    grad_clip=1.0,
    results_dir="results",
    device=None,
):
    device = resolve_device(device)
    ds = make_datasets(W=W, R_max=R_max, seed=split_seed)
    X_train, y_train = ds["X_train"], ds["y_train"]
    X_val, y_val = ds["X_val"], ds["y_val"]
    X_test, y_test = ds["X_test"], ds["y_test"]
    n_features = X_train.shape[-1]

    rows = []
    test_preds = {}

    def add_row(name, description, num_params, val_runs, test_runs, extra=""):
        val_m, val_s = mean_std([r[0] for r in val_runs])
        rmse_m, rmse_s = mean_std([r[0] for r in test_runs])
        nasa_m, nasa_s = mean_std([r[1] for r in test_runs])
        bias_m, bias_s = mean_std([r[2] for r in test_runs])
        rows.append({
            "baseline": name,
            "description": description,
            "W": W,
            "R_max": R_max,
            "num_params": num_params,
            "n_runs": len(test_runs),
            "val_rmse_mean": val_m,
            "val_rmse_std": val_s,
            "test_rmse_mean": rmse_m,
            "test_rmse_std": rmse_s,
            "test_nasa_mean": nasa_m,
            "test_nasa_std": nasa_s,
            "test_bias_mean": bias_m,
            "test_bias_std": bias_s,
            "notes": extra,
        })
        print(
            f"{name:14s} params={num_params:6d}  val_rmse={val_m:6.2f}  "
            f"test_rmse={rmse_m:6.2f} +/- {rmse_s:4.2f}  test_nasa={nasa_m:8.1f} +/- {nasa_s:6.1f}  "
            f"bias={bias_m:+6.2f}  {extra}",
            flush=True,
        )

    # 1. Constant prediction: mean capped training target.
    const = float(np.mean(y_train))
    test_preds["constant"] = np.full(len(y_test), const)
    add_row(
        "constant",
        "Mean capped training target for every window",
        1,
        [score(np.full(len(y_val), const), y_val)],
        [score(test_preds["constant"], y_test)],
        extra=f"prediction={const:.1f} cycles",
    )

    # 2. Linear regression on the final cycle only (no temporal context).
    w_last, b_last = fit_ridge(X_train[:, -1, :], y_train, 0.0)
    test_preds["linear_last"] = predict_linear(X_test[:, -1, :], w_last, b_last)
    add_row(
        "linear_last",
        "Least squares on the 14 sensors of the final cycle",
        n_features + 1,
        [score(predict_linear(X_val[:, -1, :], w_last, b_last), y_val)],
        [score(test_preds["linear_last"], y_test)],
    )

    # 3. Ridge regression on the flattened window; strength chosen on validation engines.
    flat_train = X_train.reshape(len(X_train), -1)
    flat_val = X_val.reshape(len(X_val), -1)
    flat_test = X_test.reshape(len(X_test), -1)
    best = None
    for lam in RIDGE_LAMBDAS:
        weights, intercept = fit_ridge(flat_train, y_train, lam)
        val_score = score(predict_linear(flat_val, weights, intercept), y_val)
        if best is None or val_score[0] < best["val"][0]:
            best = {"lam": lam, "weights": weights, "intercept": intercept, "val": val_score}
    test_preds["linear_window"] = predict_linear(flat_test, best["weights"], best["intercept"])
    add_row(
        "linear_window",
        "Ridge regression on the flattened window",
        flat_train.shape[1] + 1,
        [best["val"]],
        [score(test_preds["linear_window"], y_test)],
        extra=f"ridge lambda={best['lam']:g} (chosen on validation)",
    )

    # 4. Fully connected network on the flattened window, one run per seed.
    val_runs, test_runs, seed_preds, best_epochs = [], [], [], []
    num_params = 0
    for seed in seeds:
        model, best_epoch = train_mlp(
            ds, seed, hidden_size, dropout, lr, batch_size, max_epochs, patience, grad_clip, device
        )
        num_params = count_parameters(model)
        val_rmse, val_nasa, _ = evaluate(model, X_val, y_val, R_max, device)
        _, _, y_test_pred = evaluate(model, X_test, y_test, R_max, device)
        pred = np.asarray(y_test_pred.tolist())
        val_runs.append((val_rmse, val_nasa, 0.0))
        test_runs.append(score(pred, y_test))
        seed_preds.append(pred)
        best_epochs.append(best_epoch)
        print(
            f"  mlp_window seed {seed}: val_rmse={val_rmse:.2f}, "
            f"test_rmse={test_runs[-1][0]:.2f}, best_epoch={best_epoch}",
            flush=True,
        )
    test_preds["mlp_window"] = np.mean(np.stack(seed_preds), axis=0)
    add_row(
        "mlp_window",
        f"Fully connected {W * n_features}-{hidden_size}-32-1 network on the flattened window",
        num_params,
        val_runs,
        test_runs,
        extra=f"mean best epoch={np.mean(best_epochs):.1f}",
    )

    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "baselines.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with open(out_dir / "baseline_predictions.csv", "w", newline="") as f:
        names = list(test_preds.keys())
        writer = csv.writer(f)
        writer.writerow(["unit", "true_rul"] + [f"pred_{n}" for n in names])
        for idx in range(len(y_test)):
            writer.writerow(
                [idx + 1, float(y_test[idx])] + [float(test_preds[n][idx]) for n in names]
            )

    print(f"Saved {out_dir / 'baselines.csv'} and {out_dir / 'baseline_predictions.csv'}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--W", type=int, default=30)
    parser.add_argument("--R-max", type=int, default=125)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()
    run_baselines(
        W=args.W,
        R_max=args.R_max,
        seeds=tuple(args.seeds),
        split_seed=args.split_seed,
        hidden_size=args.hidden_size,
        results_dir=args.results_dir,
        device=args.device,
    )
