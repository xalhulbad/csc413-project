"""
Implements model training with Adam, gradient clipping, and early stopping, along with
RMSE and asymmetric NASA score evaluation and the Section 4 experiment grid for the
C-MAPSS FD001 RUL models defined in model.py.
"""

import copy
import os
import random
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from data.preprocess_data import make_datasets
from model import RULPredictor


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def to_tensor(arr):
    """Convert a NumPy array or tensor to a float32 PyTorch tensor without NumPy bridge."""
    if isinstance(arr, torch.Tensor):
        return arr.to(dtype=torch.float32)
    return torch.tensor(arr.tolist(), dtype=torch.float32)


def compute_metrics(y_pred, y_true):
    """Compute RMSE and the asymmetric NASA score in cycles."""
    diff = y_pred - y_true
    rmse = torch.sqrt(torch.mean(diff ** 2)).item()

    nasa_terms = torch.where(
        diff < 0,
        torch.exp(-diff / 13.0) - 1.0,
        torch.exp(diff / 10.0) - 1.0,
    )
    nasa_score = torch.sum(nasa_terms).item()
    return rmse, nasa_score


def evaluate(model, X, y_cycles, R_max, device):
    """Return (rmse, nasa_score, y_pred_cycles) on a dataset split."""
    X = to_tensor(X)
    y_cycles = to_tensor(y_cycles)

    model.eval()
    with torch.no_grad():
        z_hat = model(X.to(device)).cpu()
    y_pred = R_max * z_hat
    rmse, nasa_score = compute_metrics(y_pred, y_cycles)
    return rmse, nasa_score, y_pred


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
):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Keep split_seed fixed so every model is validated on the same 20 engines
    raw_data = make_datasets(W=W, R_max=R_max, seed=split_seed)
    data = {
        "X_train": to_tensor(raw_data["X_train"]),
        "y_train": to_tensor(raw_data["y_train"]),
        "X_val": to_tensor(raw_data["X_val"]),
        "y_val": to_tensor(raw_data["y_val"]),
        "X_test": to_tensor(raw_data["X_test"]),
        "y_test": to_tensor(raw_data["y_test"]),
        "R_max": raw_data["R_max"],
    }
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]

    # Normalize targets to z_t = y_t / R_max in [0, 1]
    train_loader = DataLoader(
        TensorDataset(X_train, y_train / R_max),
        batch_size=batch_size,
        shuffle=True,
    )

    model = RULPredictor(
        cell_type=cell_type,
        input_size=X_train.shape[-1],
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_loss = float("inf")
    best_weights = None
    best_epoch = 0
    epochs_no_improve = 0
    history = {"train_mse": [], "val_mse": [], "val_rmse": [], "val_nasa": []}

    for epoch in range(1, max_epochs + 1):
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

        # Validation pass
        model.eval()
        with torch.no_grad():
            z_val_pred = model(X_val.to(device)).cpu()
            val_mse = criterion(z_val_pred, y_val / R_max).item()

        val_rmse, val_nasa = compute_metrics(R_max * z_val_pred, y_val)

        history["train_mse"].append(train_mse)
        history["val_mse"].append(val_mse)
        history["val_rmse"].append(val_rmse)
        history["val_nasa"].append(val_nasa)

        if val_mse < best_val_loss:
            best_val_loss = val_mse
            best_weights = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= patience:
            break

    model.load_state_dict(best_weights)

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save(
            {
                "cell_type": cell_type,
                "hidden_size": hidden_size,
                "W": W,
                "R_max": R_max,
                "num_layers": num_layers,
                "dropout": dropout,
                "seed": seed,
                "best_epoch": best_epoch,
                "state_dict": model.state_dict(),
                "history": history,
            },
            save_path,
        )

    return model, history, data


def run_experiments():
    """Run all 12 configurations x 5 seeds described in Section 4."""
    configs = []

    # 3 cell types x 3 window lengths at H=64, R_max=125 (9 configs)
    for cell in ["rnn", "gru", "lstm"]:
        for w in [10, 20, 30]:
            configs.append({"cell_type": cell, "hidden_size": 64, "W": w, "R_max": 125})

    # Capacity-matched Elman RNN at H=128 (1 config)
    configs.append({"cell_type": "rnn", "hidden_size": 128, "W": 30, "R_max": 125})

    # Varying R_max on default LSTM (2 configs)
    for r_max in [100, 150]:
        configs.append({"cell_type": "lstm", "hidden_size": 64, "W": 30, "R_max": r_max})

    for cfg in configs:
        for seed in range(5):
            name = f"{cfg['cell_type']}_H{cfg['hidden_size']}_W{cfg['W']}_R{cfg['R_max']}_seed{seed}"
            ckpt_path = f"checkpoints/{name}.pt"

            model, _, data = train_model(
                cell_type=cfg["cell_type"],
                hidden_size=cfg["hidden_size"],
                W=cfg["W"],
                R_max=cfg["R_max"],
                seed=seed,
                save_path=ckpt_path,
            )
            val_rmse, val_nasa, _ = evaluate(
                model,
                data["X_val"],
                data["y_val"],
                cfg["R_max"],
                next(model.parameters()).device,
            )
            print(f"{name}: val_rmse={val_rmse:.2f}, val_nasa={val_nasa:.1f}")


if __name__ == "__main__":
    run_experiments()
