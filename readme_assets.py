"""
Generates the figures and tables used in README.md.

Run after train.py, evaluate.py, and baselines.py (needs checkpoints/ and results/):

    python readme_assets.py

Outputs:
    figures/readme/*.png          PNG versions of the plot_results.py figures (GitHub does
                                  not render PDFs inline), plus an architecture diagram, the
                                  training curve of the default model, and two test examples
    results/seed_ensemble.csv     test metrics when the five seeds' predictions are averaged
    results/data_summary.csv      summary statistics of FD001 and of the windowed splits
"""

import argparse
import os
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.figure as mfigure
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.patches import FancyBboxPatch

import plot_results
from data.preprocess_data import SENSORS, load_raw, make_datasets, make_test_trajectories
from evaluate import load_checkpoint_model, nasa_per_engine
from model import RULPredictor
from train import config_name, experiment_configs, resolve_device, to_tensor

DEFAULT_CONFIG = "lstm_H64_W30_R125"
PNG_DPI = 200
BLUE = plot_results.COLORS["lstm"]
ORANGE = plot_results.COLORS["rnn"]
GREEN = plot_results.COLORS["gru"]


# ------------------------------------------------- existing figures as PNG ---

def export_existing_figures(results_dir, ckpt_dir, out_dir, seeds, split_seed, device):
    """Re-run plot_results.py and capture each figure as a PNG.

    The PDFs go to a temporary directory so the tracked files in figures/ are untouched.
    Error analysis and sample trajectories use the default configuration from the proposal.
    """
    original_savefig = mfigure.Figure.savefig

    def savefig_with_png(self, fname, *args, **kwargs):
        original_savefig(self, fname, *args, **kwargs)
        path = Path(fname)
        if path.suffix == ".pdf":
            png_kwargs = {k: v for k, v in kwargs.items() if k != "dpi"}
            original_savefig(self, out_dir / f"{path.stem}.png", *args, dpi=PNG_DPI, **png_kwargs)

    mfigure.Figure.savefig = savefig_with_png
    try:
        with tempfile.TemporaryDirectory() as tmp:
            plot_results.generate_all_plots(
                results_dir=results_dir,
                ckpt_dir=ckpt_dir,
                fig_dir=tmp,
                seeds=seeds,
                split_seed=split_seed,
                focus_config=DEFAULT_CONFIG,
                device=device,
            )
    finally:
        mfigure.Figure.savefig = original_savefig


# ------------------------------------------------------ architecture figure ---

def _box(ax, x, y, w, h, text, face, edge="#333333", fontsize=9, weight="normal"):
    ax.add_patch(FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor=face, edgecolor=edge, linewidth=1.0,
    ))
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize, fontweight=weight)


def _arrow(ax, start, end, color="#333333", style="-|>", lw=1.1):
    ax.annotate(
        "", xy=end, xytext=start,
        arrowprops=dict(arrowstyle=style, color=color, lw=lw, shrinkA=0, shrinkB=0),
    )


def plot_architecture(out_dir):
    """Forward pass of the default model, unrolled over the W = 30 cycles of one window."""
    model = RULPredictor(cell_type="lstm", input_size=14, hidden_size=64)
    counts = {name: p.numel() for name, p in model.named_parameters()}
    layer1 = sum(v for k, v in counts.items() if k.startswith("rnn.") and k.endswith("_l0"))
    layer2 = sum(v for k, v in counts.items() if k.startswith("rnn.") and k.endswith("_l1"))
    fc1 = counts["head.0.weight"] + counts["head.0.bias"]
    fc2 = counts["head.2.weight"] + counts["head.2.bias"]
    total = sum(counts.values())

    plt.rcdefaults()
    fig, ax = plt.subplots(figsize=(12.6, 5.2))
    ax.set_xlim(0, 17.2)
    ax.set_ylim(0, 6.6)
    ax.axis("off")

    xs = [4.1, 5.5, 6.9, 8.3]
    labels = [r"$x_{t-29}$", r"$x_{t-28}$", r"$\cdots$", r"$x_{t}$"]
    y_in, y_l1, y_l2 = 1.0, 2.7, 4.4
    cw, ch = 1.0, 0.75

    for x, label in zip(xs, labels):
        if label == r"$\cdots$":
            for y in (y_in, y_l1, y_l2):
                ax.text(x, y, label, ha="center", va="center", fontsize=13)
            continue
        _box(ax, x, y_in, cw, 0.6, label, "#E8F1FA", fontsize=10)
        _box(ax, x, y_l1, cw, ch, "LSTM\ncell", "#CFE3F5", fontsize=8.5)
        _box(ax, x, y_l2, cw, ch, "LSTM\ncell", "#A9CCEC", fontsize=8.5)
        _arrow(ax, (x, y_in + 0.3), (x, y_l1 - ch / 2))
        _arrow(ax, (x, y_l1 + ch / 2), (x, y_l2 - ch / 2))

    for y in (y_l1, y_l2):
        _arrow(ax, (xs[0] + cw / 2, y), (xs[1] - cw / 2, y), color=BLUE)
        _arrow(ax, (xs[1] + cw / 2, y), (xs[2] - 0.35, y), color=BLUE)
        _arrow(ax, (xs[2] + 0.35, y), (xs[3] - cw / 2, y), color=BLUE)
        _arrow(ax, (xs[0] - cw / 2 - 0.55, y), (xs[0] - cw / 2, y), color=BLUE)
        ax.text(xs[0] - cw / 2 - 0.62, y, "0", ha="right", va="center", fontsize=9, color=BLUE)

    ax.text(
        (xs[0] + xs[1]) / 2, y_l1 + ch / 2 + 0.08, r"$h^{(1)},\,c^{(1)}$",
        ha="center", va="bottom", fontsize=8, color=BLUE,
    )
    ax.text(
        (xs[0] + xs[1]) / 2, y_l2 + ch / 2 + 0.08, r"$h^{(2)},\,c^{(2)}$",
        ha="center", va="bottom", fontsize=8, color=BLUE,
    )
    ax.text(
        xs[3] + 0.12, (y_l1 + y_l2) / 2, r"$h^{(1)}_{\tau}$" + "\n+ dropout 0.2",
        ha="left", va="center", fontsize=7.5, color="#555555",
    )

    # Row labels with parameter counts.
    ax.text(0.15, y_in, "Input window\n30 cycles x 14 sensors\nshape (B, 30, 14)",
            ha="left", va="center", fontsize=8.5)
    ax.text(0.15, y_l1, f"Recurrent layer 1\n14 -> 64 hidden units\n{layer1:,} parameters",
            ha="left", va="center", fontsize=8.5)
    ax.text(0.15, y_l2, f"Recurrent layer 2\n64 -> 64 hidden units\n{layer2:,} parameters",
            ha="left", va="center", fontsize=8.5)

    # Regression head.
    y_head = y_l2
    head_x = [10.5, 12.1, 13.7]
    _arrow(ax, (xs[3] + cw / 2, y_head), (head_x[0] - 0.6, y_head))
    ax.text((xs[3] + cw / 2 + head_x[0] - 0.6) / 2, y_head + 0.14, r"$h^{(2)}_{t}$",
            ha="center", va="bottom", fontsize=10)
    ax.text((xs[3] + cw / 2 + head_x[0] - 0.6) / 2, y_head - 0.16, "(B, 64)",
            ha="center", va="top", fontsize=7.5, color="#555555")

    _box(ax, head_x[0], y_head, 1.2, ch, "Linear\n64 -> 32", "#FBE3C8", fontsize=8.5)
    _box(ax, head_x[1], y_head, 1.0, ch, "ReLU", "#FDF1DF", fontsize=8.5)
    _box(ax, head_x[2], y_head, 1.2, ch, "Linear\n32 -> 1", "#FBE3C8", fontsize=8.5)
    _arrow(ax, (head_x[0] + 0.6, y_head), (head_x[1] - 0.5, y_head))
    _arrow(ax, (head_x[1] + 0.5, y_head), (head_x[2] - 0.6, y_head))
    ax.text(head_x[0], y_head - 0.55, f"{fc1:,} parameters", ha="center", va="top", fontsize=7.5)
    ax.text(head_x[1], y_head - 0.55, "(B, 32)", ha="center", va="top", fontsize=7.5, color="#555555")
    ax.text(head_x[2], y_head - 0.55, f"{fc2:,} parameters", ha="center", va="top", fontsize=7.5)

    _arrow(ax, (head_x[2] + 0.6, y_head), (15.25, y_head))
    ax.text(15.35, y_head, r"$\hat{z}_t$", ha="left", va="center", fontsize=12)
    ax.text(15.5, y_head - 0.55, "(B,)", ha="center", va="top", fontsize=7.5, color="#555555")

    _arrow(ax, (15.5, y_head - 0.95), (15.5, y_l1 + 0.45))
    _box(ax, 15.0, y_l1, 3.3, 0.8,
         r"$\hat{y}_t = R_{\max}\,\hat{z}_t$" + "\nRUL estimate in cycles", "#E3F3E6", fontsize=8.5)

    _arrow(ax, (15.5, y_head + 0.3), (15.5, y_head + 1.05))
    _box(ax, 14.8, y_head + 1.45, 4.4, 0.7,
         r"Training loss: MSE$(\hat{z}_t,\ z_t)$,  $z_t = y_t / R_{\max}$", "#F3E3EE", fontsize=8.5)

    ax.text(
        8.6, 0.15,
        f"Total: {layer1:,} + {layer2:,} + {fc1:,} + {fc2:,} = {total:,} trainable parameters "
        "(default LSTM, H = 64, W = 30).  Only the last time step of layer 2 feeds the head.",
        ha="center", va="center", fontsize=8.5,
    )
    ax.set_title(
        "Forward pass: two stacked recurrent layers unrolled over one sensor window, then a fully connected head",
        fontsize=10.5, pad=6,
    )

    fig.savefig(out_dir / "architecture.png", dpi=PNG_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return {"layer1": layer1, "layer2": layer2, "fc1": fc1, "fc2": fc2, "total": total}


# ----------------------------------------------------------- training curve ---

def plot_training_curve(ckpt_dir, out_dir, seeds, r_max=125):
    """Per-epoch training and validation curves of the default model, one line per seed."""
    plot_results.configure_style()
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.1), constrained_layout=True)

    for i, seed in enumerate(seeds):
        ckpt = torch.load(
            os.path.join(ckpt_dir, f"{DEFAULT_CONFIG}_seed{seed}.pt"),
            map_location="cpu", weights_only=False,
        )
        hist = ckpt["history"]
        epochs = np.arange(1, len(hist["train_mse"]) + 1)
        best = int(ckpt["best_epoch"])
        first = i == 0

        axes[0].plot(epochs, hist["train_mse"], color=BLUE, linewidth=1.0, alpha=0.75,
                     label="Training" if first else None)
        axes[0].plot(epochs, hist["val_mse"], color=ORANGE, linewidth=1.0, alpha=0.75,
                     label="Validation" if first else None)
        axes[0].plot(best, hist["val_mse"][best - 1], marker="o", markersize=4, color=ORANGE,
                     markeredgecolor="black", markeredgewidth=0.6, linestyle="none",
                     label="Best epoch (checkpoint kept)" if first else None)

        axes[1].plot(epochs, hist["val_rmse"], color=ORANGE, linewidth=1.0, alpha=0.75,
                     label="Validation" if first else None)
        axes[1].plot(best, hist["val_rmse"][best - 1], marker="o", markersize=4, color=ORANGE,
                     markeredgecolor="black", markeredgewidth=0.6, linestyle="none")

    axes[0].set_yscale("log")
    axes[0].set_title("(a) Loss: MSE on normalized target $z = y / R_{\\max}$")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE (log scale)")
    axes[0].legend(frameon=True, framealpha=0.95)

    axes[1].set_title("(b) Validation RMSE in cycles")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("RMSE (cycles)")
    axes[1].set_ylim(top=min(axes[1].get_ylim()[1], 30))

    fig.suptitle(
        f"Default LSTM (H = 64, W = 30, $R_{{\\max}}$ = {r_max}), {len(seeds)} seeds; "
        "training stops 10 epochs after the best validation loss",
        fontsize=9,
    )
    fig.savefig(out_dir / "training_curve.png", dpi=PNG_DPI, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------ test examples ---

def pick_examples(preds_df, trajs, min_windows=60):
    """One successful and one unsuccessful test engine for the default model.

    Success: smallest absolute error of the seed-averaged prediction among engines with
    at least `min_windows` scored cycles (so the trajectory is long enough to plot).
    Failure: largest seed-averaged NASA penalty.
    """
    sub = preds_df[preds_df["config"] == DEFAULT_CONFIG].copy()
    sub["n_windows"] = sub["unit"].map(lambda u: len(trajs[int(u)]["cycles"]))
    sub["abs_error"] = sub["error_mean"].abs()
    long_enough = sub[sub["n_windows"] >= min_windows]
    success = long_enough.sort_values("abs_error").iloc[0]
    failure = sub.sort_values("nasa_mean", ascending=False).iloc[0]
    return success, failure


def plot_test_examples(preds_df, ckpt_dir, out_dir, seeds, split_seed, device, w=30, r_max=125):
    units = sorted(preds_df[preds_df["config"] == DEFAULT_CONFIG]["unit"].astype(int).tolist())
    trajs = make_test_trajectories(units, W=w, R_max=r_max, seed=split_seed)
    success, failure = pick_examples(preds_df, trajs)

    models = [
        load_checkpoint_model(os.path.join(ckpt_dir, f"{DEFAULT_CONFIG}_seed{s}.pt"), device)[0]
        for s in seeds
    ]

    plot_results.configure_style()
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.3), constrained_layout=True)
    examples = []
    for ax, row, kind in ((axes[0], success, "Successful"), (axes[1], failure, "Unsuccessful")):
        unit = int(row["unit"])
        tr = trajs[unit]
        X_t = to_tensor(tr["X"]).to(device)
        with torch.no_grad():
            preds = np.stack([np.asarray((r_max * m(X_t).cpu()).tolist()) for m in models])
        p_mean, p_std = preds.mean(axis=0), preds.std(axis=0, ddof=1)
        cycles, true_rul = tr["cycles"], tr["true_rul"]

        ax.plot(cycles, true_rul, color="#222222", linestyle=":", linewidth=1.2, label="True RUL (uncapped)")
        ax.plot(cycles, np.minimum(true_rul, r_max), color="#222222", linewidth=1.3,
                label="Training-style target (capped)")
        ax.plot(cycles, p_mean, color=BLUE, linewidth=1.5, label="Predicted (mean $\\pm$ std over seeds)")
        ax.fill_between(cycles, p_mean - p_std, p_mean + p_std, color=BLUE, alpha=0.2)
        ax.plot(cycles[-1], true_rul[-1], marker="*", markersize=11, color=GREEN,
                markeredgecolor="black", markeredgewidth=0.5, linestyle="none", label="Scored: true RUL")
        ax.plot(cycles[-1], p_mean[-1], marker="X", markersize=8, color=ORANGE,
                markeredgecolor="black", markeredgewidth=0.5, linestyle="none", label="Scored: prediction")

        error = float(row["error_mean"])
        direction = "late" if error > 0 else "early"
        ax.set_title(
            f"{kind}: test engine {unit}\n"
            f"true {row['true_rul']:.0f}, predicted {row['pred_mean']:.1f} "
            f"({abs(error):.1f} cycles {direction})"
        )
        ax.set_xlabel("Operating cycle")
        ax.set_ylabel("RUL (cycles)")
        examples.append({
            "kind": kind.lower(),
            "unit": unit,
            "observed_cycles": int(cycles[-1]),
            "true_rul": float(row["true_rul"]),
            "pred_mean": float(row["pred_mean"]),
            "pred_std": float(row["pred_std"]),
            "error_mean": error,
            "nasa_mean": float(row["nasa_mean"]),
            "pred_min_seed": float(preds[:, -1].min()),
            "pred_max_seed": float(preds[:, -1].max()),
        })

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=True, framealpha=0.95)
    fig.savefig(out_dir / "test_examples.png", dpi=PNG_DPI, bbox_inches="tight")
    plt.close(fig)
    return examples


# ------------------------------------------------------------ seed ensemble ---

def seed_ensemble(preds_df, summary_df, results_dir):
    """Score the average of the five seeds' predictions for every configuration."""
    rows = []
    for cfg in experiment_configs():
        name = config_name(cfg)
        sub = preds_df[preds_df["config"] == name]
        y_true = sub["true_rul"].to_numpy(dtype=np.float64)
        y_pred = sub["pred_mean"].to_numpy(dtype=np.float64)
        diff = y_pred - y_true
        single = summary_df[summary_df["config"] == name].iloc[0]
        rows.append({
            "config": name,
            "single_test_rmse_mean": float(single["test_rmse_mean"]),
            "single_test_nasa_mean": float(single["test_nasa_mean"]),
            "ensemble_test_rmse": float(np.sqrt(np.mean(diff ** 2))),
            "ensemble_test_nasa": float(np.sum(nasa_per_engine(y_pred, y_true))),
            "ensemble_test_bias": float(np.mean(diff)),
            "ensemble_late_count": int(np.sum(diff >= 0)),
        })
    out = pd.DataFrame(rows)
    out.to_csv(Path(results_dir) / "seed_ensemble.csv", index=False)
    return out


# ------------------------------------------------------------- data summary ---

def data_summary(results_dir, split_seed, w=30, r_max=125):
    train, test, test_rul = load_raw()
    ds = make_datasets(W=w, R_max=r_max, seed=split_seed)
    train_len = train.groupby("unit")["cycle"].max()
    test_len = test.groupby("unit")["cycle"].max()

    def stats(name, values):
        v = np.asarray(values, dtype=np.float64)
        return {
            "quantity": name, "count": len(v), "min": v.min(), "median": np.median(v),
            "mean": v.mean(), "max": v.max(), "std": v.std(ddof=1),
        }

    rows = [
        stats("train engine length (cycles to failure)", train_len),
        stats("test engine length (observed cycles)", test_len),
        stats("test true RUL at last cycle (uncapped)", test_rul),
        stats(f"train window target (capped at {r_max})", ds["y_train"]),
        stats(f"validation window target (capped at {r_max})", ds["y_val"]),
    ]
    out = pd.DataFrame(rows)
    out.to_csv(Path(results_dir) / "data_summary.csv", index=False)

    extra = {
        "train_rows": len(train),
        "test_rows": len(test),
        "n_sensors_kept": len(SENSORS),
        "train_windows": len(ds["X_train"]),
        "val_windows": len(ds["X_val"]),
        "test_windows": len(ds["X_test"]),
        "frac_train_targets_at_cap": float(np.mean(ds["y_train"] >= r_max)),
        "test_rul_above_100": int(np.sum(test_rul > 100)),
        "test_rul_above_125": int(np.sum(test_rul > 125)),
        "val_units": ds["val_units"].tolist(),
    }
    return out, extra


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints")
    parser.add_argument("--out-dir", type=str, default="figures/readme")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = tuple(args.seeds)
    device = resolve_device(args.device)

    preds_df = pd.read_csv(Path(args.results_dir) / "test_predictions.csv")
    summary_df = pd.read_csv(Path(args.results_dir) / "summary.csv")

    export_existing_figures(args.results_dir, args.ckpt_dir, out_dir, seeds, args.split_seed, device)
    params = plot_architecture(out_dir)
    plot_training_curve(args.ckpt_dir, out_dir, seeds)
    examples = plot_test_examples(preds_df, args.ckpt_dir, out_dir, seeds, args.split_seed, device)
    ensemble = seed_ensemble(preds_df, summary_df, args.results_dir)
    summary, extra = data_summary(args.results_dir, args.split_seed)

    pd.set_option("display.width", 200)
    print("\nParameter breakdown (default LSTM):", params)
    print("\nTest examples:")
    for ex in examples:
        print("  ", ex)
    print("\nSeed ensemble:")
    print(ensemble.round(2).to_string(index=False))
    print("\nData summary:")
    print(summary.round(2).to_string(index=False))
    print(extra)
    print(f"\nSaved PNG figures to {out_dir}")


if __name__ == "__main__":
    main()
