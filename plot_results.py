import argparse
import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from data.preprocess_data import make_test_trajectories
from evaluate import load_checkpoint_model
from train import resolve_device, to_tensor

COLORS = {
    "rnn": "#D55E00",
    "gru": "#009E73",
    "lstm": "#0072B2",
    "rnn128": "#CC79A7",
    "neutral": "#444444",
    "accent": "#E69F00",
}

CELL_LABELS = {
    "rnn": "Elman RNN (H=64)",
    "gru": "GRU (H=64)",
    "lstm": "LSTM (H=64)",
}

MARKERS = {"rnn": "o", "gru": "s", "lstm": "^"}
LINESTYLES = {"rnn": "--", "gru": "-.", "lstm": "-"}


def configure_style():
    mpl.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "serif",
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.titlesize": 9.5,
        "axes.labelsize": 9,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": ":",
        "figure.dpi": 150,
    })


def plot_cell_window_comparison(summary_df, fig_dir):
    base = summary_df[(summary_df["R_max"] == 125) & (summary_df["hidden_size"] == 64)]
    rnn128 = summary_df[
        (summary_df["cell_type"] == "rnn")
        & (summary_df["hidden_size"] == 128)
        & (summary_df["W"] == 30)
        & (summary_df["R_max"] == 125)
    ].iloc[0]

    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.0), constrained_layout=True)

    for cell in ("rnn", "gru", "lstm"):
        sub = base[base["cell_type"] == cell].sort_values("W")
        axes[0].errorbar(
            sub["W"],
            sub["test_rmse_mean"],
            yerr=sub["test_rmse_std"],
            label=CELL_LABELS[cell],
            color=COLORS[cell],
            marker=MARKERS[cell],
            linestyle=LINESTYLES[cell],
            capsize=3,
            linewidth=1.5,
            markersize=5,
        )
        axes[1].errorbar(
            sub["W"],
            sub["test_nasa_mean"],
            yerr=sub["test_nasa_std"],
            label=CELL_LABELS[cell],
            color=COLORS[cell],
            marker=MARKERS[cell],
            linestyle=LINESTYLES[cell],
            capsize=3,
            linewidth=1.5,
            markersize=5,
        )

    axes[0].errorbar(
        [30.5],
        [rnn128["test_rmse_mean"]],
        yerr=[rnn128["test_rmse_std"]],
        label="Elman RNN (H=128)",
        color=COLORS["rnn128"],
        marker="D",
        linestyle="none",
        capsize=3,
        markersize=5.5,
    )
    axes[1].errorbar(
        [30.5],
        [rnn128["test_nasa_mean"]],
        yerr=[rnn128["test_nasa_std"]],
        label="Elman RNN (H=128)",
        color=COLORS["rnn128"],
        marker="D",
        linestyle="none",
        capsize=3,
        markersize=5.5,
    )

    axes[0].axhline(14.53, color="#666666", linestyle=":", linewidth=1.1, label="LSTM baseline (14.53)")
    axes[0].axhline(14.44, color="#222222", linestyle="--", linewidth=0.9, label="CAELSTM (14.44)")

    axes[0].set_title("(a) Test RMSE vs. Window Length")
    axes[0].set_xlabel("Window length $W$ (cycles)")
    axes[0].set_ylabel("Test RMSE (cycles)")
    axes[0].set_xticks([10, 20, 30])
    axes[0].set_xlim(8, 32.5)
    axes[0].set_ylim(13.6, 20.1)

    axes[1].set_title("(b) Test Asymmetric Score vs. Window Length")
    axes[1].set_xlabel("Window length $W$ (cycles)")
    axes[1].set_ylabel("NASA score $S$")
    axes[1].set_xticks([10, 20, 30])
    axes[1].set_xlim(8, 32.5)
    axes[1].set_ylim(150, 1650)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.15),
        ncol=3,
        frameon=True,
        framealpha=0.95,
    )

    fig.savefig(fig_dir / "cell_window_comparison.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_rul_cap_study(summary_df, regime_df, fig_dir):
    caps = summary_df[
        (summary_df["cell_type"] == "lstm")
        & (summary_df["hidden_size"] == 64)
        & (summary_df["W"] == 30)
    ].sort_values("R_max")

    oracle_rmse = {100: 13.48, 125: 3.74, 150: 0.0}

    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.95), constrained_layout=True)

    x = np.arange(len(caps))
    width = 0.34
    ax0 = axes[0]
    ax0_r = ax0.twinx()
    ax0_r.spines["top"].set_visible(False)

    b1 = ax0.bar(
        x - width / 2,
        caps["test_rmse_mean"],
        width,
        yerr=caps["test_rmse_std"],
        capsize=3,
        color=COLORS["lstm"],
        label="Test RMSE",
    )
    b2 = ax0_r.bar(
        x + width / 2,
        caps["test_nasa_mean"],
        width,
        yerr=caps["test_nasa_std"],
        capsize=3,
        color=COLORS["accent"],
        hatch="//",
        edgecolor="#555555",
        linewidth=0.6,
        label="Test NASA $S$",
    )
    oracle_vals = [oracle_rmse[int(r)] for r in caps["R_max"]]
    l1 = ax0.plot(
        x - width / 2,
        oracle_vals,
        color="#222222",
        marker="x",
        linestyle="none",
        markersize=6,
        markeredgewidth=1.5,
        label="Oracle cap RMSE",
    )

    ax0.set_title("(a) Test Performance vs. $R_{\\max}$")
    ax0.set_xlabel("RUL cap $R_{\\max}$ (cycles)")
    ax0.set_ylabel("Test RMSE (cycles)")
    ax0_r.set_ylabel("NASA score $S$")
    ax0.set_xticks(x)
    ax0.set_xticklabels([str(int(r)) for r in caps["R_max"]])
    ax0.set_ylim(0, 24.5)
    ax0_r.set_ylim(0, 1400)
    ax0_r.grid(False)

    handles = [b1, b2, l1[0]]
    labels = [h.get_label() for h in handles]
    ax0.legend(handles, labels, loc="upper left", frameon=True, framealpha=0.95)

    ax1 = axes[1]
    bins = ["<=50", "51-100", "101-125", ">125"]
    cap_vals = [100, 125, 150]
    cap_colors = {100: COLORS["rnn"], 125: COLORS["lstm"], 150: COLORS["gru"]}
    cap_hatches = {100: "", 125: "//", 150: ".."}
    xb = np.arange(len(bins))
    bw = 0.25

    for idx, cap in enumerate(cap_vals):
        sub = regime_df[regime_df["R_max"] == cap].set_index("rul_bin").loc[bins]
        ax1.bar(
            xb + (idx - 1) * bw,
            sub["bias_mean"],
            bw,
            yerr=sub["bias_std"],
            capsize=2.5,
            color=cap_colors[cap],
            hatch=cap_hatches[cap],
            edgecolor="#333333",
            linewidth=0.5,
            label=f"$R_{{\\max}}={cap}$",
        )

    ax1.axhline(0.0, color="#222222", linewidth=0.9)
    ax1.set_title("(b) Mean Signed Error by RUL Regime")
    ax1.set_xlabel("True test RUL bin (cycles)")
    ax1.set_ylabel("Mean error $\\hat{y} - y$ (cycles)")
    ax1.set_xticks(xb)
    ax1.set_xticklabels(bins)
    ax1.set_ylim(-43, 22)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.95)

    fig.savefig(fig_dir / "rul_cap_study.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_error_analysis(preds_df, config_name_str, r_max, fig_dir):
    sub = preds_df[preds_df["config"] == config_name_str].sort_values("true_rul").reset_index(drop=True)
    ranks = np.arange(1, len(sub) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.8), constrained_layout=True)

    ax0 = axes[0]
    ax0.plot(ranks, sub["true_rul"], color="#222222", linewidth=1.5, label="True RUL")
    ax0.errorbar(
        ranks,
        sub["pred_mean"],
        yerr=sub["pred_std"],
        fmt="o",
        color=COLORS["lstm"],
        markersize=2.8,
        elinewidth=0.7,
        alpha=0.85,
        label="Predicted (mean $\\pm$ std)",
    )
    ax0.axhline(r_max, color=COLORS["rnn"], linestyle="--", linewidth=1.0, label=f"$R_{{\\max}}={r_max}$ cap")
    ax0.set_title("(a) Sorted Test Engine Predictions")
    ax0.set_xlabel("Test engine rank (sorted by true RUL)")
    ax0.set_ylabel("RUL (cycles)")
    ax0.set_ylim(0, 155)
    ax0.legend(loc="lower right", frameon=True, framealpha=0.95)

    ax1 = axes[1]
    errors = sub["error_mean"].to_numpy()
    early = errors[errors < 0.0]
    late = errors[errors >= 0.0]
    lo = int(np.floor(min(errors.min(), -40) / 5.0) * 5)
    hi = int(np.ceil(max(errors.max(), 45) / 5.0) * 5)
    bins = np.arange(lo, hi + 5, 5)
    ax1.hist(early, bins=bins, color=COLORS["gru"], alpha=0.85, edgecolor="#333333", linewidth=0.5, label=f"Early ($d<0$, n={len(early)})")
    ax1.hist(late, bins=bins, color=COLORS["rnn"], alpha=0.85, edgecolor="#333333", linewidth=0.5, label=f"Late ($d\\geq 0$, n={len(late)})")
    ax1.axvline(0.0, color="#222222", linestyle="--", linewidth=1.0)

    # Share of the NASA score from late predictions, computed separately for each seed
    # (classifying and scoring with that seed's own prediction) and then averaged, so it
    # decomposes the same per-seed score S that the results tables report.
    seed_cols = sorted(c for c in sub.columns if c.startswith("pred_seed"))
    late_shares = []
    for col in seed_cols:
        d = sub[col].to_numpy(dtype=np.float64) - sub["true_rul"].to_numpy(dtype=np.float64)
        s = np.where(d < 0.0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)
        late_shares.append(s[d >= 0.0].sum() / s.sum())
    ax1.set_title(
        f"(b) Error Distribution (Late share of $S$: {100.0 * np.mean(late_shares):.0f}%)"
    )
    ax1.set_xlabel("Prediction error $\\hat{y} - y$ (cycles)")
    ax1.set_ylabel("Number of test engines")
    # Leave room above the tallest bar so the legend does not cover it.
    tallest = max(np.histogram(early, bins=bins)[0].max(), np.histogram(late, bins=bins)[0].max())
    ax1.set_ylim(0, max(29, 1.4 * tallest))
    ax1.set_xlim(-46, 48)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95)

    fig.savefig(fig_dir / "error_analysis.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_sample_trajectories(preds_df, config_name_str, r_max, w, seeds, split_seed, ckpt_dir, fig_dir, device):
    sub = preds_df[preds_df["config"] == config_name_str].copy()
    sub_long = sub.copy()

    all_units = sorted(sub["unit"].astype(int).tolist())
    trajs = make_test_trajectories(all_units, W=w, R_max=r_max, seed=split_seed)
    sub_long["n_steps"] = sub_long["unit"].map(lambda u: len(trajs[int(u)]["cycles"]))
    eligible = sub_long[sub_long["n_steps"] >= 50]

    u_low = int(eligible.sort_values("true_rul").iloc[0]["unit"])
    u_mid = int(eligible.iloc[(eligible["true_rul"] - 70.0).abs().argsort().iloc[0]]["unit"])
    u_high = int(eligible[eligible["true_rul"] > r_max].sort_values("true_rul", ascending=False).iloc[0]["unit"])
    # The worst engine is picked from all test engines, not only the long trajectories,
    # so it is the engine with the highest NASA error in the whole test set.
    remaining = sub_long[~sub_long["unit"].isin([u_low, u_mid, u_high])]
    u_worst = int(remaining.sort_values("nasa_mean", ascending=False).iloc[0]["unit"])

    selected = [
        (u_low, f"Engine {u_low}: near failure"),
        (u_mid, f"Engine {u_mid}: mid-life"),
        (u_high, f"Engine {u_high}: healthy (> $R_{{\\max}}$)"),
        (u_worst, f"Engine {u_worst}: highest NASA error"),
    ]

    models = []
    for seed in seeds:
        ckpt_path = os.path.join(ckpt_dir, f"{config_name_str}_seed{seed}.pt")
        model, _ = load_checkpoint_model(ckpt_path, device)
        models.append(model)

    fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.4), constrained_layout=True)
    for ax, (unit_id, title) in zip(axes.flat, selected):
        tr = trajs[unit_id]
        X_t = to_tensor(tr["X"]).to(device)
        preds = []
        with torch.no_grad():
            for m in models:
                preds.append((r_max * m(X_t).cpu()).numpy())
        preds = np.stack(preds, axis=0)
        p_mean = np.mean(preds, axis=0)
        p_std = np.std(preds, axis=0, ddof=1) if len(seeds) > 1 else np.zeros_like(p_mean)

        cycles = tr["cycles"]
        true_uncapped = tr["true_rul"]
        true_capped = np.minimum(true_uncapped, r_max)

        ax.plot(cycles, true_uncapped, color="#222222", linestyle=":", linewidth=1.2, label="True RUL (uncapped)")
        ax.plot(cycles, true_capped, color="#222222", linestyle="-", linewidth=1.3, label="Target RUL (capped)")
        ax.plot(cycles, p_mean, color=COLORS["lstm"], linewidth=1.5, label="Predicted (mean $\\pm$ std)")
        ax.fill_between(cycles, p_mean - p_std, p_mean + p_std, color=COLORS["lstm"], alpha=0.2)

        ax.set_title(title)
        ax.set_xlabel("Operating cycle")
        ax.set_ylabel("RUL (cycles)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=3, frameon=True, framealpha=0.95)
    fig.savefig(fig_dir / "sample_trajectories.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_compute_and_learning(summary_df, seeds, ckpt_dir, fig_dir):
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.8), constrained_layout=True)

    w30 = summary_df[(summary_df["W"] == 30) & (summary_df["R_max"] == 125)].copy()
    ax0 = axes[0]
    for _, row in w30.iterrows():
        key = "rnn128" if row["hidden_size"] == 128 else row["cell_type"]
        label = (
            "Elman H=128"
            if row["hidden_size"] == 128
            else CELL_LABELS[row["cell_type"]]
        )
        marker = "D" if row["hidden_size"] == 128 else MARKERS[row["cell_type"]]
        params_k = row["num_params"] / 1000.0
        ax0.errorbar(
            row["train_time_sec_mean"],
            row["test_rmse_mean"],
            xerr=row["train_time_sec_std"],
            yerr=row["test_rmse_std"],
            fmt=marker,
            color=COLORS[key],
            capsize=3,
            markersize=6,
            label=f"{label} ({params_k:.1f}k)",
        )
    ax0.set_title("(a) Accuracy vs. Training Time")
    ax0.set_xlabel("Wall-clock training time (s)")
    ax0.set_ylabel("Test RMSE (cycles)")
    # Limits follow the data: training times depend on the machine the runs were made on.
    time_lo = (w30["train_time_sec_mean"] - w30["train_time_sec_std"]).min()
    time_hi = (w30["train_time_sec_mean"] + w30["train_time_sec_std"]).max()
    rmse_lo = (w30["test_rmse_mean"] - w30["test_rmse_std"]).min()
    rmse_hi = (w30["test_rmse_mean"] + w30["test_rmse_std"]).max()
    time_pad = 0.08 * (time_hi - time_lo)
    rmse_pad = 0.15 * (rmse_hi - rmse_lo)
    ax0.set_xlim(max(0.0, time_lo - time_pad), time_hi + time_pad)
    ax0.set_ylim(rmse_lo - rmse_pad, rmse_hi + rmse_pad)

    ax1 = axes[1]
    curve_specs = [
        ("rnn_H64_W30_R125", "Elman H=64", COLORS["rnn"], "--"),
        ("gru_H64_W30_R125", "GRU H=64", COLORS["gru"], "-."),
        ("lstm_H64_W30_R125", "LSTM H=64", COLORS["lstm"], "-"),
        ("rnn_H128_W30_R125", "Elman H=128", COLORS["rnn128"], ":"),
    ]
    for cname, label, color, ls in curve_specs:
        val_curves = []
        for seed in seeds:
            ckpt = torch.load(
                os.path.join(ckpt_dir, f"{cname}_seed{seed}.pt"),
                map_location="cpu",
                weights_only=False,
            )
            val_curves.append(ckpt["history"]["val_rmse"])
        max_len = max(len(c) for c in val_curves)
        mat = np.full((len(val_curves), max_len), np.nan)
        for i, c in enumerate(val_curves):
            mat[i, : len(c)] = c
        mean_c = np.nanmean(mat, axis=0)
        epochs = np.arange(1, max_len + 1)
        ax1.plot(epochs, mean_c, color=color, linestyle=ls, linewidth=1.4, label=label)

    ax1.set_title("(b) Validation RMSE Convergence")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Validation RMSE (cycles)")

    handles, labels = ax0.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.19),
        ncol=2,
        frameon=True,
        framealpha=0.95,
    )

    fig.savefig(fig_dir / "compute_and_learning.pdf", bbox_inches="tight")
    plt.close(fig)


def generate_all_plots(
    results_dir="results",
    ckpt_dir="checkpoints",
    fig_dir="figures",
    seeds=(0, 1, 2, 3, 4),
    split_seed=42,
    focus_config=None,
    device=None,
):
    configure_style()
    results_path = Path(results_dir)
    fig_path = Path(fig_dir)
    fig_path.mkdir(parents=True, exist_ok=True)

    summary_df = pd.read_csv(results_path / "summary.csv")
    preds_df = pd.read_csv(results_path / "test_predictions.csv")
    regime_df = pd.read_csv(results_path / "cap_regime_errors.csv")

    if focus_config is None:
        focus_row = summary_df.sort_values("test_rmse_mean").iloc[0]
        focus_config = str(focus_row["config"])
        focus_rmax = int(focus_row["R_max"])
        focus_w = int(focus_row["W"])
    else:
        focus_row = summary_df[summary_df["config"] == focus_config].iloc[0]
        focus_rmax = int(focus_row["R_max"])
        focus_w = int(focus_row["W"])

    device = resolve_device(device)

    plot_cell_window_comparison(summary_df, fig_path)
    plot_rul_cap_study(summary_df, regime_df, fig_path)
    plot_error_analysis(preds_df, focus_config, focus_rmax, fig_path)
    plot_sample_trajectories(
        preds_df, focus_config, focus_rmax, focus_w, seeds, split_seed, ckpt_dir, fig_path, device
    )
    plot_compute_and_learning(summary_df, seeds, ckpt_dir, fig_path)
    print(f"Saved vector PDF figures to {fig_path} (error analysis focus: {focus_config})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints")
    parser.add_argument("--fig-dir", type=str, default="figures")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--focus-config", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()
    generate_all_plots(
        results_dir=args.results_dir,
        ckpt_dir=args.ckpt_dir,
        fig_dir=args.fig_dir,
        seeds=tuple(args.seeds),
        split_seed=args.split_seed,
        focus_config=args.focus_config,
        device=args.device,
    )
