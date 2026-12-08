"""
Checks whether the differences between configurations are larger than the noise.

Run after evaluate.py and baselines.py (needs results/ only, no checkpoints):

    python significance.py

Two sources of noise are tested separately, one comparison per row:

1. Test-set noise (paired bootstrap over engines). The 100 test engines are a sample, so
   a different sample could reverse a small gap. Both models' seed-averaged predictions are
   resampled together, engine by engine, and the RMSE and NASA score differences are
   recomputed each time. The output gives a 95% interval for each difference and the share
   of resamples in which model A is not better than model B.
2. Seed noise (exact permutation test over seeds). Each configuration has five single-seed
   test RMSEs. Under the null hypothesis that the configuration has no effect, the ten
   values are exchangeable; the p-value is the share of the 252 ways to split them into
   two groups of five whose mean difference is at least as large as the observed one
   (two-sided). The smallest possible p-value is 2/252, about 0.008. The fully connected
   baseline only stores its seed-averaged predictions, so this test is skipped for it.

Also tests the diminishing-returns hypothesis for the window length: is the RMSE gain from
W = 20 to 30 smaller than the gain from W = 10 to 20 (paired bootstrap of the difference)?

Output: results/significance.csv
"""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT = "lstm_H64_W30_R125"

# (A, B, question). A negative difference A - B means A is better.
COMPARISONS = [
    (DEFAULT, "rnn_H64_W30_R125", "cell type"),
    (DEFAULT, "gru_H64_W30_R125", "cell type"),
    (DEFAULT, "rnn_H128_W30_R125", "cell type"),
    ("rnn_H64_W30_R125", "gru_H64_W30_R125", "cell type"),
    ("rnn_H64_W30_R125", "rnn_H128_W30_R125", "capacity"),
    ("lstm_H64_W20_R125", "rnn_H64_W20_R125", "cell type"),
    ("lstm_H64_W20_R125", "gru_H64_W20_R125", "cell type"),
    ("lstm_H64_W10_R125", "rnn_H64_W10_R125", "cell type"),
    ("lstm_H64_W10_R125", "gru_H64_W10_R125", "cell type"),
    ("lstm_H64_W20_R125", "lstm_H64_W10_R125", "window length"),
    (DEFAULT, "lstm_H64_W20_R125", "window length"),
    ("rnn_H64_W30_R125", "rnn_H64_W20_R125", "window length"),
    ("gru_H64_W30_R125", "gru_H64_W20_R125", "window length"),
    (DEFAULT, "lstm_H64_W30_R100", "RUL cap"),
    (DEFAULT, "lstm_H64_W30_R150", "RUL cap"),
    (DEFAULT, "mlp_window", "recurrence vs flattened window"),
    (DEFAULT, "linear_window", "recurrence vs flattened window"),
]


def rmse(pred, true):
    return np.sqrt(np.mean((pred - true) ** 2, axis=-1))


def nasa(pred, true):
    d = pred - true
    return np.sum(np.where(d < 0.0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0), axis=-1)


def load_predictions(results_dir):
    """Seed-averaged test predictions per model, all aligned on the same engine order."""
    preds_df = pd.read_csv(Path(results_dir) / "test_predictions.csv").sort_values(["config", "unit"])
    base_df = pd.read_csv(Path(results_dir) / "baseline_predictions.csv").sort_values("unit")

    true = base_df["true_rul"].to_numpy(dtype=np.float64)
    units = base_df["unit"].to_numpy()
    preds = {}
    for cfg, sub in preds_df.groupby("config"):
        assert np.array_equal(sub["unit"].to_numpy(), units)
        assert np.allclose(sub["true_rul"].to_numpy(dtype=np.float64), true)
        preds[cfg] = sub["pred_mean"].to_numpy(dtype=np.float64)
    for col in base_df.columns:
        if col.startswith("pred_"):
            preds[col[len("pred_"):]] = base_df[col].to_numpy(dtype=np.float64)
    return preds, true


def seed_rmses(results_dir):
    runs = pd.read_csv(Path(results_dir) / "test_runs.csv")
    out = {}
    for _, row in runs.iterrows():
        cfg = f"{row['cell_type']}_H{row['hidden_size']}_W{row['W']}_R{row['R_max']}"
        out.setdefault(cfg, []).append(float(row["test_rmse"]))
    return {k: np.array(v) for k, v in out.items()}


def permutation_p(a, b):
    """Exact two-sided permutation test on the difference of means."""
    pooled = np.concatenate([a, b])
    n = len(a)
    observed = abs(a.mean() - b.mean())
    count, total = 0, 0
    for idx in combinations(range(len(pooled)), n):
        mask = np.zeros(len(pooled), dtype=bool)
        mask[list(idx)] = True
        diff = abs(pooled[mask].mean() - pooled[~mask].mean())
        count += diff >= observed - 1e-12
        total += 1
    return count / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    preds, true = load_predictions(args.results_dir)
    seeds = seed_rmses(args.results_dir)
    rng = np.random.default_rng(args.seed)
    n = len(true)
    idx = rng.integers(0, n, size=(args.n_boot, n))  # same resamples for every comparison
    true_b = true[idx]

    rows = []
    for a, b, question in COMPARISONS:
        pa, pb = preds[a], preds[b]
        d_rmse = rmse(pa[idx], true_b) - rmse(pb[idx], true_b)
        d_nasa = nasa(pa[idx], true_b) - nasa(pb[idx], true_b)
        row = {
            "question": question,
            "model_a": a,
            "model_b": b,
            "ens_rmse_a": rmse(pa, true),
            "ens_rmse_b": rmse(pb, true),
            "ens_rmse_diff": rmse(pa, true) - rmse(pb, true),
            "ens_rmse_diff_ci_low": np.percentile(d_rmse, 2.5),
            "ens_rmse_diff_ci_high": np.percentile(d_rmse, 97.5),
            "p_boot_a_not_better_rmse": float(np.mean(d_rmse >= 0.0)),
            "ens_nasa_diff": nasa(pa, true) - nasa(pb, true),
            "ens_nasa_diff_ci_low": np.percentile(d_nasa, 2.5),
            "ens_nasa_diff_ci_high": np.percentile(d_nasa, 97.5),
            "p_boot_a_not_better_nasa": float(np.mean(d_nasa >= 0.0)),
            "seed_rmse_diff": np.nan,
            "p_perm_seed_rmse": np.nan,
        }
        if a in seeds and b in seeds:
            row["seed_rmse_diff"] = seeds[a].mean() - seeds[b].mean()
            row["p_perm_seed_rmse"] = permutation_p(seeds[a], seeds[b])
        rows.append(row)

    # Diminishing returns: gain(20 -> 30) - gain(10 -> 20), per cell. Gains are RMSE
    # reductions, so a positive value means the second step helped more than the first.
    for cell in ("rnn", "gru", "lstm"):
        p10, p20, p30 = (preds[f"{cell}_H64_W{w}_R125"] for w in (10, 20, 30))
        def contrast(pp10, pp20, pp30, t):
            return (rmse(pp20, t) - rmse(pp30, t)) - (rmse(pp10, t) - rmse(pp20, t))
        boot = contrast(p10[idx], p20[idx], p30[idx], true_b)
        rows.append({
            "question": "diminishing returns in W",
            "model_a": f"{cell} gain W20->30",
            "model_b": f"{cell} gain W10->20",
            "ens_rmse_a": rmse(p20, true) - rmse(p30, true),
            "ens_rmse_b": rmse(p10, true) - rmse(p20, true),
            "ens_rmse_diff": contrast(p10, p20, p30, true),
            "ens_rmse_diff_ci_low": np.percentile(boot, 2.5),
            "ens_rmse_diff_ci_high": np.percentile(boot, 97.5),
            "p_boot_a_not_better_rmse": float(np.mean(boot <= 0.0)),
        })

    out = pd.DataFrame(rows)
    out_path = Path(args.results_dir) / "significance.csv"
    out.to_csv(out_path, index=False)

    pd.set_option("display.width", 220)
    cols = ["question", "model_a", "model_b", "ens_rmse_diff", "ens_rmse_diff_ci_low",
            "ens_rmse_diff_ci_high", "p_boot_a_not_better_rmse", "ens_nasa_diff",
            "ens_nasa_diff_ci_low", "ens_nasa_diff_ci_high", "seed_rmse_diff", "p_perm_seed_rmse"]
    print(out[cols].round(3).to_string(index=False))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
