"""
Writes the report's tables as LaTeX, straight from the CSVs in results/, so that no number
in the paper is typed by hand.

Run after evaluate.py, baselines.py, readme_assets.py and significance.py:

    python make_tables.py

Each file in tables/ holds only a `tabular` (needs \\usepackage{booktabs}); the caption and
label stay in the paper, e.g.

    \\begin{table}[t]
      \\caption{...}\\label{tab:configs}
      \\centering\\small
      \\input{tables/configs.tex}
    \\end{table}
"""

import argparse
from pathlib import Path

import pandas as pd

DEFAULT = "lstm_H64_W30_R125"
CELL_NAMES = {"rnn": "Elman RNN", "gru": "GRU", "lstm": "LSTM"}

# Test RMSE on FD001 as reported in the cited papers (not reproduced by us).
PUBLISHED = [
    ("Standard LSTM \\citep{tang2026gan}", 14.53),
    ("CAELSTM \\citep{elsherif2025caelstm}", 14.44),
    ("Transformer + LSTM \\citep{chen2024transformer}", 13.14),
    ("GAN + CNN-LSTM \\citep{tang2026gan}", 12.15),
]


def pm(mean, std, digits):
    return f"${mean:.{digits}f} \\pm {std:.{digits}f}$"


def sci(x):
    """1e-3 -> $1 \\times 10^{-3}$, 5e-4 -> $5 \\times 10^{-4}$."""
    mantissa, exponent = f"{x:.0e}".split("e")
    return f"${mantissa} \\times 10^{{{int(exponent)}}}$"


def num(x, digits=0):
    return f"{x:,.{digits}f}".replace(",", "{,}")


def bold_row(cells):
    return [f"\\textbf{{{c}}}" if not c.startswith("$") else f"$\\mathbf{{{c[1:-1]}}}$" for c in cells]


def write(path, header, colspec, rows, midrules=()):
    lines = [f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    for i, row in enumerate(rows):
        if i in midrules:
            lines.append("\\midrule")
        lines.append(" & ".join(row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    Path(path).write_text("\n".join(lines))
    print(f"wrote {path}")


def configs_table(results_dir, out_dir):
    """All 12 configurations: validation and test metrics, size and cost."""
    s = pd.read_csv(Path(results_dir) / "summary.csv")
    rows = []
    for _, r in s.iterrows():
        cells = [
            CELL_NAMES[r["cell_type"]],
            str(r["hidden_size"]),
            str(r["W"]),
            str(r["R_max"]),
            num(r["num_params"]),
            pm(r["val_rmse_aligned_mean"], r["val_rmse_aligned_std"], 2),
            pm(r["test_rmse_mean"], r["test_rmse_std"], 2),
            pm(r["test_nasa_mean"], r["test_nasa_std"], 0),
            f"{r['sec_per_epoch_mean']:.1f}",
        ]
        rows.append(bold_row(cells) if r["config"] == DEFAULT else cells)
    # Group rows: cell x window grid (9), wide Elman RNN (1), other caps (2).
    write(
        Path(out_dir) / "configs.tex",
        ["Cell", "$H$", "$W$", "$R_{\\max}$", "Params", "Val.\\ RMSE", "Test RMSE", "Test $S$", "s/epoch"],
        "lrrrrcccr",
        rows,
        midrules=(9, 10),
    )


def baselines_table(results_dir, out_dir):
    """Non-recurrent baselines, the default model, its seed ensemble, and published results."""
    b = pd.read_csv(Path(results_dir) / "baselines.csv")
    s = pd.read_csv(Path(results_dir) / "summary.csv").set_index("config")
    e = pd.read_csv(Path(results_dir) / "seed_ensemble.csv").set_index("config")
    labels = {
        "constant": "Constant (mean training target)",
        "linear_last": "Linear regression, final cycle only",
        "linear_window": "Ridge regression, flattened window",
        "mlp_window": "Fully connected net, flattened window",
    }
    rows = []
    for _, r in b.iterrows():
        seeded = r["n_runs"] > 1
        rows.append([
            labels[r["baseline"]],
            num(r["num_params"]),
            pm(r["val_rmse_mean"], r["val_rmse_std"], 2) if seeded else f"${r['val_rmse_mean']:.2f}$",
            pm(r["test_rmse_mean"], r["test_rmse_std"], 2) if seeded else f"${r['test_rmse_mean']:.2f}$",
            pm(r["test_nasa_mean"], r["test_nasa_std"], 0) if seeded else f"${num(r['test_nasa_mean'])}$",
        ])
    d = s.loc[DEFAULT]
    rows.append(bold_row([
        "LSTM (ours, default)",
        num(d["num_params"]),
        pm(d["val_rmse_mean"], d["val_rmse_std"], 2),
        pm(d["test_rmse_mean"], d["test_rmse_std"], 2),
        pm(d["test_nasa_mean"], d["test_nasa_std"], 0),
    ]))
    rows.append([
        "LSTM (ours), 5 seeds averaged",
        f"$5\\times${num(d['num_params'])}",
        "--",
        f"${e.loc[DEFAULT, 'ensemble_test_rmse']:.2f}$",
        f"${e.loc[DEFAULT, 'ensemble_test_nasa']:.0f}$",
    ])
    first_published = len(rows)
    for name, value in PUBLISHED:
        rows.append([name, "--", "--", f"${value:.2f}$", "--"])
    write(
        Path(out_dir) / "baselines.tex",
        ["Model", "Params", "Val.\\ RMSE", "Test RMSE", "Test $S$"],
        "lrccc",
        rows,
        midrules=(len(b), first_published),
    )


def cap_regimes_table(results_dir, out_dir):
    """Mean signed error (bias) and RMSE of the LSTM by true-RUL range, for each cap."""
    c = pd.read_csv(Path(results_dir) / "cap_regime_errors.csv")
    bins = ["<=50", "51-100", "101-125", ">125"]
    bin_labels = {"<=50": "$\\le 50$", "51-100": "51--100", "101-125": "101--125", ">125": "$> 125$"}
    caps = sorted(c["R_max"].unique())
    rows = []
    for rb in bins:
        sub = c[c["rul_bin"] == rb].set_index("R_max")
        row = [bin_labels[rb], str(int(sub["n_engines"].iloc[0]))]
        row += [f"${sub.loc[cap, 'bias_mean']:+.1f}$" for cap in caps]
        row += [f"${sub.loc[cap, 'rmse_mean']:.1f}$" for cap in caps]
        rows.append(row)
    header = ["True RUL", "Engines"]
    header += [f"\\multicolumn{{1}}{{c}}{{{cap}}}" for cap in caps] * 2
    lines = [
        "\\begin{tabular}{lr" + "r" * len(caps) + "r" * len(caps) + "}",
        "\\toprule",
        " & & \\multicolumn{%d}{c}{Bias (cycles) at $R_{\\max}=$} & \\multicolumn{%d}{c}{RMSE (cycles) at $R_{\\max}=$} \\\\"
        % (len(caps), len(caps)),
        "\\cmidrule(lr){3-%d}\\cmidrule(lr){%d-%d}" % (2 + len(caps), 3 + len(caps), 2 + 2 * len(caps)),
        " & ".join(header) + " \\\\",
        "\\midrule",
    ]
    lines += [" & ".join(r) + " \\\\" for r in rows]
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    path = Path(out_dir) / "cap_regimes.tex"
    path.write_text("\n".join(lines))
    print(f"wrote {path}")


def tuning_table(results_dir, out_dir):
    """Stage-1 validation tuning of the default LSTM (3 seeds per candidate)."""
    t = pd.read_csv(Path(results_dir) / "validation_tuning_summary.csv")
    names = {
        "default": "Default",
        "lr_5e-4": "Lower learning rate",
        "lr_2e-3": "Higher learning rate",
        "drop_0.1": "Less dropout",
        "drop_0.3": "More dropout",
        "bs_32": "Smaller batch",
        "bs_128": "Larger batch",
        "pat_15": "More patience",
    }
    rows = []
    for _, r in t.iterrows():
        cells = [
            names.get(r["candidate"], r["candidate"].replace("_", " ")),
            sci(r["lr"]),
            f"{r['dropout']:g}",
            str(int(r["batch_size"])),
            str(int(r["patience"])),
            pm(r["val_rmse_mean"], r["val_rmse_std"], 2),
        ]
        rows.append(cells)
    write(
        Path(out_dir) / "tuning.tex",
        ["Candidate", "LR", "Dropout", "Batch", "Patience", "Val.\\ RMSE"],
        "lrrrrc",
        rows,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--out-dir", type=str, default="tables")
    args = parser.parse_args()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    configs_table(args.results_dir, args.out_dir)
    baselines_table(args.results_dir, args.out_dir)
    cap_regimes_table(args.results_dir, args.out_dir)
    tuning_table(args.results_dir, args.out_dir)


if __name__ == "__main__":
    main()
