"""Preprocessing for C-MAPSS FD001 (proposal Section 3.2).

Turns the raw text files in data/raw/ into windowed arrays for the RNN:

    from data.preprocess_data import make_datasets
    ds = make_datasets(W=30, R_max=125, seed=0)
    ds["X_train"].shape   # (N_train, W, 14)
    ds["y_train"].shape   # (N_train,)   capped RUL in cycles

Targets are returned in cycles. The model trains on z = y / R_max, so divide
by ds["R_max"] in the training code (test labels are uncapped, see below).

Run this file directly to print summary stats and run sanity checks:
    python data/preprocess_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path(__file__).resolve().parent / "raw"

COLUMNS = ["unit", "cycle", "os1", "os2", "os3"] + [f"s{i}" for i in range(1, 22)]

# s1, s5, s10, s16, s18, s19 are constant in FD001; s6 takes only two values.
DROPPED_SENSORS = ["s1", "s5", "s6", "s10", "s16", "s18", "s19"]
# One operating condition in FD001, so the settings carry no useful signal.
DROPPED_SETTINGS = ["os1", "os2", "os3"]
SENSORS = [c for c in COLUMNS[5:] if c not in DROPPED_SENSORS]  # 14 sensors

N_VAL_ENGINES = 20


# ---------------------------------------------------------------- loading ---

def load_raw(raw_dir=RAW_DIR):
    """Load FD001 train/test trajectories and the true test RUL labels.

    Files are space separated with trailing spaces, hence sep=r"\\s+".
    Returns (train_df, test_df, test_rul) where test_rul[i] is the true RUL
    at the last recorded cycle of test unit i + 1.
    """
    raw_dir = Path(raw_dir)
    train = pd.read_csv(raw_dir / "train_FD001.txt", sep=r"\s+", header=None, names=COLUMNS)
    test = pd.read_csv(raw_dir / "test_FD001.txt", sep=r"\s+", header=None, names=COLUMNS)
    test_rul = pd.read_csv(raw_dir / "RUL_FD001.txt", sep=r"\s+", header=None)[0].to_numpy()
    for df in (train, test):
        df[["unit", "cycle"]] = df[["unit", "cycle"]].astype(int)
    return train, test, test_rul


def drop_unhelpful_columns(df):
    """Step 2: keep unit, cycle and the 14 informative sensors."""
    return df.drop(columns=(DROPPED_SENSORS + DROPPED_SETTINGS))


# ---------------------------------------------------------------- targets ---

def add_rul_target(df, R_max):
    """Step 3: piecewise-linear target y = min(C_max - cycle, R_max).

    Only valid for training data, where every engine runs to failure.
    """
    df = df.copy()
    c_max = df.groupby("unit")["cycle"].transform("max")
    df["RUL"] = c_max - df["cycle"]
    df["y"] = df["RUL"].clip(upper=R_max)
    return df


# ------------------------------------------------------------------ split ---

def split_engines(units, seed, n_val=N_VAL_ENGINES):
    """Step 4: split engine ids (not rows) so no engine is in both sets."""
    rng = np.random.default_rng(seed)
    units = np.array(sorted(units))
    val = np.sort(rng.choice(units, size=n_val, replace=False))
    fit = np.setdiff1d(units, val)
    return fit, val


# -------------------------------------------------------------- normalize ---

def fit_minmax(df):
    """Step 5: per-sensor min and max, computed on the fitting engines only."""
    return {"min": df[SENSORS].min(), "max": df[SENSORS].max()}


def apply_minmax(df, stats):
    """Map sensors to [0, 1] using training stats.

    Validation/test values may land slightly outside [0, 1]; this is expected
    and deliberately not clipped.
    """
    df = df.copy()
    df[SENSORS] = (df[SENSORS] - stats["min"]) / (stats["max"] - stats["min"])
    return df


# ---------------------------------------------------------------- windows ---

def make_windows(df, W, return_meta=False):
    """Step 6 (train/val): every length-W window with stride 1, per engine.

    The label is the capped target y at the window's final cycle. Windows
    never cross engine boundaries. Returns X (N, W, 14) and y (N,).
    """
    X, y, y_raw, units, cycles = [], [], [], [], []
    for unit_id, g in df.sort_values(["unit", "cycle"]).groupby("unit"):
        feats = g[SENSORS].to_numpy(dtype=np.float32)
        targets = g["y"].to_numpy(dtype=np.float32)
        if len(g) < W:
            continue
        windows = np.lib.stride_tricks.sliding_window_view(feats, W, axis=0)
        X.append(windows.transpose(0, 2, 1))
        y.append(targets[W - 1:])
        if return_meta:
            y_raw.append(g["RUL"].to_numpy(dtype=np.float32)[W - 1:])
            cyc = g["cycle"].to_numpy(dtype=np.int64)[W - 1:]
            cycles.append(cyc)
            units.append(np.full(len(cyc), unit_id, dtype=np.int64))
    X_arr, y_arr = np.concatenate(X), np.concatenate(y)
    if return_meta:
        meta = {
            "y_uncapped": np.concatenate(y_raw),
            "units": np.concatenate(units),
            "cycles": np.concatenate(cycles),
        }
        return X_arr, y_arr, meta
    return X_arr, y_arr


def make_test_windows(df, test_rul, W):
    """Step 6 (test): the last W cycles of each test engine, one per engine.

    Labels are the true, uncapped RUL from RUL_FD001.txt.
    """
    X = []
    for _, g in df.sort_values(["unit", "cycle"]).groupby("unit"):
        if len(g) < W:
            raise ValueError(f"Test unit {g['unit'].iat[0]} has only {len(g)} cycles (< W={W})")
        X.append(g[SENSORS].to_numpy(dtype=np.float32)[-W:])
    return np.stack(X), test_rul.astype(np.float32)


def make_test_trajectories(unit_ids, W=30, R_max=125, seed=42, raw_dir=RAW_DIR):
    train, test, test_rul = load_raw(raw_dir)
    train = add_rul_target(drop_unhelpful_columns(train), R_max)
    test = drop_unhelpful_columns(test)

    fit_units, _ = split_engines(train["unit"].unique(), seed)
    stats = fit_minmax(train[train["unit"].isin(fit_units)])
    test = apply_minmax(test, stats)

    trajectories = {}
    for unit_id in unit_ids:
        g = test[test["unit"] == unit_id].sort_values("cycle")
        feats = g[SENSORS].to_numpy(dtype=np.float32)
        cycles = g["cycle"].to_numpy(dtype=np.int64)
        windows = np.lib.stride_tricks.sliding_window_view(feats, W, axis=0).transpose(0, 2, 1)
        final_rul = float(test_rul[unit_id - 1])
        true_rul = final_rul + (cycles[-1] - cycles[W - 1:])
        trajectories[int(unit_id)] = {
            "X": windows,
            "cycles": cycles[W - 1:],
            "true_rul": true_rul.astype(np.float32),
        }
    return trajectories


# ------------------------------------------------------------------ entry ---

def make_datasets(W=30, R_max=125, seed=0, raw_dir=RAW_DIR):
    """Step 7: run the full pipeline for one (W, R_max, seed) configuration.

    Returns a dict with numpy arrays:
        X_train, y_train   windows from the 80 fitting engines (capped y)
        X_val,   y_val     windows from the 20 held-out engines (capped y)
        X_test,  y_test    final window of each of the 100 test engines
                           (uncapped true RUL)
    plus metadata: train_units, val_units, minmax (dict of per-sensor
    min/max lists), sensors, W, R_max, seed.
    """
    train, test, test_rul = load_raw(raw_dir)
    train = add_rul_target(drop_unhelpful_columns(train), R_max)
    test = drop_unhelpful_columns(test)

    fit_units, val_units = split_engines(train["unit"].unique(), seed)
    fit_df = train[train["unit"].isin(fit_units)]
    val_df = train[train["unit"].isin(val_units)]

    stats = fit_minmax(fit_df)
    fit_df, val_df, test = (apply_minmax(d, stats) for d in (fit_df, val_df, test))

    X_train, y_train = make_windows(fit_df, W)
    X_val, y_val, val_meta = make_windows(val_df, W, return_meta=True)
    X_test, y_test = make_test_windows(test, test_rul, W)

    return {
        "X_train": X_train, "y_train": y_train,
        "X_val": X_val, "y_val": y_val,
        "y_val_uncapped": val_meta["y_uncapped"],
        "val_window_units": val_meta["units"],
        "val_window_cycles": val_meta["cycles"],
        "X_test": X_test, "y_test": y_test,
        "train_units": fit_units, "val_units": val_units,
        "minmax": {"min": stats["min"].tolist(), "max": stats["max"].tolist()},
        "sensors": list(SENSORS), "W": W, "R_max": R_max, "seed": seed,
    }


# ---------------------------------------------------------- sanity checks ---

def _sanity_check(W=30, R_max=125, seed=0):
    """Step 8: check shapes, counts and labels for one configuration."""
    ds = make_datasets(W, R_max, seed)
    train, test, test_rul = load_raw()

    assert len(SENSORS) == 14
    for split in ("train", "val", "test"):
        X, y = ds[f"X_{split}"], ds[f"y_{split}"]
        assert X.ndim == 3 and X.shape[1:] == (W, 14), (split, X.shape)
        assert len(X) == len(y)
        assert not np.isnan(X).any() and not np.isnan(y).any(), split

    # Split is by engine and covers all 100 engines exactly once.
    assert len(ds["train_units"]) == 80 and len(ds["val_units"]) == 20
    assert not set(ds["train_units"]) & set(ds["val_units"])

    # Window count = sum over engines of (length - W + 1).
    lengths = train.groupby("unit").size()
    assert len(ds["X_train"]) == (lengths[ds["train_units"]] - W + 1).sum()
    assert len(ds["X_val"]) == (lengths[ds["val_units"]] - W + 1).sum()

    # Fitting data spans exactly [0, 1]; targets respect the cap.
    assert np.isclose(ds["X_train"].min(), 0) and np.isclose(ds["X_train"].max(), 1)
    assert ds["y_train"].max() == R_max and ds["y_train"].min() == 0
    assert len(ds["y_val_uncapped"]) == len(ds["y_val"])
    assert len(ds["val_window_units"]) == len(ds["y_val"])
    assert len(ds["val_window_cycles"]) == len(ds["y_val"])
    assert np.all(ds["y_val_uncapped"] >= ds["y_val"])

    # Each test window equals that engine's last W normalized cycles.
    lo, hi = np.array(ds["minmax"]["min"]), np.array(ds["minmax"]["max"])
    last = test[test["unit"] == 1].sort_values("cycle")[SENSORS].to_numpy()[-W:]
    assert np.allclose(ds["X_test"][0], (last - lo) / (hi - lo), atol=1e-5)
    assert np.array_equal(ds["y_test"], test_rul)  # uncapped

    return ds


if __name__ == "__main__":
    for W in (10, 20, 30):
        for R_max in (100, 125, 150):
            _sanity_check(W, R_max)
    ds = make_datasets()
    print("All sanity checks passed for W in {10,20,30} x R_max in {100,125,150}.")
    print(f"Sensors ({len(ds['sensors'])}): {', '.join(ds['sensors'])}")
    print(f"Default config: W={ds['W']}, R_max={ds['R_max']}, seed={ds['seed']}")
    for split in ("train", "val", "test"):
        X, y = ds[f"X_{split}"], ds[f"y_{split}"]
        print(f"  {split:5s} X{X.shape}  y{y.shape}  "
              f"x in [{X.min():.3f}, {X.max():.3f}]  y in [{y.min():.0f}, {y.max():.0f}]")
    print(f"  val engines: {ds['val_units'].tolist()}")
