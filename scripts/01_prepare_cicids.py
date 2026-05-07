"""
01_prepare_cicids.py — Feature selection and data preparation for CICIDS-2017.

Loads all daily CSV files from GeneratedLabelledFlows.zip (or directory),
cleans Inf/NaN, binary-labels (BENIGN=0, everything else=1),
selects top-K features via LightGBM, creates stratified train/val/test splits,
saves as numpy arrays in data/processed/ — same format as 01_prepare_features.py
so scripts 02–13 work unchanged.

Known CICIDS quirks handled:
  - Column names have leading whitespace (' Flow Duration' → 'Flow Duration')
  - Several columns contain Inf values (→ replace with NaN → drop rows)
  - Label column is ' Label' (with leading space) in all files
  - Heavy class imbalance: ~83% BENIGN

Usage:
    # From zip (recommended):
    python scripts/01_prepare_cicids.py --zip data/GeneratedLabelledFlows.zip

    # From directory of already-extracted CSVs:
    python scripts/01_prepare_cicids.py --dir data/cicids2017/

    # Adjust feature count:
    python scripts/01_prepare_cicids.py --zip data/GeneratedLabelledFlows.zip --top_k 20
"""
from __future__ import annotations
import argparse
import json
import sys
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT    = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "processed"

# Columns to drop regardless (timestamps, IPs, ports — not useful as features
# for MCU deployment, and can cause data leakage across days)
ALWAYS_DROP = [
    "Flow ID", "Source IP", "Destination IP", "Source Port",
    "Destination Port", "Timestamp", "Label",
]

# These numeric columns are known to contain Inf in CICIDS-2017
INF_PRONE = [
    "Flow Bytes/s", "Flow Packets/s",
    "Flow IAT Mean", "Flow IAT Std",
    "Fwd IAT Mean", "Fwd IAT Std",
    "Bwd IAT Mean", "Bwd IAT Std",
]


# ── I/O helpers ──────────────────────────────────────────────────────────────

def _read_csv_bytes(data: bytes) -> pd.DataFrame:
    """Read one CICIDS CSV, strip column whitespace, normalise label.

    Several CICIDS-2017 files (e.g. Thursday WebAttacks) are encoded in
    Windows-1252 rather than UTF-8.  Try UTF-8 first, fall back to latin-1
    which decodes every byte without error.
    """
    for enc in ("utf-8", "latin-1"):
        try:
            df = pd.read_csv(BytesIO(data), encoding=enc, low_memory=False)
            df.columns = df.columns.str.strip()
            if "Label" not in df.columns:
                raise ValueError("No 'Label' column found after stripping whitespace")
            return df
        except UnicodeDecodeError:
            continue
    raise ValueError("Could not decode CSV with utf-8 or latin-1")


def load_all_csvs(zip_path: Path | None, dir_path: Path | None) -> pd.DataFrame:
    """Load and concatenate all daily CICIDS CSVs."""
    dfs = []

    if zip_path is not None:
        print(f"[01] Reading CSVs from zip: {zip_path}")
        with zipfile.ZipFile(zip_path) as zf:
            csv_names = sorted(n for n in zf.namelist() if n.endswith(".csv"))
            if not csv_names:
                raise ValueError("No .csv files found in zip")
            for name in csv_names:
                print(f"     {name} …", end=" ", flush=True)
                data = zf.read(name)
                df   = _read_csv_bytes(data)
                print(f"{len(df):,} rows, label dist: {df['Label'].value_counts().to_dict()}")
                dfs.append(df)
    elif dir_path is not None:
        print(f"[01] Reading CSVs from directory: {dir_path}")
        csv_files = sorted(dir_path.glob("*.csv"))
        if not csv_files:
            raise ValueError(f"No .csv files found in {dir_path}")
        for p in csv_files:
            print(f"     {p.name} …", end=" ", flush=True)
            df = pd.read_csv(p, encoding="utf-8", low_memory=False)
            df.columns = df.columns.str.strip()
            print(f"{len(df):,} rows")
            dfs.append(df)
    else:
        raise ValueError("Provide either --zip or --dir")

    combined = pd.concat(dfs, ignore_index=True)
    print(f"[01] Total rows: {len(combined):,}")
    return combined


# ── Cleaning ─────────────────────────────────────────────────────────────────

def clean(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Clean CICIDS dataframe → (X float32, y int, feature_names)."""

    # Binary label
    y = (df["Label"].str.strip().str.upper() != "BENIGN").astype(int)

    # Drop always-drop columns (case-insensitive)
    drop = [c for c in df.columns
            if c in ALWAYS_DROP or c.upper() in [d.upper() for d in ALWAYS_DROP]]
    X = df.drop(columns=drop, errors="ignore")

    print(f"[01] After dropping ID/Label cols: {X.shape[1]} feature columns")

    # Keep only numeric columns
    X = X.select_dtypes(include=[np.number])
    print(f"[01] Numeric columns: {X.shape[1]}")

    # Replace Inf with NaN, then drop rows with any NaN
    X = X.replace([np.inf, -np.inf], np.nan)
    n_before = len(X)
    mask     = X.isna().any(axis=1)
    X        = X[~mask]
    y        = y[~mask]
    print(f"[01] Dropped {mask.sum():,} rows with Inf/NaN  ({n_before:,} → {len(X):,})")

    # Drop duplicate rows
    n_before = len(X)
    combined = pd.concat([X, y.rename("__y__")], axis=1)
    combined = combined.drop_duplicates()
    X = combined.drop(columns=["__y__"])
    y = combined["__y__"]
    print(f"[01] Dropped {n_before - len(X):,} duplicate rows  ({len(X):,} remain)")

    # Class balance report
    n_attack = int((y == 1).sum())
    n_benign = int((y == 0).sum())
    print(f"[01] Class balance: BENIGN={n_benign:,} ({100*n_benign/len(y):.1f}%)  "
          f"ATTACK={n_attack:,} ({100*n_attack/len(y):.1f}%)")

    feature_names = X.columns.tolist()
    return X.values.astype(np.float32), y.values.astype(int), feature_names


# ── Feature selection ─────────────────────────────────────────────────────────

def select_top_features(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: list[str],
    top_k: int,
) -> tuple[np.ndarray, list[str]]:
    print(f"[01] LightGBM feature selection (n_features={len(feature_names)}, top_k={top_k}) …")
    clf = lgb.LGBMClassifier(
        n_estimators=200,
        num_leaves=31,
        learning_rate=0.1,
        n_jobs=-1,
        random_state=42,
        verbose=-1,
        class_weight="balanced",   # CICIDS is imbalanced
    )
    clf.fit(X_train, y_train)
    importances = clf.feature_importances_

    top_idx        = np.argsort(importances)[::-1][:top_k]
    top_idx_sorted = np.sort(top_idx)
    top_names      = [feature_names[i] for i in top_idx_sorted]

    print(f"[01] Top {top_k} features:")
    for rank, i in enumerate(np.argsort(importances)[::-1][:top_k], 1):
        print(f"  {rank:2d}. {feature_names[i]:45s}  importance={importances[i]:.0f}")

    return top_idx_sorted, top_names


# ── Leakage report ────────────────────────────────────────────────────────────

def leakage_report(X: np.ndarray, y: np.ndarray, names: list[str]) -> None:
    corrs = {}
    for i, name in enumerate(names):
        col = X[:, i]
        if col.std() > 0:
            corrs[name] = float(abs(np.corrcoef(col, y)[0, 1]))
    top = dict(sorted(corrs.items(), key=lambda kv: kv[1], reverse=True)[:20])

    out = ROOT / "results" / "models" / "feature_selection_cicids"
    out.mkdir(parents=True, exist_ok=True)
    (out / "leakage_report.json").write_text(
        json.dumps({"top_abs_corr_with_label": top}, indent=2)
    )
    print("[01] Leakage report saved →", out / "leakage_report.json")
    print("     Top-5 correlations:", list(top.items())[:5])


# ── Main ─────────────────────────────────────────────────────────────────────

def main(zip_path: Path | None, dir_path: Path | None, top_k: int) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load
    df = load_all_csvs(zip_path, dir_path)

    # 2. Clean
    X_all, y_all, feature_names = clean(df)
    del df

    # 3. Split: 60% train | 20% val | 20% test (stratified)
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X_all, y_all, test_size=0.20, random_state=42, stratify=y_all
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=0.25, random_state=42, stratify=y_tmp
    )
    print(f"[01] Split → train:{len(X_train):,}  val:{len(X_val):,}  test:{len(X_test):,}")

    # 4. Feature selection on train only
    top_idx, top_names = select_top_features(X_train, y_train, feature_names, top_k)
    X_train = X_train[:, top_idx]
    X_val   = X_val[:, top_idx]
    X_test  = X_test[:, top_idx]

    # 5. Leakage report
    leakage_report(X_train, y_train, top_names)

    # 6. Save — same filenames as TON_IoT pipeline
    np.save(OUT_DIR / "X_train.npy", X_train)
    np.save(OUT_DIR / "X_val.npy",   X_val)
    np.save(OUT_DIR / "X_test.npy",  X_test)
    np.save(OUT_DIR / "y_train.npy", y_train.astype(np.float32))
    np.save(OUT_DIR / "y_val.npy",   y_val.astype(np.float32))
    np.save(OUT_DIR / "y_test.npy",  y_test.astype(np.float32))

    metadata = {
        "dataset":         "CICIDS-2017",
        "source":          "GeneratedLabelledFlows",
        "n_features":      top_k,
        "feature_names":   top_names,
        "feature_indices_in_full": top_idx.tolist(),
        "n_train":         int(len(X_train)),
        "n_val":           int(len(X_val)),
        "n_test":          int(len(X_test)),
        "n_features_before_selection": len(feature_names),
        "class_balance_train": {
            "benign": int((y_train == 0).sum()),
            "attack": int((y_train == 1).sum()),
        },
        "binary_label": "BENIGN=0, all attack types=1",
    }
    (OUT_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2))

    print(f"\n[01] Saved to {OUT_DIR}/")
    print(f"     X_train: {X_train.shape}  X_val: {X_val.shape}  X_test: {X_test.shape}")
    print(f"\n[01] Done. Run next: python scripts/02_train_mlp_baseline.py")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--zip", type=Path,
                     help="Path to GeneratedLabelledFlows.zip")
    src.add_argument("--dir", type=Path,
                     help="Path to directory containing extracted .csv files")
    ap.add_argument("--top_k", type=int, default=16,
                    help="Number of features to select (default: 16, matches firmware N_IN)")
    args = ap.parse_args()
    main(args.zip, args.dir, args.top_k)
