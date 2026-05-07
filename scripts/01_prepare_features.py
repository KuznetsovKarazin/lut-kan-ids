"""
01_prepare_features.py — Feature selection and data preparation.

Loads TON_IoT CSV, selects top-K most important features via LightGBM,
creates stratified train/val/test splits, saves as numpy arrays.

Usage:
    python scripts/01_prepare_features.py --csv data/train_test_network.csv
    python scripts/01_prepare_features.py --csv data/train_test_network.csv --top_k 24
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split

# Make src importable from scripts/
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.ids.preprocessing import load_and_prepare_data

OUT_DIR = ROOT / "data" / "processed"


def select_top_features(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: list[str],
    top_k: int,
) -> tuple[np.ndarray, list[str]]:
    """Fit a fast LightGBM and return indices of top-k features by importance."""
    print(f"[feature selection] fitting LightGBM for importance (n_features={len(feature_names)})...")
    clf = lgb.LGBMClassifier(
        n_estimators=200,
        num_leaves=31,
        learning_rate=0.1,
        n_jobs=-1,
        random_state=42,
        verbose=-1,
    )
    clf.fit(X_train, y_train)
    importances = clf.feature_importances_

    top_idx = np.argsort(importances)[::-1][:top_k]
    top_idx_sorted = np.sort(top_idx)          # keep original column order
    top_names = [feature_names[i] for i in top_idx_sorted]

    print(f"[feature selection] top {top_k} features selected:")
    for rank, i in enumerate(np.argsort(importances)[::-1][:top_k], 1):
        print(f"  {rank:2d}. {feature_names[i]:40s}  importance={importances[i]:.0f}")

    return top_idx_sorted, top_names


def main(csv_path: str, top_k: int) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── 1. Load & preprocess ─────────────────────────────────────────────────
    print(f"\n[01] Loading data from: {csv_path}")
    X_full, X_test_raw, y_full, y_test_raw, feature_names, preprocessor = (
        load_and_prepare_data(
            csv_path=csv_path,
            target_col="label",
            test_size=0.20,
            random_state=42,
            leakage_base=str(ROOT / "results"),
            model_name="feature_selection",
        )
    )
    print(f"[01] Full train pool: {X_full.shape}, test: {X_test_raw.shape}")
    print(f"[01] Total features after encoding: {X_full.shape[1]}")

    # ── 2. Split train/val from the full training pool ────────────────────────
    X_train_raw, X_val_raw, y_train, y_val = train_test_split(
        X_full, y_full, test_size=0.25, random_state=42, stratify=y_full
    )
    # 0.80 * 0.75 = 0.60 train | 0.80 * 0.25 = 0.20 val | 0.20 test
    print(f"[01] Split → train:{X_train_raw.shape[0]}  val:{X_val_raw.shape[0]}  test:{X_test_raw.shape[0]}")

    # ── 3. Feature selection on train only ───────────────────────────────────
    top_idx, top_names = select_top_features(X_train_raw, y_train, feature_names, top_k)

    X_train = X_train_raw[:, top_idx]
    X_val   = X_val_raw[:, top_idx]
    X_test  = X_test_raw[:, top_idx]

    # ── 4. Save ───────────────────────────────────────────────────────────────
    np.save(OUT_DIR / "X_train.npy", X_train.astype(np.float32))
    np.save(OUT_DIR / "X_val.npy",   X_val.astype(np.float32))
    np.save(OUT_DIR / "X_test.npy",  X_test.astype(np.float32))
    np.save(OUT_DIR / "y_train.npy", y_train.astype(np.float32))
    np.save(OUT_DIR / "y_val.npy",   y_val.astype(np.float32))
    np.save(OUT_DIR / "y_test.npy",  y_test_raw.astype(np.float32))

    metadata = {
        "n_features": top_k,
        "feature_names": top_names,
        "feature_indices_in_full": top_idx.tolist(),
        "n_train": int(X_train.shape[0]),
        "n_val":   int(X_val.shape[0]),
        "n_test":  int(X_test.shape[0]),
        "n_features_before_selection": int(X_full.shape[1]),
        "class_balance_train": {
            "normal": int((y_train == 0).sum()),
            "attack": int((y_train == 1).sum()),
        },
    }
    with open(OUT_DIR / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\n[01] Saved to {OUT_DIR}/")
    print(f"     X_train: {X_train.shape}  X_val: {X_val.shape}  X_test: {X_test.shape}")
    print(f"     metadata.json written")
    print(f"\n[01] Done. Run next: python scripts/02_train_mlp_baseline.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv",   required=True, help="Path to train_test_network.csv")
    parser.add_argument("--top_k", type=int, default=16, help="Number of features to select (default: 16)")
    args = parser.parse_args()
    main(args.csv, args.top_k)
