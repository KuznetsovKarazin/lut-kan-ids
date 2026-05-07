"""
04_simulate_ondevice.py — Simulate on-device LUT-KAN training.

Reproduces MCU training constraints:
  - SGD optimizer (no Adam — too expensive on MCU)
  - lr=2.0 flat (validated in M6a/M6b hardware experiments)
  - fp16 gradient accumulation (integer-friendly, validated = no accuracy loss)
  - Identical architecture to script 03

Goal: verify that on-device training reaches the same F1 as server-side Adam.
This is the core claim of the project.

Usage:
    python scripts/04_simulate_ondevice.py
    python scripts/04_simulate_ondevice.py --K 4 --L 8 --hidden 8
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.lut_kan import LUTKANStack
from src.lut_kan.training_utils import ema_update_norms, freeze_norms, trainable_params

DATA_DIR    = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"


# ── fp16 gradient accumulation (MCU simulation) ───────────────────────────────

def fp16_grad_step(model: LUTKANStack, lr: float) -> None:
    """
    Simulate fp16 gradient accumulation as done on Cortex-M4/RISC-V.

    On MCU: gradients are computed in float32 then cast to fp16 for storage
    and accumulation. This halves the SRAM needed for gradient buffers.
    Validated in M6a: zero accuracy degradation vs float32 SGD.
    """
    with torch.no_grad():
        for param in model.parameters():
            if param.grad is None:
                continue
            # Cast gradient to fp16, then back to float32 (simulates MCU accumulation)
            grad_fp16 = param.grad.to(torch.float16).to(torch.float32)
            param.data -= lr * grad_fp16
            param.grad.zero_()


@torch.no_grad()
def evaluate(model: LUTKANStack, X: np.ndarray, y: np.ndarray) -> dict:
    model.eval()
    Xt = torch.tensor(X, dtype=torch.float32)
    logits = model(Xt).squeeze(-1).cpu().numpy()
    probs  = 1.0 / (1.0 + np.exp(-logits))
    preds  = (probs >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y, preds)),
        "f1":       float(f1_score(y, preds, zero_division=0)),
        "roc_auc":  float(roc_auc_score(y, probs)),
    }


def train_ondevice(
    model: LUTKANStack,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int,
    lr: float,
    batch_size: int,
    patience: int,
) -> dict:
    """
    SGD training loop with fp16 gradient simulation.
    Mirrors the on-device training loop validated in M6a hardware experiments.
    """
    Xt = torch.tensor(X_train, dtype=torch.float32)
    yt = torch.tensor(y_train, dtype=torch.float32)
    ds = TensorDataset(Xt, yt)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)

    best_f1    = -1.0
    best_state = None
    no_improve = 0
    history    = []

    # Calibrate norms before training (sets domain from data percentiles)
    model.calibrate(Xt)

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0

        for xb, yb in dl:
            # EMA norm tracking (runs without gradients, like on MCU)
            ema_update_norms(model, xb, alpha=0.05)

            logits = model(xb).squeeze(-1)
            loss   = F.binary_cross_entropy_with_logits(logits, yb)
            loss.backward()
            # fp16 gradient step (MCU simulation)
            fp16_grad_step(model, lr)
            epoch_loss += loss.item() * len(xb)

        epoch_loss /= len(ds)

        model.eval()
        with torch.no_grad():
            Xv = torch.tensor(X_val, dtype=torch.float32)
            logits_v = model(Xv).squeeze(-1).numpy()
        probs_v = 1.0 / (1.0 + np.exp(-logits_v))
        preds_v = (probs_v >= 0.5).astype(int)
        val_f1  = float(f1_score(y_val, preds_v, zero_division=0))

        history.append({"epoch": epoch, "loss": epoch_loss, "val_f1": val_f1})

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  [early stop] epoch {epoch}, best val_f1={best_f1:.4f}")
                break

        if epoch % 50 == 0 or epoch == 1:
            print(f"  epoch {epoch:4d} | loss={epoch_loss:.4f} | val_f1={val_f1:.4f}")

    train_time = time.perf_counter() - t0
    model.load_state_dict(best_state)
    return {"history": history, "best_val_f1": best_f1, "train_time_s": train_time}


def main(K: int, L: int, hidden: int, epochs: int, lr: float,
         batch_size: int, patience: int) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    X_train = np.load(DATA_DIR / "X_train.npy")
    X_val   = np.load(DATA_DIR / "X_val.npy")
    X_test  = np.load(DATA_DIR / "X_test.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")
    y_val   = np.load(DATA_DIR / "y_val.npy")
    y_test  = np.load(DATA_DIR / "y_test.npy")

    with open(DATA_DIR / "metadata.json") as f:
        meta = json.load(f)

    n_features = X_train.shape[1]
    dims = [n_features, hidden, 1]

    print(f"\n[04] LUT-KAN on-device simulation | K={K} L={L} dims={dims}")
    print(f"     SGD lr={lr} (validated on ESP32-C3 in M6a/M6b)")
    print(f"     fp16 gradient accumulation enabled")

    # Build model (same architecture as script 03)
    model = LUTKANStack(dims=dims, K=K, L=L, smooth_norms=True)
    model.cheby_init(scale=1.5, noise=0.05)
    model.calibrate(torch.tensor(X_train, dtype=torch.float32))

    n_params = sum(p.numel() for p in model.parameters())
    print(f"     params={n_params}")

    print(f"\n[04] Training ({epochs} epochs max, patience={patience})...")
    train_info = train_ondevice(
        model, X_train, y_train, X_val, y_val,
        epochs=epochs, lr=lr, batch_size=batch_size, patience=patience,
    )

    print(f"\n[04] Evaluating on test set...")
    test_metrics = evaluate(model, X_test, y_test)
    val_metrics  = evaluate(model, X_val,  y_val)

    # Load server result for comparison
    server_f1 = None
    server_path = RESULTS_DIR / "lut_kan_server.json"
    if server_path.exists():
        with open(server_path) as f:
            server_result = json.load(f)
        server_f1 = server_result["test"]["f1"]

    result = {
        "model": "LUT-KAN-ondevice-sim",
        "architecture": f"{dims}",
        "K": K, "L": L,
        "n_params": n_params,
        "optimizer": "SGD",
        "lr": lr,
        "fp16_grad": True,
        "train_time_s": round(train_info["train_time_s"], 1),
        "best_val_f1": round(train_info["best_val_f1"], 4),
        "val":  {k: round(v, 4) for k, v in val_metrics.items()},
        "test": {k: round(v, 4) for k, v in test_metrics.items()},
        "vs_server_f1_delta": round(test_metrics["f1"] - server_f1, 4) if server_f1 else None,
        "hyperparams": {
            "K": K, "L": L, "hidden": hidden, "epochs": epochs,
            "lr": lr, "batch_size": batch_size, "patience": patience,
        },
        "feature_names": meta["feature_names"],
    }

    out_path = RESULTS_DIR / "lut_kan_ondevice_sim.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n[04] ── Results ──────────────────────────────")
    print(f"     Test F1:      {test_metrics['f1']:.4f}")
    print(f"     Test Acc:     {test_metrics['accuracy']:.4f}")
    print(f"     Test ROC-AUC: {test_metrics['roc_auc']:.4f}")
    if server_f1 is not None:
        delta = test_metrics["f1"] - server_f1
        print(f"     vs server F1: {delta:+.4f} ({'✓ within tolerance' if abs(delta) < 0.005 else '⚠ gap detected'})")
    print(f"     Train time:   {train_info['train_time_s']:.1f}s")
    print(f"\n[04] Saved → {out_path}")
    print(f"[04] Done. Run next: python scripts/05_compare_results.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--K",          type=int,   default=4)
    parser.add_argument("--L",          type=int,   default=8)
    parser.add_argument("--hidden",     type=int,   default=8)
    parser.add_argument("--epochs",     type=int,   default=500)
    parser.add_argument("--lr",         type=float, default=2.0)   # M6b validated
    parser.add_argument("--batch_size", type=int,   default=256)
    parser.add_argument("--patience",   type=int,   default=50)
    args = parser.parse_args()
    main(args.K, args.L, args.hidden, args.epochs, args.lr,
         args.batch_size, args.patience)
