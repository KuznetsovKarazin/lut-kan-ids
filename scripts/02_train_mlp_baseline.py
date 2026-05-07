"""
02_train_mlp_baseline.py — Small MLP baseline for fair comparison with LUT-KAN.

Architecture: [n_features -> H -> H -> 1], ReLU activations, BCE loss.
Parameter count is intentionally matched to LUT-KAN budget.

Usage:
    python scripts/02_train_mlp_baseline.py
    python scripts/02_train_mlp_baseline.py --hidden 8 --epochs 300
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DATA_DIR    = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"


# ── Model ─────────────────────────────────────────────────────────────────────

class MLP(nn.Module):
    def __init__(self, n_in: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def size_bytes(self) -> int:
        """Float32 weight storage in bytes."""
        return self.count_params() * 4


# ── Training ──────────────────────────────────────────────────────────────────

def train(
    model: MLP,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int,
    lr: float,
    batch_size: int,
    patience: int,
    device: torch.device,
) -> dict:
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()

    Xt = torch.tensor(X_train, dtype=torch.float32, device=device)
    yt = torch.tensor(y_train, dtype=torch.float32, device=device)
    ds = TensorDataset(Xt, yt)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)

    Xv = torch.tensor(X_val, dtype=torch.float32, device=device)
    yv = torch.tensor(y_val, dtype=torch.float32)

    best_f1    = -1.0
    best_state = None
    no_improve = 0
    history    = []

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        for xb, yb in dl:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            epoch_loss += loss.item() * len(xb)
        epoch_loss /= len(ds)

        # Validate
        model.eval()
        with torch.no_grad():
            logits = model(Xv).cpu()
        preds = (torch.sigmoid(logits) >= 0.5).numpy().astype(int)
        val_f1 = f1_score(yv.numpy(), preds, zero_division=0)

        history.append({"epoch": epoch, "loss": epoch_loss, "val_f1": val_f1})

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.clone().cpu() for k, v in model.state_dict().items()}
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


# ── Evaluation ────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model: MLP, X: np.ndarray, y: np.ndarray, device: torch.device) -> dict:
    model.eval().to(device)
    Xt = torch.tensor(X, dtype=torch.float32, device=device)
    logits = model(Xt).cpu()
    probs  = torch.sigmoid(logits).numpy()
    preds  = (probs >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y, preds)),
        "f1":       float(f1_score(y, preds, zero_division=0)),
        "roc_auc":  float(roc_auc_score(y, probs)),
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main(hidden: int, epochs: int, lr: float, batch_size: int, patience: int) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load data
    X_train = np.load(DATA_DIR / "X_train.npy")
    X_val   = np.load(DATA_DIR / "X_val.npy")
    X_test  = np.load(DATA_DIR / "X_test.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")
    y_val   = np.load(DATA_DIR / "y_val.npy")
    y_test  = np.load(DATA_DIR / "y_test.npy")

    with open(DATA_DIR / "metadata.json") as f:
        meta = json.load(f)

    n_features = X_train.shape[1]
    print(f"\n[02] MLP baseline | n_features={n_features}, hidden={hidden}")
    print(f"     train={X_train.shape[0]}  val={X_val.shape[0]}  test={X_test.shape[0]}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"     device={device}")

    model = MLP(n_features, hidden)
    n_params = model.count_params()
    size_kb  = model.size_bytes() / 1024
    print(f"     params={n_params}  size={size_kb:.2f} KB (float32)")

    print(f"\n[02] Training ({epochs} epochs max, patience={patience})...")
    train_info = train(
        model, X_train, y_train, X_val, y_val,
        epochs=epochs, lr=lr, batch_size=batch_size,
        patience=patience, device=device,
    )

    print(f"\n[02] Evaluating on test set...")
    test_metrics = evaluate(model, X_test, y_test, device)
    val_metrics  = evaluate(model, X_val,  y_val,  device)

    # MCU SRAM estimate: weights + activations (rough)
    # float32 weights + two hidden layers of floats during inference
    sram_inference_bytes = model.size_bytes() + hidden * 4 * 3   # weights + 3 activation buffers
    # Note: TFLite INT8 reduces weight storage 4x but adds overhead; use float32 estimate
    sram_int8_estimate = n_params * 1 + hidden * 4 * 3  # INT8 weights + float32 activations

    result = {
        "model": "MLP",
        "architecture": f"[{n_features}→{hidden}→{hidden}→1]",
        "n_params": n_params,
        "size_kb_float32": round(size_kb, 3),
        "sram_inference_bytes_float32": sram_inference_bytes,
        "sram_inference_bytes_int8_estimate": sram_int8_estimate,
        "train_time_s": round(train_info["train_time_s"], 1),
        "best_val_f1": round(train_info["best_val_f1"], 4),
        "val":  {k: round(v, 4) for k, v in val_metrics.items()},
        "test": {k: round(v, 4) for k, v in test_metrics.items()},
        "hyperparams": {
            "hidden": hidden, "epochs": epochs, "lr": lr,
            "batch_size": batch_size, "patience": patience,
        },
        "feature_names": meta["feature_names"],
    }

    out_path = RESULTS_DIR / "mlp_baseline.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    # Save model checkpoint for hardware export (scripts/10_nodiv_firmware.py)
    torch.save(model.state_dict(), RESULTS_DIR / "mlp_baseline.pt")

    print(f"\n[02] ── Results ──────────────────────────────")
    print(f"     Test F1:      {test_metrics['f1']:.4f}")
    print(f"     Test Acc:     {test_metrics['accuracy']:.4f}")
    print(f"     Test ROC-AUC: {test_metrics['roc_auc']:.4f}")
    print(f"     Params:       {n_params}")
    print(f"     Size:         {size_kb:.2f} KB")
    print(f"     Train time:   {train_info['train_time_s']:.1f}s")
    print(f"\n[02] Saved → {out_path}")
    print(f"[02] Done. Run next: python scripts/03_train_lut_kan.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hidden",     type=int,   default=8)
    parser.add_argument("--epochs",     type=int,   default=500)
    parser.add_argument("--lr",         type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int,   default=256)
    parser.add_argument("--patience",   type=int,   default=50)
    args = parser.parse_args()
    main(args.hidden, args.epochs, args.lr, args.batch_size, args.patience)
