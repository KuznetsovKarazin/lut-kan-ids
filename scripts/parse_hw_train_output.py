"""
parse_hw_train_output.py — Parse Serial Monitor output from on-device training firmware.

Usage:
    python scripts/parse_hw_train_output.py serial_output.txt
    python scripts/parse_hw_train_output.py serial_output.txt --out results/my_result.json
    python scripts/parse_hw_train_output.py serial_output.txt --labels data/processed/y_val.npy

The firmware (hardware/ids_train_lut_kan_8h_k4l8/main.cpp) prints:
    EP 1 L=0.1886 f1=0.9598 bf=0.9598 es=10.3 ts=10
    ...
    EARLY_STOP=33
    DONE best_f1=0.9860 best_ep=13 final_f1=0.9831 total_s=338
    LOGITS_START
    9.86993
    ...  (N_VAL lines)
    LOGITS_END
"""
from __future__ import annotations
import argparse, json, re
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _roc_auc(logits, labels):
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.0
    auc = 0
    for l, y in sorted(zip(logits, labels), reverse=True):
        if y == 0:
            auc += sum(1 for ll, yy in zip(logits, labels) if yy == 1 and ll <= l)
    return auc / (n_pos * n_neg)


def _metrics(logits, labels):
    preds = [1 if l > 0 else 0 for l in logits]
    tp = sum(p == 1 and y == 1 for p, y in zip(preds, labels))
    fp = sum(p == 1 and y == 0 for p, y in zip(preds, labels))
    fn = sum(p == 0 and y == 1 for p, y in zip(preds, labels))
    tn = sum(p == 0 and y == 0 for p, y in zip(preds, labels))
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec  = tp / (tp + fn) if (tp + fn) else 0.0
    f1   = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    acc  = (tp + tn) / len(preds)
    auc  = _roc_auc(logits, labels)
    return {"f1": round(f1, 4), "accuracy": round(acc, 4), "roc_auc": round(auc, 4)}


def parse(text: str, labels_path: Path | None = None) -> dict:
    lines = text.splitlines()

    free_heap = None
    for line in lines:
        if m := re.search(r"FREE_HEAP=(\d+)", line):
            free_heap = int(m.group(1))

    history = []
    for line in lines:
        m = re.match(r"EP\s+(\d+)\s+L=([\d.]+)\s+f1=([\d.]+)\s+bf=([\d.]+)\s+es=([\d.]+)\s+ts=(\d+)", line)
        if m:
            history.append({"ep": int(m.group(1)), "loss": float(m.group(2)),
                            "f1": float(m.group(3)), "bf": float(m.group(4)),
                            "es": float(m.group(5)), "ts": int(m.group(6))})

    best_f1 = best_ep = final_f1 = total_s = early_stop = None
    for line in lines:
        if m := re.search(r"DONE best_f1=([\d.]+)\s+best_ep=(\d+)\s+final_f1=([\d.]+)\s+total_s=(\d+)", line):
            best_f1, best_ep, final_f1, total_s = float(m.group(1)), int(m.group(2)), float(m.group(3)), int(m.group(4))
        if m := re.search(r"EARLY_STOP=(\d+)", line):
            early_stop = int(m.group(1))

    logits, in_l = [], False
    for line in lines:
        if line.strip() == "LOGITS_START": in_l = True; continue
        if line.strip() == "LOGITS_END":   in_l = False; continue
        if in_l:
            try: logits.append(float(line.strip()))
            except ValueError: pass

    avg_ep_s = round(sum(h["es"] for h in history) / len(history), 1) if history else None
    time_to_best = next((h["ts"] for h in history if h["ep"] == best_ep), None)

    result = {
        "model": "LUT_KAN_8H_K4L8",
        "training": "on-device SGD fp16 (hardware)",
        "board": "ESP32-C3-SuperMini",
        "arch": "[16\u21928\u21921]",
        "K": 4, "L": 8, "params": 4368,
        "n_train": 10000, "n_val": 1000,
        "optimizer": "SGD", "lr": 2.0, "fp16_grad": True,
        "early_stop_ep": early_stop,
        "best_f1": best_f1, "best_ep": best_ep,
        "final_f1": final_f1, "total_s": total_s,
        "avg_ep_s": avg_ep_s, "time_to_best_s": time_to_best,
        "free_heap_b": free_heap,
        "history": history,
        "logits": logits,
    }

    if logits:
        lp = labels_path or ROOT / "data" / "processed" / "y_val.npy"
        if lp.exists():
            y = np.load(lp).astype(int).tolist()
            if len(y) == len(logits):
                m = _metrics(logits, y)
                result.update({"hw_f1": m["f1"], "hw_acc": m["accuracy"], "hw_roc_auc": m["roc_auc"]})
                print(f"  Metrics from logits: F1={m['f1']}, acc={m['accuracy']}, ROC-AUC={m['roc_auc']}")

    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("serial_output", help="Path to .txt file with Serial Monitor output")
    ap.add_argument("--out", default="results/LUT_KAN_8H_K4L8_hw_train.json")
    ap.add_argument("--labels", default=None, help="Path to y_val.npy for metric recomputation")
    args = ap.parse_args()

    text = Path(args.serial_output).read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        text = Path(args.serial_output).read_text(encoding="utf-16", errors="replace")

    result = parse(text, Path(args.labels) if args.labels else None)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(f"\nSaved: {out}")
    print(f"  best_f1  = {result.get('best_f1')}")
    print(f"  best_ep  = {result.get('best_ep')}")
    print(f"  total_s  = {result.get('total_s')} s")
    print(f"  avg_ep_s = {result.get('avg_ep_s')} s/ep")


if __name__ == "__main__":
    main()
