"""
05_compare_results.py — Collect all results and print comparison table.

Reads results/*.json and produces a paper-ready comparison table.
Also loads known hardware baselines from the ids_hw experiments.

Usage:
    python scripts/05_compare_results.py
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
RESULTS_DIR = ROOT / "results"

# ── Known hardware baselines (from ids_hw benchmark_log.csv, 2026-05-01) ──────
HW_BASELINES = [
    {
        "model":              "LogReg",
        "architecture":       "linear",
        "test_f1":            0.9900,
        "test_roc_auc":       0.9945,
        "flash_kb":           3.20,
        "sram_bytes":         1012,
        "latency_us":         144.0,
        "board":              "ESP32-C3",
        "note":               "m2cgen export, float64 arithmetic",
    },
    {
        "model":              "DecisionTree d=5",
        "architecture":       "tree, 26 leaves",
        "test_f1":            0.9943,
        "test_roc_auc":       0.9856,
        "flash_kb":           4.76,
        "sram_bytes":         1010,
        "latency_us":         3.0,
        "board":              "ESP32-C3",
        "note":               "if/else C export — not gradient-trainable",
    },
    {
        "model":              "MLP TFLite INT8",
        "architecture":       "[95→?→1] INT8",
        "test_f1":            0.9959,
        "test_roc_auc":       0.9993,
        "flash_kb":           13.03,
        "sram_bytes":         407924,
        "latency_us":         805.5,
        "board":              "ESP32-C3",
        "note":               "TFLite Micro, 408KB SRAM — near limit",
    },
]


def load_result(path: Path) -> dict | None:
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def fmt(val, fmt_str):
    try:
        return format(val, fmt_str)
    except Exception:
        return str(val)


def print_table(rows: list[dict]) -> None:
    col_w = {
        "Model":        22,
        "Arch":         18,
        "Test F1":       9,
        "ROC-AUC":       9,
        "Flash KB":      9,
        "SRAM B":        9,
        "Lat µs":        8,
        "Trainable?":   12,
        "Note":         28,
    }
    header = "  ".join(k.ljust(v) for k, v in col_w.items())
    sep    = "  ".join("-" * v for v in col_w.values())

    print("\n" + "=" * len(sep))
    print("  lut-kan-ids: Model Comparison Table")
    print("=" * len(sep))
    print(header)
    print(sep)
    for r in rows:
        line = "  ".join([
            str(r.get("model",     "")).ljust(col_w["Model"]),
            str(r.get("arch",      "")).ljust(col_w["Arch"]),
            fmt(r.get("test_f1",   ""), ".4f").ljust(col_w["Test F1"]),
            fmt(r.get("roc_auc",   ""), ".4f").ljust(col_w["ROC-AUC"]),
            fmt(r.get("flash_kb",  ""), ".2f").ljust(col_w["Flash KB"]),
            str(r.get("sram_b",    "")).ljust(col_w["SRAM B"]),
            fmt(r.get("lat_us",    ""), ".1f").ljust(col_w["Lat µs"]),
            str(r.get("trainable", "")).ljust(col_w["Trainable?"]),
            str(r.get("note",      "")).ljust(col_w["Note"]),
        ])
        print(line)
    print(sep)
    print()


def main() -> None:
    rows = []

    # ── Hardware baselines ────────────────────────────────────────────────────
    for b in HW_BASELINES:
        rows.append({
            "model":     b["model"],
            "arch":      b["architecture"],
            "test_f1":   b["test_f1"],
            "roc_auc":   b["test_roc_auc"],
            "flash_kb":  b["flash_kb"],
            "sram_b":    b["sram_bytes"],
            "lat_us":    b["latency_us"],
            "trainable": "no" if "tree" in b["model"].lower() else "yes (server)",
            "note":      b["note"],
        })

    # ── MLP baseline (our experiment) ─────────────────────────────────────────
    mlp = load_result(RESULTS_DIR / "mlp_baseline.json")
    if mlp:
        rows.append({
            "model":     f"MLP (ours, H={mlp['hyperparams']['hidden']})",
            "arch":      mlp["architecture"],
            "test_f1":   mlp["test"]["f1"],
            "roc_auc":   mlp["test"]["roc_auc"],
            "flash_kb":  mlp["size_kb_float32"],
            "sram_b":    mlp["sram_inference_bytes_float32"],
            "lat_us":    "—",
            "trainable": "yes (server)",
            "note":      f"PyTorch Adam, {mlp['n_params']} params",
        })
    else:
        print("[05] MLP baseline not found — run 02_train_mlp_baseline.py first")

    # ── LUT-KAN server ────────────────────────────────────────────────────────
    lk_s = load_result(RESULTS_DIR / "lut_kan_server.json")
    if lk_s:
        fp = lk_s["mcu_footprint"]
        rows.append({
            "model":     f"LUT-KAN server (K={lk_s['K']},L={lk_s['L']})",
            "arch":      lk_s["architecture"],
            "test_f1":   lk_s["test"]["f1"],
            "roc_auc":   lk_s["test"]["roc_auc"],
            "flash_kb":  fp["total_flash_kb"],
            "sram_b":    fp["sram_inference_bytes"],
            "lat_us":    fp["latency_us_estimate_160mhz"],
            "trainable": "yes (server)",
            "note":      f"Adam, {lk_s['n_params']} params, lat=estimate",
        })
    else:
        print("[05] LUT-KAN server result not found — run 03_train_lut_kan.py first")

    # ── LUT-KAN on-device sim ─────────────────────────────────────────────────
    lk_od = load_result(RESULTS_DIR / "lut_kan_ondevice_sim.json")
    if lk_od:
        # Footprint same as server (same architecture)
        flash_kb = lk_s["mcu_footprint"]["total_flash_kb"] if lk_s else "—"
        sram_b   = lk_s["mcu_footprint"]["sram_inference_bytes"] if lk_s else "—"
        lat_us   = lk_s["mcu_footprint"]["latency_us_estimate_160mhz"] if lk_s else "—"
        delta    = lk_od.get("vs_server_f1_delta")
        note     = f"SGD fp16, {lk_od['n_params']} params"
        if delta is not None:
            note += f", Δ_server={delta:+.4f}"
        rows.append({
            "model":     f"LUT-KAN on-device (K={lk_od['K']},L={lk_od['L']})",
            "arch":      lk_od["architecture"],
            "test_f1":   lk_od["test"]["f1"],
            "roc_auc":   lk_od["test"]["roc_auc"],
            "flash_kb":  flash_kb,
            "sram_b":    sram_b,
            "lat_us":    lat_us,
            "trainable": "YES (on-MCU)",
            "note":      note,
        })
    else:
        print("[05] LUT-KAN on-device result not found — run 04_simulate_ondevice.py first")

    print_table(rows)

    # Save CSV
    import csv
    csv_path = RESULTS_DIR / "comparison_table.csv"
    if rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f"[05] Saved → {csv_path}")

    # Summary verdict
    if mlp and lk_od:
        mlp_f1 = mlp["test"]["f1"]
        lk_f1  = lk_od["test"]["f1"]
        mlp_kb = mlp["size_kb_float32"]
        lk_kb  = lk_s["mcu_footprint"]["total_flash_kb"] if lk_s else None

        print("── Verdict ─────────────────────────────────────────────────────")
        gap = lk_f1 - mlp_f1
        print(f"  LUT-KAN on-device vs MLP F1 delta:  {gap:+.4f}")
        if abs(gap) < 0.005:
            print("  → F1 parity: LUT-KAN matches MLP ✓")
        elif gap > 0:
            print("  → LUT-KAN exceeds MLP F1 ✓")
        else:
            print(f"  → LUT-KAN below MLP by {-gap:.4f} (check K,L,hidden)")
        if lk_kb:
            print(f"  Flash size: MLP={mlp_kb:.2f}KB  LUT-KAN={lk_kb:.2f}KB")
        print("────────────────────────────────────────────────────────────────\n")


if __name__ == "__main__":
    main()
