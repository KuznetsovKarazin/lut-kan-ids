"""
compare_cicids_vs_toniot.py — Side-by-side comparison of CICIDS-2017 and TON_IoT results.

Reads existing results/*.json and prints a combined table suitable
for the paper (Table 2: Cross-dataset validation).

Usage:
    python scripts/compare_cicids_vs_toniot.py
    python scripts/compare_cicids_vs_toniot.py --latex    # LaTeX table output
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES  = ROOT / "results"
sys.path.insert(0, str(ROOT))


def load(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return None


def fmt(mean: float | None, std: float | None = None) -> str:
    if mean is None:
        return "—"
    if std is None or std == 0.0:
        return f"{mean:.4f}"
    return f"{mean:.4f}±{std:.4f}"


def main(latex: bool) -> None:

    # ── Load results ──────────────────────────────────────────────────────────

    # TON_IoT (single-seed from existing results)
    toniot_srv  = load(RES / "LUT_KAN_8H_K4L8_server.json")
    toniot_hw   = load(RES / "LUT_KAN_8H_K4L8_ondev.json")
    toniot_mlp  = load(RES / "mlp_baseline.json")

    # CICIDS-2017 (multi-seed from run_cicids_experiment.py)
    cicids_sum  = load(RES / "CICIDS_summary.json")
    cicids_srv  = load(RES / "CICIDS_LUT_KAN_8H_K4L8_server.json")
    cicids_ondev= load(RES / "CICIDS_LUT_KAN_8H_K4L8_ondev.json")
    cicids_mlp  = load(RES / "CICIDS_MLP_8H_server.json")

    if cicids_sum is None:
        print("CICIDS results not found. Run scripts/run_cicids_experiment.py first.")
        sys.exit(1)

    # ── Build rows ────────────────────────────────────────────────────────────

    rows = []

    # TON_IoT
    if toniot_srv:
        rows.append({
            "dataset": "TON_IoT",
            "model": "LUT-KAN K=4,L=8",
            "training": "server Adam",
            "f1": fmt(toniot_srv.get("best_f1") or toniot_srv.get("hw_f1")),
            "auc": fmt(toniot_srv.get("hw_roc_auc")),
            "delta": "—",
            "seeds": "1",
        })
    if toniot_hw:
        srv_f1 = toniot_srv["best_f1"] if toniot_srv else None
        hw_f1  = toniot_hw["best_f1"]
        delta  = f"{srv_f1 - hw_f1:+.4f}" if srv_f1 else "—"
        rows.append({
            "dataset": "TON_IoT",
            "model": "LUT-KAN K=4,L=8",
            "training": "on-device SGD fp16",
            "f1": fmt(hw_f1),
            "auc": fmt(toniot_hw.get("hw_roc_auc")),
            "delta": delta,
            "seeds": "1  (hw)",
        })

    # CICIDS
    if cicids_srv:
        rows.append({
            "dataset": "CICIDS-2017",
            "model": "LUT-KAN K=4,L=8",
            "training": "server Adam",
            "f1": fmt(cicids_srv.get("test_f1_mean"), cicids_srv.get("test_f1_std")),
            "auc": fmt(cicids_srv.get("test_auc_mean"), cicids_srv.get("test_auc_std")),
            "delta": "—",
            "seeds": str(len(cicids_srv.get("seeds", [42]))),
        })
    if cicids_ondev:
        delta_f1 = cicids_sum.get("delta_f1_server_vs_ondev", 0.0)
        rows.append({
            "dataset": "CICIDS-2017",
            "model": "LUT-KAN K=4,L=8",
            "training": "on-device SGD fp16 (sim)",
            "f1": fmt(cicids_ondev.get("test_f1_mean"), cicids_ondev.get("test_f1_std")),
            "auc": fmt(cicids_ondev.get("test_auc_mean"), cicids_ondev.get("test_auc_std")),
            "delta": f"{delta_f1:+.4f}",
            "seeds": str(len(cicids_ondev.get("seeds", [42]))),
        })

    # MLP baselines
    if toniot_mlp:
        rows.append({
            "dataset": "TON_IoT",
            "model": "MLP [16→8→8→1]",
            "training": "server Adam",
            "f1": fmt(toniot_mlp.get("test_f1") or toniot_mlp.get("best_val_f1")),
            "auc": fmt(toniot_mlp.get("test_roc_auc")),
            "delta": "—",
            "seeds": "1",
        })
    if cicids_mlp:
        rows.append({
            "dataset": "CICIDS-2017",
            "model": "MLP [n→8→8→1]",
            "training": "server Adam",
            "f1": fmt(cicids_mlp.get("test_f1_mean"), cicids_mlp.get("test_f1_std")),
            "auc": fmt(cicids_mlp.get("test_auc_mean"), cicids_mlp.get("test_auc_std")),
            "delta": "—",
            "seeds": str(len(cicids_mlp.get("seeds", [42]))),
        })

    # ── Print ─────────────────────────────────────────────────────────────────

    if not latex:
        print("\n" + "="*90)
        print("  CROSS-DATASET COMPARISON: TON_IoT vs CICIDS-2017")
        print("="*90)
        hdr = f"  {'Dataset':<14} {'Model':<22} {'Training':<28} {'Test F1':>14} {'ROC-AUC':>14} {'ΔF1':>9} {'Seeds':>6}"
        print(hdr)
        print("-"*90)
        for r in rows:
            print(f"  {r['dataset']:<14} {r['model']:<22} {r['training']:<28} "
                  f"{r['f1']:>14} {r['auc']:>14} {r['delta']:>9} {r['seeds']:>6}")
        print("="*90)
        print("\n  ΔF1 = server_F1 − on-device_F1  (positive = server better)")
        print("\n  Key: CICIDS results include mean±std over multiple seeds.")
        print("  TON_IoT on-device result is from real hardware (Serial log).")

    else:
        print("\n% LaTeX table — paste into paper")
        print(r"\begin{table}[t]")
        print(r"\centering")
        print(r"\caption{Cross-dataset validation: server vs on-device training.}")
        print(r"\label{tab:cross_dataset}")
        print(r"\begin{tabular}{llllrr}")
        print(r"\toprule")
        print(r"Dataset & Model & Training & Test F1 & ROC-AUC & $\Delta$F1 \\")
        print(r"\midrule")
        for r in rows:
            delta = r["delta"].replace("+", r"$+$").replace("-", r"$-$") if r["delta"] != "—" else "—"
            f1    = r["f1"].replace("±", r"$\pm$")
            auc   = r["auc"].replace("±", r"$\pm$")
            print(f"{r['dataset']} & {r['model']} & {r['training']} & {f1} & {auc} & {delta} \\\\")
        print(r"\bottomrule")
        print(r"\end{tabular}")
        print(r"\end{table}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--latex", action="store_true",
                    help="Output LaTeX table instead of plain text")
    args = ap.parse_args()
    main(args.latex)
