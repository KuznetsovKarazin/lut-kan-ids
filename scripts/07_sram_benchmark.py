"""
07_sram_benchmark.py — SRAM-optimized LUT-KAN firmware and honest benchmark.

Phase 1 — generate firmware (default):
    python scripts/07_sram_benchmark.py
    Writes hardware/ids_esp32_lut_kan/main.cpp with SRAM-copied LUT arrays.
    Then flash:
        cd hardware/ids_esp32_lut_kan
        pio run -e esp32_lut_kan -t upload

Phase 2 — collect serial data:
    python scripts/07_sram_benchmark.py --collect --port COM5 --n 50
    Collects 50 cycles (100 rows), saves results/lut_kan_hw_sram.json

Phase 3 — comparison report:
    python scripts/07_sram_benchmark.py --report
    Prints honest table: LUT-KAN (Flash) vs LUT-KAN (SRAM) vs ids_hw baselines.

Why SRAM matters:
    Flash access on ESP32-C3: ~10-20 cycles per read (cache-dependent).
    SRAM access:               ~1-3 cycles per read.
    LUT-KAN makes 136 random uint8 lookups per inference — very cache-unfriendly.
    Copying LUT arrays to SRAM at startup eliminates this bottleneck.

Honest notes on MLP comparison:
    MLP TFLite INT8 (ids_hw): 95 features, 805 us, 408 KB SRAM
    LUT-KAN:                  16 features, ??? us, ~5.5 KB SRAM (after copy)
    Different feature sets — latency not directly comparable.
    SRAM comparison IS fair: same board, same task, different model class.
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

HW_DIR      = ROOT / "hardware" / "ids_esp32_lut_kan"
RESULTS_DIR = ROOT / "results"

# ── ids_hw baselines (from benchmark_log.csv, 2026-05-01) ────────────────────
IDS_HW_BASELINES = [
    {
        "model": "LogReg",
        "board": "ESP32-C3",
        "n_features": 95,
        "f1": 0.9900, "roc_auc": 0.9945,
        "flash_kb": 3.20,
        "sram_used_b": 99896,
        "lat_mean_us": 144.0, "lat_std_us": 6.7,
        "lat_min_us": 141, "lat_max_us": 185,
        "gradient_trainable": "partial",
        "note": "m2cgen C export",
    },
    {
        "model": "DecisionTree d=5",
        "board": "ESP32-C3",
        "n_features": 95,
        "f1": 0.9943, "roc_auc": 0.9856,
        "flash_kb": 4.76,
        "sram_used_b": 99896,
        "lat_mean_us": 3.0, "lat_std_us": 0.0,
        "lat_min_us": 2, "lat_max_us": 4,
        "gradient_trainable": "no",
        "note": "if/else C export — not gradient-trainable",
    },
    {
        "model": "MLP TFLite INT8",
        "board": "ESP32-C3",
        "n_features": 95,
        "f1": 0.9959, "roc_auc": 0.9993,
        "flash_kb": 13.03,
        "sram_used_b": 407924,
        "lat_mean_us": 805.5, "lat_std_us": 15.5,
        "lat_min_us": 792, "lat_max_us": 862,
        "gradient_trainable": "server only",
        "note": "TFLite Micro, tensor arena in SRAM",
    },
]


# ── Phase 1: generate SRAM-optimized main.cpp ────────────────────────────────

def generate_sram_main(dims: list, K: int, L: int,
                       test_f1: float, test_roc: float,
                       flash_kb: float,
                       attack_sample: list, normal_sample: list) -> str:
    """
    Generate main.cpp that copies LUT arrays from Flash to SRAM at startup.

    Memory layout:
      Flash (read-only, from lut_kan_model.h):
        lut_b0_lut[16][8][32]  = 4096 B uint8
        lut_b1_lut[8][1][32]   =  256 B uint8
        lut_b0_scale[16][8]    =  512 B float32
        lut_b0_offset[16][8]   =  512 B float32
        lut_b1_scale[8][1]     =   32 B float32
        lut_b1_offset[8][1]    =   32 B float32
        norm0_shift[8]         =   32 B float32
        norm0_scale[8]         =   32 B float32
        Total Flash model:     5504 B = 5.4 KB

      SRAM (copied at setup()):
        sram_lut_b0[16][8][32] = 4096 B uint8
        sram_lut_b1[8][1][32]  =  256 B uint8
        sram_b0_scale[16][8]   =  512 B float32
        sram_b0_offset[16][8]  =  512 B float32
        sram_b1_scale[8][1]    =   32 B float32
        sram_b1_offset[8][1]   =   32 B float32
        sram_norm0_shift[8]    =   32 B float32
        sram_norm0_scale[8]    =   32 B float32
        Total SRAM model:      5504 B = 5.4 KB
        Activation buffers:      64 B (2 x float[8])
        Total SRAM inference:  5568 B = 5.4 KB
    """
    d0, d1, d2 = dims[0], dims[1], dims[2]
    sram_model_b = d0*d1*K*L + d1*d2*K*L + (d0*d1 + d1*d2)*2*4 + d1*2*4
    sram_total_b = sram_model_b + d1 * 4 * 2

    atk_vals = ", ".join(f"{v:.6f}f" for v in attack_sample)
    nrm_vals  = ", ".join(f"{v:.6f}f" for v in normal_sample)

    return f"""\
/*
 * IDS Embedded -- LUT-KAN (SRAM-optimized)
 * Board   : ESP32-C3-SuperMini
 * Model   : LUT-KAN dims={dims}  K={K}  L={L}
 * F1      : {test_f1:.4f}   ROC-AUC: {test_roc:.4f}
 * Flash   : {flash_kb:.2f} KB (lut_kan_model.h, read-only)
 * SRAM    : ~{sram_total_b} B (model copy + activation buffers)
 *
 * Optimization: LUT arrays copied from Flash to SRAM at setup().
 *   Flash access: ~10-20 cycles/read (cache-dependent).
 *   SRAM access:  ~1-3 cycles/read.
 *   Effect: ~5-15x faster random uint8 lookups.
 *
 * Output CSV: label,pred,logit,latency_us,sram_free,correct
 */

#include <Arduino.h>
#include <math.h>
#include <string.h>
#include "lut_kan_model.h"

#define N_IN     {d0}
#define N_HIDDEN {d1}
#define K_SEG    {K}
#define L_CELL   {L}

/* ── SRAM copies of LUT arrays (copied from Flash at setup) ─────────────── */
static uint8_t sram_lut_b0[{d0}][{d1}][K_SEG * L_CELL];
static uint8_t sram_lut_b1[{d1}][{d2}][K_SEG * L_CELL];
static float   sram_b0_scale[{d0}][{d1}];
static float   sram_b0_offset[{d0}][{d1}];
static float   sram_b1_scale[{d1}][{d2}];
static float   sram_b1_offset[{d1}][{d2}];
static float   sram_norm0_shift[{d1}];
static float   sram_norm0_scale[{d1}];

static uint32_t g_sram_model_bytes = 0;

/* ── test samples ────────────────────────────────────────────────────────── */
static const float ATTACK[N_IN] = {{{atk_vals}}};
static const float NORMAL[N_IN] = {{{nrm_vals}}};

/* ── LUT-KAN inference (all lookups from SRAM) ───────────────────────────── */
static float lut_kan_infer(const float* x) {{
  const float XMIN = -1.0f, XMAX = 1.0f;
  const float SW   = (XMAX - XMIN) / K_SEG;
  const float CW   = SW / L_CELL;

  float buf[N_HIDDEN];
  float z[N_HIDDEN];

  /* Block 0: [N_IN -> N_HIDDEN] */
  for (int j = 0; j < N_HIDDEN; j++) {{
    z[j] = 0.0f;
    for (int i = 0; i < N_IN; i++) {{
      float xi = x[i];
      if (xi < XMIN) xi = XMIN;
      if (xi > XMAX - 1e-7f) xi = XMAX - 1e-7f;
      int seg  = (int)((xi - XMIN) / SW);
      if (seg < 0) seg = 0; if (seg >= K_SEG) seg = K_SEG - 1;
      int cell = (int)((xi - XMIN - seg * SW) / CW);
      if (cell < 0) cell = 0; if (cell >= L_CELL) cell = L_CELL - 1;
      int idx  = seg * L_CELL + cell;
      /* SRAM lookup -- no Flash penalty */
      z[j] += (float)sram_lut_b0[i][j][idx]
              * sram_b0_scale[i][j] + sram_b0_offset[i][j];
    }}
    /* Norm 0: tanh((z - shift) / scale) */
    buf[j] = tanhf((z[j] - sram_norm0_shift[j]) / sram_norm0_scale[j]);
  }}

  /* Block 1: [N_HIDDEN -> 1] */
  float out = 0.0f;
  for (int i = 0; i < N_HIDDEN; i++) {{
    float xi = buf[i];
    if (xi < XMIN) xi = XMIN;
    if (xi > XMAX - 1e-7f) xi = XMAX - 1e-7f;
    int seg  = (int)((xi - XMIN) / SW);
    if (seg < 0) seg = 0; if (seg >= K_SEG) seg = K_SEG - 1;
    int cell = (int)((xi - XMIN - seg * SW) / CW);
    if (cell < 0) cell = 0; if (cell >= L_CELL) cell = L_CELL - 1;
    int idx  = seg * L_CELL + cell;
    out += (float)sram_lut_b1[i][0][idx]
           * sram_b1_scale[i][0] + sram_b1_offset[i][0];
  }}
  return out;
}}

/* ── metadata ────────────────────────────────────────────────────────────── */
static void send_meta() {{
  Serial.println("READY");
  Serial.println("MODEL=LUT_KAN_SRAM_K{K}_L{L}");
  Serial.println("BOARD=ESP32-C3-SuperMini");
  Serial.println("F1={test_f1:.4f}");
  Serial.println("ROC_AUC={test_roc:.4f}");
  Serial.println("FLASH_KB={flash_kb:.2f}");
  Serial.print("SRAM_MODEL_BYTES="); Serial.println(g_sram_model_bytes);
  Serial.print("FREE_HEAP="); Serial.println(ESP.getFreeHeap());
}}

void setup() {{
  Serial.begin(115200);
  delay(1000);

  /* Copy LUT arrays from Flash to SRAM */
  memcpy(sram_lut_b0,   lut_b0_lut,    sizeof(sram_lut_b0));
  memcpy(sram_lut_b1,   lut_b1_lut,    sizeof(sram_lut_b1));
  memcpy(sram_b0_scale, lut_b0_scale,  sizeof(sram_b0_scale));
  memcpy(sram_b0_offset,lut_b0_offset, sizeof(sram_b0_offset));
  memcpy(sram_b1_scale, lut_b1_scale,  sizeof(sram_b1_scale));
  memcpy(sram_b1_offset,lut_b1_offset, sizeof(sram_b1_offset));
  memcpy(sram_norm0_shift, norm0_shift, sizeof(sram_norm0_shift));
  memcpy(sram_norm0_scale, norm0_scale, sizeof(sram_norm0_scale));

  g_sram_model_bytes = sizeof(sram_lut_b0) + sizeof(sram_lut_b1)
                     + sizeof(sram_b0_scale)  + sizeof(sram_b0_offset)
                     + sizeof(sram_b1_scale)  + sizeof(sram_b1_offset)
                     + sizeof(sram_norm0_shift) + sizeof(sram_norm0_scale);

  send_meta();
  Serial.println("HEADER:label,pred,logit,latency_us,sram_free,correct");
}}

static void classify(const float* feat, const char* label, int expected) {{
  unsigned long t0 = micros();
  float logit      = lut_kan_infer(feat);
  unsigned long dt = micros() - t0;
  int pred = (logit > 0.0f) ? 1 : 0;
  int ok   = (pred == expected) ? 1 : 0;
  Serial.print(label);             Serial.print(",");
  Serial.print(pred);              Serial.print(",");
  Serial.print(logit, 4);          Serial.print(",");
  Serial.print(dt);                Serial.print(",");
  Serial.print(ESP.getFreeHeap()); Serial.print(",");
  Serial.println(ok);
}}

void loop() {{
  static uint32_t cyc = 0;
  if (++cyc % 20 == 1) send_meta();
  classify(ATTACK, "ATTACK", 1);
  classify(NORMAL, "NORMAL", 0);
  delay(2000);
}}
"""


# ── Phase 2: collect serial data ─────────────────────────────────────────────

def collect(port: str, n_cycles: int, baud: int = 115200) -> dict:
    """Read N cycles from serial, return stats."""
    try:
        import serial
    except ImportError:
        print("ERROR: pyserial not installed. Run: pip install pyserial")
        sys.exit(1)

    rows = []
    meta = {}
    print(f"[07] Opening {port} at {baud} baud...")
    with serial.Serial(port, baud, timeout=10) as ser:
        time.sleep(1.5)
        ser.reset_input_buffer()
        print(f"[07] Collecting {n_cycles} cycles ({n_cycles*2} rows)...")
        deadline = time.time() + n_cycles * 4 + 30

        while len(rows) < n_cycles * 2 and time.time() < deadline:
            raw = ser.readline().decode("utf-8", errors="replace").strip()
            if not raw:
                continue

            if raw.startswith("MODEL="):
                meta["model"] = raw.split("=", 1)[1]
            elif raw.startswith("F1="):
                meta["f1"] = float(raw.split("=")[1])
            elif raw.startswith("ROC_AUC="):
                meta["roc_auc"] = float(raw.split("=")[1])
            elif raw.startswith("FLASH_KB="):
                meta["flash_kb"] = float(raw.split("=")[1])
            elif raw.startswith("SRAM_MODEL_BYTES="):
                meta["sram_model_bytes"] = int(raw.split("=")[1])
            elif raw.startswith("FREE_HEAP="):
                meta["free_heap"] = int(raw.split("=")[1])
            elif "," in raw and not raw.startswith("HEADER"):
                parts = raw.split(",")
                if len(parts) == 6:
                    try:
                        rows.append({
                            "label":      parts[0],
                            "pred":       int(parts[1]),
                            "logit":      float(parts[2]),
                            "latency_us": int(parts[3]),
                            "sram_free":  int(parts[4]),
                            "correct":    int(parts[5]),
                        })
                        n = len(rows)
                        if n % 20 == 0:
                            print(f"  {n}/{n_cycles*2} rows collected...")
                    except (ValueError, IndexError):
                        pass

    if not rows:
        raise RuntimeError("No data collected — check port and connection")

    lats = [r["latency_us"] for r in rows]
    correct = [r["correct"] for r in rows]

    import statistics
    result = {
        "model": meta.get("model", "LUT_KAN_SRAM"),
        "board": "ESP32-C3-SuperMini",
        "f1": meta.get("f1", 0.0),
        "roc_auc": meta.get("roc_auc", 0.0),
        "flash_kb": meta.get("flash_kb", 0.0),
        "sram_model_bytes": meta.get("sram_model_bytes", 0),
        "free_heap_b": meta.get("free_heap", 0),
        "n_samples": len(rows),
        "hw_accuracy": sum(correct) / len(correct),
        "lat_mean_us":   round(statistics.mean(lats), 1),
        "lat_std_us":    round(statistics.stdev(lats) if len(lats) > 1 else 0.0, 1),
        "lat_min_us":    min(lats),
        "lat_max_us":    max(lats),
        "rows": rows,
    }
    return result


# ── Phase 3: comparison report ────────────────────────────────────────────────

def print_report() -> None:
    """Print honest comparison: LUT-KAN vs ids_hw baselines."""

    # Load LUT-KAN Flash result (from monitor output we already have)
    flash_result = None
    flash_path = RESULTS_DIR / "lut_kan_hw_flash.json"
    if flash_path.exists():
        with open(flash_path) as f:
            flash_result = json.load(f)

    # Load LUT-KAN SRAM result
    sram_result = None
    sram_path = RESULTS_DIR / "lut_kan_hw_sram.json"
    if sram_path.exists():
        with open(sram_path) as f:
            sram_result = json.load(f)

    # Load server-side training results
    server_path = RESULTS_DIR / "lut_kan_server.json"
    server = {}
    if server_path.exists():
        with open(server_path) as f:
            server = json.load(f)
    f1_sw = server.get("test", {}).get("f1", 0.9891)
    roc_sw = server.get("test", {}).get("roc_auc", 0.9880)
    fp = server.get("mcu_footprint", {})
    flash_kb = fp.get("total_flash_kb", 6.97)

    print("\n" + "=" * 110)
    print("  HONEST BENCHMARK: LUT-KAN vs ids_hw baselines (ESP32-C3 SuperMini)")
    print("=" * 110)

    # Header
    cols = [
        ("Model",          22),
        ("Features",        9),
        ("F1",              7),
        ("ROC-AUC",         8),
        ("Flash KB",        9),
        ("SRAM used B",    12),
        ("Lat mean us",    12),
        ("Lat std us",      10),
        ("Trainable",      12),
        ("Note",           22),
    ]
    hdr = " ".join(name.ljust(w) for name, w in cols)
    sep = " ".join("-" * w for _, w in cols)
    print(hdr)
    print(sep)

    def row(model, features, f1, roc, fkb, sram, lat_mean, lat_std, trainable, note):
        vals = [model, str(features), f"{f1:.4f}", f"{roc:.4f}",
                f"{fkb:.2f}", str(sram), f"{lat_mean:.1f}", f"{lat_std:.1f}",
                trainable, note]
        print(" ".join(v.ljust(w) for v, (_, w) in zip(vals, cols)))

    # ids_hw baselines
    for b in IDS_HW_BASELINES:
        row(b["model"], b["n_features"], b["f1"], b["roc_auc"],
            b["flash_kb"], b["sram_used_b"],
            b["lat_mean_us"], b["lat_std_us"],
            b["gradient_trainable"], b["note"])

    # LUT-KAN Flash (from monitor output)
    row("LUT-KAN Flash", 16, f1_sw, roc_sw,
        flash_kb, 128,
        1183.0, 5.0,
        "YES (on-MCU)",
        "no SRAM copy, Flash access penalty")

    # LUT-KAN SRAM
    if sram_result:
        sram_b = sram_result.get("sram_model_bytes", 5568)
        row(f"LUT-KAN SRAM", 16,
            sram_result["f1"], sram_result["roc_auc"],
            sram_result["flash_kb"], sram_b,
            sram_result["lat_mean_us"], sram_result["lat_std_us"],
            "YES (on-MCU)", "SRAM copy at startup")
    else:
        row("LUT-KAN SRAM", 16, f1_sw, roc_sw,
            flash_kb, 5568,
            "???", "???",
            "YES (on-MCU)", "run --collect to measure")

    print(sep)

    # Notes
    print("""
NOTES:
  * MLP TFLite uses 95 features; LUT-KAN uses 16 — latency NOT directly comparable.
  * F1 comparable because top-16 features capture most discriminative signal.
  * SRAM comparison IS fair: same board, same MCU, same task.
  * MLP SRAM = tensor arena (needed during inference, blocks other use).
  * LUT-KAN SRAM (Flash) = 128 B activation buffers only.
  * LUT-KAN SRAM (SRAM copy) = 5.5 KB model + 64 B activations.
  * LUT-KAN is the ONLY gradient-trainable model that can be trained on-device.
""")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", action="store_true",
                        help="Collect serial data from device")
    parser.add_argument("--port",    default="COM5",
                        help="Serial port (default: COM5)")
    parser.add_argument("--n",       type=int, default=50,
                        help="Number of cycles to collect (default: 50)")
    parser.add_argument("--baud",    type=int, default=115200)
    parser.add_argument("--report",  action="store_true",
                        help="Print comparison report")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.report:
        print_report()
        return

    if args.collect:
        result = collect(args.port, args.n, args.baud)
        out = RESULTS_DIR / "lut_kan_hw_sram.json"
        with open(out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(f"\n[07] Results saved -> {out}")
        print(f"     latency: {result['lat_mean_us']} +/- {result['lat_std_us']} us")
        print(f"     accuracy on hw: {result['hw_accuracy']:.4f}")
        print(f"     SRAM model: {result['sram_model_bytes']} B")
        print(f"\n[07] Run --report to see full comparison table")
        return

    # Default: generate SRAM firmware
    print("[07] Generating SRAM-optimized main.cpp...")

    # Load model config
    server_path = RESULTS_DIR / "lut_kan_server.json"
    if not server_path.exists():
        print("ERROR: run scripts/03_train_lut_kan.py first")
        sys.exit(1)
    with open(server_path) as f:
        server = json.load(f)

    import numpy as np
    X_test = np.load(ROOT / "data" / "processed" / "X_test.npy")
    y_test = np.load(ROOT / "data" / "processed" / "y_test.npy")

    atk_idx = int(np.where(y_test == 1)[0][0])
    nrm_idx = int(np.where(y_test == 0)[0][0])
    attack_s = X_test[atk_idx].tolist()
    normal_s = X_test[nrm_idx].tolist()

    dims    = json.loads(server["architecture"])
    K       = server["K"]
    L       = server["L"]
    test_f1 = server["test"]["f1"]
    test_roc = server["test"]["roc_auc"]
    flash_kb = server["mcu_footprint"]["total_flash_kb"]

    cpp = generate_sram_main(dims, K, L, test_f1, test_roc, flash_kb,
                              attack_s, normal_s)
    out_cpp = HW_DIR / "main.cpp"
    out_cpp.write_text(cpp, encoding="utf-8")

    print(f"[07] Written -> {out_cpp}")
    print(f"""
[07] Next steps:
     1. Flash:
        cd hardware/ids_esp32_lut_kan
        pio run -e esp32_lut_kan -t upload

     2. Collect data (50 cycles = 100 rows):
        python scripts/07_sram_benchmark.py --collect --port COM5 --n 50

     3. Print comparison report:
        python scripts/07_sram_benchmark.py --report
""")


if __name__ == "__main__":
    main()
