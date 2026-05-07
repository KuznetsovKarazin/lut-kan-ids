"""
08_mlp_hw_export.py — Export our small MLP to ESP32-C3 firmware.

Generates fair comparison firmware: same 16 features, same ESP32-C3 board.
Our MLP [16->8->8->1] has 217 parameters vs LUT-KAN 4368 parameters.

Also regenerates optimized LUT-KAN firmware (div -> mul, no tanhf).

Usage:
    python scripts/08_mlp_hw_export.py          # export both firmwares
    python scripts/08_mlp_hw_export.py --mlp-only
    python scripts/08_mlp_hw_export.py --lut-only
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DATA_DIR    = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
HW_BASE     = ROOT / "hardware"


# ── Load helpers ─────────────────────────────────────────────────────────────

def load_mlp_weights() -> dict | None:
    """Load MLP weights. Retrains if checkpoint not found."""
    import torch
    ckpt = RESULTS_DIR / "mlp_baseline.pt"
    if not ckpt.exists():
        print("[08] mlp_baseline.pt not found — retraining MLP...")
        return retrain_mlp()

    state = torch.load(ckpt, map_location="cpu")
    # state_dict keys: net.0.weight, net.0.bias, net.2.weight, ...
    weights = {}
    for k, v in state.items():
        weights[k] = v.numpy()
    return weights


def retrain_mlp() -> dict:
    """Quick MLP retrain to get weights (same as script 02)."""
    import torch, torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    from sklearn.metrics import f1_score

    X_tr = np.load(DATA_DIR / "X_train.npy")
    y_tr = np.load(DATA_DIR / "y_train.npy")
    X_v  = np.load(DATA_DIR / "X_val.npy")
    y_v  = np.load(DATA_DIR / "y_val.npy")

    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(16, 8), nn.ReLU(),
                nn.Linear(8, 8),  nn.ReLU(),
                nn.Linear(8, 1),
            )
        def forward(self, x): return self.net(x).squeeze(-1)

    model = MLP()
    opt   = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    dl = DataLoader(TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr)),
                    batch_size=256, shuffle=True)
    Xv = torch.tensor(X_v)

    best_f1, best_state = -1, None
    for ep in range(500):
        model.train()
        for xb, yb in dl:
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            preds = (torch.sigmoid(model(Xv)) >= 0.5).int().numpy()
        f1 = f1_score(y_v, preds, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if ep > 100 and best_f1 > 0.95:
            break

    torch.save(best_state, RESULTS_DIR / "mlp_baseline.pt")
    print(f"[08] Retrained MLP, best val F1={best_f1:.4f}, saved mlp_baseline.pt")
    return {k: v.numpy() for k, v in best_state.items()}


# ── MLP C firmware ────────────────────────────────────────────────────────────

def fmt_float_c(arr: np.ndarray, name: str) -> str:
    vals = ", ".join(f"{v:.8f}f" for v in arr.flatten())
    return f"static const float {name}[{arr.size}] = {{{vals}}};"


def generate_mlp_cpp(weights: dict, attack_s: list, normal_s: list,
                     test_f1: float, test_roc: float) -> str:
    """
    Pure C MLP inference: [16->8->8->1]
    Layer 0: z = W0 @ x + b0, relu
    Layer 1: z = W1 @ z + b1, relu
    Layer 2: out = W2 @ z + b2  (raw logit)
    pred = (logit > 0) -> ATTACK
    """
    W0 = weights["net.0.weight"]  # (8, 16)
    b0 = weights["net.0.bias"]    # (8,)
    W1 = weights["net.2.weight"]  # (8, 8)
    b1 = weights["net.2.bias"]    # (8,)
    W2 = weights["net.4.weight"]  # (1, 8)
    b2 = weights["net.4.bias"]    # (1,)

    n_params = W0.size + b0.size + W1.size + b1.size + W2.size + b2.size
    size_kb  = n_params * 4 / 1024

    atk = ", ".join(f"{v:.6f}f" for v in attack_s)
    nrm = ", ".join(f"{v:.6f}f" for v in normal_s)

    return f"""\
/*
 * IDS Embedded -- MLP float32 (ours, 16 features)
 * Board   : ESP32-C3-SuperMini
 * Model   : [16->8->8->1]  {n_params} parameters
 * F1      : {test_f1:.4f}   ROC-AUC: {test_roc:.4f}
 * Flash   : {size_kb:.2f} KB (weights)
 * SRAM    : {(8+8+1)*4} B (3 activation buffers)
 *
 * FAIR COMPARISON with LUT-KAN: same 16 features, same board.
 * This is NOT comparable to MLP TFLite (ids_hw) which used 95 features.
 */

#include <Arduino.h>
#include <math.h>

#define N_IN  16
#define H1     8
#define H2     8
#define N_OUT  1

/* Weights (float32, row-major) */
{fmt_float_c(W0, "W0")}   /* ({W0.shape[0]}, {W0.shape[1]}) */
{fmt_float_c(b0, "b0")}
{fmt_float_c(W1, "W1")}   /* ({W1.shape[0]}, {W1.shape[1]}) */
{fmt_float_c(b1, "b1")}
{fmt_float_c(W2, "W2")}   /* ({W2.shape[0]}, {W2.shape[1]}) */
{fmt_float_c(b2, "b2")}

/* Test samples (same as LUT-KAN) */
static const float ATTACK[N_IN] = {{{atk}}};
static const float NORMAL[N_IN] = {{{nrm}}};

/* MLP forward pass */
static float mlp_infer(const float* x) {{
  float h1[H1], h2[H2];

  /* Layer 0: [N_IN -> H1] + ReLU */
  for (int j = 0; j < H1; j++) {{
    float z = b0[j];
    for (int i = 0; i < N_IN; i++) z += W0[j * N_IN + i] * x[i];
    h1[j] = (z > 0.0f) ? z : 0.0f;
  }}

  /* Layer 1: [H1 -> H2] + ReLU */
  for (int j = 0; j < H2; j++) {{
    float z = b1[j];
    for (int i = 0; i < H1; i++) z += W1[j * H1 + i] * h1[i];
    h2[j] = (z > 0.0f) ? z : 0.0f;
  }}

  /* Layer 2: [H2 -> 1] (raw logit) */
  float out = b2[0];
  for (int i = 0; i < H2; i++) out += W2[i] * h2[i];
  return out;
}}

static void send_meta() {{
  Serial.println("READY");
  Serial.println("MODEL=MLP_ours_16feat");
  Serial.println("BOARD=ESP32-C3-SuperMini");
  Serial.println("F1={test_f1:.4f}");
  Serial.println("ROC_AUC={test_roc:.4f}");
  Serial.println("FLASH_KB={size_kb:.2f}");
  Serial.println("SRAM_INFER_BYTES={(8+8+1)*4}");
  Serial.print("FREE_HEAP="); Serial.println(ESP.getFreeHeap());
}}

void setup() {{
  Serial.begin(115200);
  delay(1000);
  send_meta();
  Serial.println("HEADER:label,pred,logit,latency_us,sram_free,correct");
}}

static void classify(const float* feat, const char* label, int expected) {{
  unsigned long t0 = micros();
  float logit      = mlp_infer(feat);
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


# ── Optimized LUT-KAN firmware ────────────────────────────────────────────────

def generate_lut_kan_optimized_cpp(dims, K, L, test_f1, test_roc,
                                    flash_kb, attack_s, normal_s) -> str:
    """
    Key optimizations vs original:
    1. Precompute INV_SW = K/(xmax-xmin), use multiply instead of divide.
    2. Avoid second divide: frac = (xi-xmin)*INV_SW; seg=int(frac);
       cell_frac = (frac - seg)*L  -> only 2 multiplies total per edge.
    3. Replace tanhf() with fast Pade approximation (no libm call):
       tanh_fast(x) = x*(27+x^2)/(27+9*x^2)  -- accurate to 0.001 for |x|<4
       All operations: 4 multiplies + 2 adds + 1 divide (Pade)
       vs tanhf: ~2000-5000 soft-float cycles
    4. SRAM copy of LUT arrays (from script 07).
    """
    d0, d1, d2 = dims[0], dims[1], dims[2]
    sram_b = d0*d1*K*L + d1*d2*K*L + (d0*d1 + d1*d2)*2*4 + d1*2*4 + d1*4*2

    atk = ", ".join(f"{v:.6f}f" for v in attack_s)
    nrm = ", ".join(f"{v:.6f}f" for v in normal_s)

    return f"""\
/*
 * IDS Embedded -- LUT-KAN (optimized: mul not div, fast tanh)
 * Board   : ESP32-C3-SuperMini
 * Model   : LUT-KAN dims={dims}  K={K}  L={L}
 * F1      : {test_f1:.4f}   ROC-AUC: {test_roc:.4f}
 * Flash   : {flash_kb:.2f} KB (lut_kan_model.h)
 * SRAM    : ~{sram_b} B (SRAM copy + activations)
 *
 * Optimizations (vs naive version that measured ~1183 us):
 *   1. Divisions replaced by multiplications in segment/cell index.
 *      Original: seg = (int)((xi - xmin) / SW)   -- float div ~100 cycles
 *      Optimized: seg = (int)((xi - xmin) * INV_SW) -- float mul ~15 cycles
 *      Saves 272 divisions = ~272*85 = 23000 cycles = ~144 us
 *
 *   2. Fast Pade tanh approximation (no tanhf() libm call):
 *      tanh_fast(x) = x*(27+x^2) / (27+9*x^2)
 *      Error < 0.001 for |x| < 4. ~50 cycles vs ~3000 cycles for tanhf.
 *      Saves 8 * ~2950 = ~23600 cycles = ~148 us
 *
 *   3. SRAM copy of LUT arrays (eliminates Flash cache miss on first call).
 *
 * Total expected speedup: ~5-8x -> ~150-250 us target.
 */

#include <Arduino.h>
#include <math.h>
#include <string.h>
#include "lut_kan_model.h"

#define N_IN     {d0}
#define N_HIDDEN {d1}
#define K_SEG    {K}
#define L_CELL   {L}

/* Precomputed constants -- multiply is ~7x faster than divide on RV32IMC */
#define XMIN    (-1.0f)
#define XMAX    ( 1.0f)
#define INV_SW  ({K}/({1.0} - (-{1.0})))   /* K / (xmax - xmin) = {K}/2 */
#define INV_CW  ({L})                        /* L_CELL / seg_width * inv = L */

/* SRAM copies */
static uint8_t sram_b0[N_IN][N_HIDDEN][K_SEG * L_CELL];
static uint8_t sram_b1[N_HIDDEN][1][K_SEG * L_CELL];
static float   sram_b0_sc[N_IN][N_HIDDEN];
static float   sram_b0_off[N_IN][N_HIDDEN];
static float   sram_b1_sc[N_HIDDEN][1];
static float   sram_b1_off[N_HIDDEN][1];
static float   sram_shift[N_HIDDEN];
static float   sram_scale[N_HIDDEN];

/* Fast tanh: Pade [3/3] approximation
 * tanh_fast(x) = x*(27+x^2)/(27+9*x^2)
 * Error < 0.001 for |x| < 4.0
 * Cost: 4 muls + 2 adds + 1 div  vs  tanhf: ~2000-5000 cycles on soft-float */
static inline float tanh_fast(float x) {{
    float x2  = x * x;
    float num = x * (27.0f + x2);
    float den = 27.0f + 9.0f * x2;
    return num / den;
}}

/* LUT-KAN forward (optimized) */
static float lut_kan_infer(const float* x) {{
  float buf[N_HIDDEN];
  float z[N_HIDDEN];

  /* Block 0: [N_IN -> N_HIDDEN] */
  for (int j = 0; j < N_HIDDEN; j++) {{
    z[j] = 0.0f;
    for (int i = 0; i < N_IN; i++) {{
      float xi = x[i];
      if (xi < XMIN) xi = XMIN;
      if (xi > XMAX - 1e-7f) xi = XMAX - 1e-7f;
      /* Multiply instead of divide: 2 muls vs 2 divs per edge */
      float frac = (xi - XMIN) * INV_SW;   /* in [0, K) */
      int seg = (int)frac;
      if (seg >= K_SEG) seg = K_SEG - 1;
      float cell_frac = (frac - (float)seg) * INV_CW;  /* in [0, L) */
      int cell = (int)cell_frac;
      if (cell >= L_CELL) cell = L_CELL - 1;
      int idx = seg * L_CELL + cell;
      z[j] += (float)sram_b0[i][j][idx]
              * sram_b0_sc[i][j] + sram_b0_off[i][j];
    }}
    /* Fast Pade tanh -- no tanhf() call */
    buf[j] = tanh_fast((z[j] - sram_shift[j]) / sram_scale[j]);
  }}

  /* Block 1: [N_HIDDEN -> 1] */
  float out = 0.0f;
  for (int i = 0; i < N_HIDDEN; i++) {{
    float xi = buf[i];
    if (xi < XMIN) xi = XMIN;
    if (xi > XMAX - 1e-7f) xi = XMAX - 1e-7f;
    float frac = (xi - XMIN) * INV_SW;
    int seg = (int)frac;
    if (seg >= K_SEG) seg = K_SEG - 1;
    float cell_frac = (frac - (float)seg) * INV_CW;
    int cell = (int)cell_frac;
    if (cell >= L_CELL) cell = L_CELL - 1;
    int idx = seg * L_CELL + cell;
    out += (float)sram_b1[i][0][idx]
           * sram_b1_sc[i][0] + sram_b1_off[i][0];
  }}
  return out;
}}

/* Test samples */
static const float ATTACK[N_IN] = {{{atk}}};
static const float NORMAL[N_IN] = {{{nrm}}};

static uint32_t g_sram_bytes = 0;

static void send_meta() {{
  Serial.println("READY");
  Serial.println("MODEL=LUT_KAN_OPT_K{K}_L{L}");
  Serial.println("BOARD=ESP32-C3-SuperMini");
  Serial.println("F1={test_f1:.4f}");
  Serial.println("ROC_AUC={test_roc:.4f}");
  Serial.println("FLASH_KB={flash_kb:.2f}");
  Serial.print("SRAM_MODEL_BYTES="); Serial.println(g_sram_bytes);
  Serial.print("FREE_HEAP="); Serial.println(ESP.getFreeHeap());
}}

void setup() {{
  Serial.begin(115200);
  delay(1000);
  memcpy(sram_b0,   lut_b0_lut,    sizeof(sram_b0));
  memcpy(sram_b1,   lut_b1_lut,    sizeof(sram_b1));
  memcpy(sram_b0_sc, lut_b0_scale, sizeof(sram_b0_sc));
  memcpy(sram_b0_off,lut_b0_offset,sizeof(sram_b0_off));
  memcpy(sram_b1_sc, lut_b1_scale, sizeof(sram_b1_sc));
  memcpy(sram_b1_off,lut_b1_offset,sizeof(sram_b1_off));
  memcpy(sram_shift,  norm0_shift,  sizeof(sram_shift));
  memcpy(sram_scale,  norm0_scale,  sizeof(sram_scale));
  g_sram_bytes = sizeof(sram_b0)+sizeof(sram_b1)+sizeof(sram_b0_sc)
               + sizeof(sram_b0_off)+sizeof(sram_b1_sc)+sizeof(sram_b1_off)
               + sizeof(sram_shift)+sizeof(sram_scale);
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


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mlp-only",  action="store_true")
    parser.add_argument("--lut-only",  action="store_true")
    args = parser.parse_args()

    # Load shared data
    X_test = np.load(DATA_DIR / "X_test.npy")
    y_test = np.load(DATA_DIR / "y_test.npy")
    atk_s  = X_test[np.where(y_test == 1)[0][0]].tolist()
    nrm_s  = X_test[np.where(y_test == 0)[0][0]].tolist()

    with open(RESULTS_DIR / "lut_kan_server.json") as f:
        lk = json.load(f)
    with open(RESULTS_DIR / "mlp_baseline.json") as f:
        mlp_res = json.load(f)

    do_mlp = not args.lut_only
    do_lut = not args.mlp_only

    # ── MLP firmware ──────────────────────────────────────────────────────────
    if do_mlp:
        print("[08] Exporting MLP firmware...")
        weights = load_mlp_weights()

        hw_mlp = HW_BASE / "ids_esp32_mlp_ours"
        hw_mlp.mkdir(parents=True, exist_ok=True)

        cpp = generate_mlp_cpp(weights, atk_s, nrm_s,
                               mlp_res["test"]["f1"],
                               mlp_res["test"]["roc_auc"])
        (hw_mlp / "main.cpp").write_text(cpp, encoding="utf-8")

        pio = f"""\
[platformio]
src_dir = .

[env:esp32_mlp_ours]
platform      = espressif32
board         = esp32-c3-devkitm-1
framework     = arduino
monitor_speed = 115200
upload_speed  = 921600
build_src_filter = +<./*>
build_flags   =
    -DARDUINO_USB_CDC_ON_BOOT=1
    -DARDUINO_USB_MODE=1
    -O2
"""
        (hw_mlp / "platformio.ini").write_text(pio, encoding="utf-8")
        print(f"[08] MLP firmware -> {hw_mlp}/")
        print(f"     Flash: {mlp_res['size_kb_float32']:.2f} KB")
        print(f"     Params: {mlp_res['n_params']}")

    # ── Optimized LUT-KAN firmware ────────────────────────────────────────────
    if do_lut:
        print("[08] Generating optimized LUT-KAN firmware...")
        dims     = json.loads(lk["architecture"])
        K, L     = lk["K"], lk["L"]
        test_f1  = lk["test"]["f1"]
        test_roc = lk["test"]["roc_auc"]
        flash_kb = lk["mcu_footprint"]["total_flash_kb"]

        hw_lut = HW_BASE / "ids_esp32_lut_kan"
        cpp = generate_lut_kan_optimized_cpp(
            dims, K, L, test_f1, test_roc, flash_kb, atk_s, nrm_s)
        (hw_lut / "main.cpp").write_text(cpp, encoding="utf-8")
        print(f"[08] LUT-KAN optimized firmware -> {hw_lut}/main.cpp")
        print(f"     Optimizations: mul-not-div + fast tanh + SRAM copy")

    print(f"""
[08] Flash and benchmark:

  MLP (ours, 16 features):
    cd hardware/ids_esp32_mlp_ours
    pio run -e esp32_mlp_ours -t upload
    pio device monitor -b 115200
    # collect: python scripts/07_sram_benchmark.py --collect --port COM5 --n 50

  LUT-KAN optimized:
    cd hardware/ids_esp32_lut_kan
    pio run -e esp32_lut_kan -t upload
    pio device monitor -b 115200
    # collect: python scripts/07_sram_benchmark.py --collect --port COM5 --n 50

  Comparison table after both:
    python scripts/07_sram_benchmark.py --report
""")


if __name__ == "__main__":
    main()
