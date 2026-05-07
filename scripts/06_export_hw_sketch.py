"""
06_export_hw_sketch.py — Generate ESP32-C3 Arduino sketch for LUT-KAN inference.

Follows the exact same pattern as ids_hw (ids_esp32_mlp/main.cpp):
  - Two hardcoded test samples: ATTACK + NORMAL (from X_test.npy)
  - micros() timing around inference
  - Serial CSV output: label,pred,logit,latency_us,sram_free,correct
  - READY + metadata on startup

After running this script:
    cd hardware/ids_esp32_lut_kan
    pio run -e esp32_lut_kan -t upload
    pio device monitor -b 115200

Or with flash.ps1 (if integrated into ids_hw):
    .\\flash.ps1 -Device esp32c3 -Model lut_kan -Collect 20

Usage:
    python scripts/06_export_hw_sketch.py
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DATA_DIR = ROOT / "data" / "processed"
HW_DIR   = ROOT / "hardware" / "ids_esp32_lut_kan"
RESULTS_DIR = ROOT / "results"


def pick_samples(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pick one confident ATTACK and one confident NORMAL sample."""
    # Load server model predictions to pick well-classified samples
    attack_idx = np.where(y == 1)[0]
    normal_idx = np.where(y == 0)[0]
    # Use first occurrence — reproducible, no randomness needed
    return X[attack_idx[0]], X[normal_idx[0]]


def fmt_float_array(arr: np.ndarray, name: str) -> str:
    vals = ", ".join(f"{v:.6f}f" for v in arr.flatten())
    return f"static const float {name}[N_FEATURES] = {{{vals}}};"


def generate_main_cpp(
    attack_sample,
    normal_sample,
    n_features: int,
    K: int,
    L: int,
    dims: list,
    test_f1: float,
    test_roc: float,
    flash_kb: float,
    sram_b: int,
) -> str:
    """
    Generate main.cpp for ESP32-C3 LUT-KAN inference.

    All weight arrays (lut_b0_lut, lut_b0_scale, lut_b0_offset,
    lut_b1_lut, ..., norm0_shift, norm0_scale) come from lut_kan_model.h.
    main.cpp contains ONLY: test samples, inference function, Serial loop.

    norm0_scale in the header is already exp(log_scale) -> use directly,
    no expf() needed.
    """
    attack_str = fmt_float_array(attack_sample, "ATTACK")
    normal_str = fmt_float_array(normal_sample, "NORMAL")

    d0, d1, d2 = dims[0], dims[1], dims[2]

    cpp = f"""\
/*
 * IDS Embedded -- LUT-KAN inference
 * Board   : ESP32-C3 SuperMini
 * Model   : LUT-KAN dims={dims}  K={K}  L={L}
 * F1      : {test_f1:.4f}   ROC-AUC: {test_roc:.4f}
 * Flash   : {flash_kb:.2f} KB (model weights in lut_kan_model.h)
 * SRAM    : {sram_b} B (two activation buffers, stack only)
 *
 * Timing  : micros() around lut_kan_infer() -- same as ids_hw
 * Output  : label,pred,logit,latency_us,sram_free,correct
 */

#include <Arduino.h>
#include <math.h>
#include "lut_kan_model.h"   /* weights: lut_b0_lut, lut_b0_scale,
                                lut_b0_offset, lut_b1_lut, lut_b1_scale,
                                lut_b1_offset, norm0_shift, norm0_scale */

#define N_FEATURES {d0}
#define N_HIDDEN   {d1}

/* -- test samples (preprocessed, 16 features) ------------------------------ */
{attack_str}
{normal_str}

/* -- LUT-KAN forward pass --------------------------------------------------- */
/*
 * Algorithm:
 *   Block 0 [{d0} -> {d1}]:
 *     for j in [0..{d1}): z[j] = sum_i lut_b0_lut[i][j][seg*L+cell]
 *                                        * lut_b0_scale[i][j] + lut_b0_offset[i][j]
 *     Norm 0: buf[j] = tanh((z[j] - norm0_shift[j]) / norm0_scale[j])
 *   Block 1 [{d1} -> 1]:
 *     out = sum_i lut_b1_lut[i][0][seg*L+cell]
 *                  * lut_b1_scale[i][0] + lut_b1_offset[i][0]
 *   Return out (raw logit: >0 -> ATTACK)
 */
static float lut_kan_infer(const float* x) {{
  const float XMIN = -1.0f, XMAX = 1.0f;
  const float SW   = (XMAX - XMIN) / {K};   /* segment width */
  const float CW   = SW / {L};              /* cell width    */

  float buf[N_HIDDEN];
  float z[N_HIDDEN];

  /* Block 0: [{d0} -> {d1}] */
  for (int j = 0; j < {d1}; j++) {{
    z[j] = 0.0f;
    for (int i = 0; i < {d0}; i++) {{
      float xi = x[i];
      if (xi < XMIN) xi = XMIN;
      if (xi > XMAX - 1e-7f) xi = XMAX - 1e-7f;
      int seg  = (int)((xi - XMIN) / SW);
      if (seg < 0) seg = 0; if (seg >= {K}) seg = {K} - 1;
      int cell = (int)((xi - XMIN - seg * SW) / CW);
      if (cell < 0) cell = 0; if (cell >= {L}) cell = {L} - 1;
      int idx  = seg * {L} + cell;
      z[j] += (float)lut_b0_lut[i][j][idx]
              * lut_b0_scale[i][j] + lut_b0_offset[i][j];
    }}
    /* Norm 0: tanh((z - shift) / scale)  -- domain [-1, 1], center 0 */
    float u  = (z[j] - norm0_shift[j]) / norm0_scale[j];
    buf[j]   = tanhf(u);
  }}

  /* Block 1: [{d1} -> 1] */
  float out = 0.0f;
  for (int i = 0; i < {d1}; i++) {{
    float xi = buf[i];
    if (xi < XMIN) xi = XMIN;
    if (xi > XMAX - 1e-7f) xi = XMAX - 1e-7f;
    int seg  = (int)((xi - XMIN) / SW);
    if (seg < 0) seg = 0; if (seg >= {K}) seg = {K} - 1;
    int cell = (int)((xi - XMIN - seg * SW) / CW);
    if (cell < 0) cell = 0; if (cell >= {L}) cell = {L} - 1;
    int idx  = seg * {L} + cell;
    out += (float)lut_b1_lut[i][0][idx]
           * lut_b1_scale[i][0] + lut_b1_offset[i][0];
  }}
  return out;   /* raw logit: >0 = ATTACK, <=0 = NORMAL */
}}

/* -- metadata --------------------------------------------------------------- */
static void send_meta() {{
  Serial.println("READY");
  Serial.println("MODEL=LUT_KAN_K{K}_L{L}");
  Serial.println("BOARD=ESP32-C3-SuperMini");
  Serial.println("F1={test_f1:.4f}");
  Serial.println("ROC_AUC={test_roc:.4f}");
  Serial.println("FLASH_KB={flash_kb:.2f}");
  Serial.println("SRAM_INFER_BYTES={sram_b}");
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
    return cpp


def generate_lut_tables_header(model_h_path: Path, K: int, L: int, dims: list[int]) -> str:
    """
    Rewrite lut_kan_model.h as 3D C arrays. Line-by-line parser, no regex.
    If the file is already in 3D format (previous run), returns it unchanged.
    """
    try:
        content = model_h_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        content = model_h_path.read_text()

    # Already converted to 3D format by a previous run?
    if "lut_b0_lut[" in content:
        print("[06] lut_kan_model.h already in 3D format — skipping conversion")
        # Return just the data section (strip header comment lines)
        data_lines = [l for l in content.splitlines()
                      if not l.startswith("/*") and not l.startswith("#pragma")
                      and not l.startswith("#include")]
        return "\n".join(data_lines)

    parsed = _parse_header_line_by_line(content)

    key0 = "lut_b0_i0_j0"
    if key0 not in parsed:
        preview = [l.strip() for l in content.splitlines()
                   if l.strip() and "static" in l][:5]
        raise ValueError(
            f"Could not find '{key0}' in {model_h_path}.\n"
            f"First 5 static lines:\n" + "\n".join(preview)
        )

    out_lines = []
    for bi in range(len(dims) - 1):
        d_in, d_out = dims[bi], dims[bi + 1]
        lut_rows, scale_rows, offset_rows = [], [], []

        for i in range(d_in):
            lut_i, scale_i, offset_i = [], [], []
            for j in range(d_out):
                base  = f"lut_b{bi}_i{i}_j{j}"
                lut_v = parsed.get(base)
                sc_v  = parsed.get(f"{base}_scale")
                off_v = parsed.get(f"{base}_offset")
                if lut_v is None or sc_v is None or off_v is None:
                    raise ValueError(f"Missing data for {base}")
                lut_i.append("{" + ", ".join(map(str, lut_v)) + "}")
                scale_i.append(f"{sc_v:.8f}f")
                offset_i.append(f"{off_v:.8f}f")
            lut_rows.append("  {" + ", ".join(lut_i) + "}")
            scale_rows.append("  {" + ", ".join(scale_i) + "}")
            offset_rows.append("  {" + ", ".join(offset_i) + "}")

        SEP = ",\n"
        out_lines += [
            f"/* Block {bi}: [{d_in} -> {d_out}] */",
            f"static const uint8_t lut_b{bi}_lut[{d_in}][{d_out}][{K*L}] = {{",
            SEP.join(lut_rows), "};",
            f"static const float   lut_b{bi}_scale[{d_in}][{d_out}] = {{",
            SEP.join(scale_rows), "};",
            f"static const float   lut_b{bi}_offset[{d_in}][{d_out}] = {{",
            SEP.join(offset_rows), "};",
            "",
        ]

    for ni in range(len(dims) - 2):
        for arr in [f"norm{ni}_shift", f"norm{ni}_scale"]:
            vals = parsed.get(arr)
            if vals is not None:
                vals_str = ", ".join(f"{v:.8f}f" for v in vals)
                out_lines.append(f"static const float {arr}[{len(vals)}] = {{{vals_str}}};")
    out_lines.append("")
    return "\n".join(out_lines)


def main() -> None:
    HW_DIR.mkdir(parents=True, exist_ok=True)

    # Load data
    X_test = np.load(DATA_DIR / "X_test.npy")
    y_test = np.load(DATA_DIR / "y_test.npy")
    with open(DATA_DIR / "metadata.json") as f:
        meta = json.load(f)
    with open(RESULTS_DIR / "lut_kan_server.json") as f:
        res = json.load(f)

    K    = res["K"]
    L    = res["L"]
    dims = json.loads(res["architecture"])
    fp   = res["mcu_footprint"]

    print(f"[06] K={K} L={L} dims={dims}")
    print(f"     n_test={len(y_test)}, features={X_test.shape[1]}")

    # Pick samples
    attack_s, normal_s = pick_samples(X_test, y_test)
    print(f"[06] ATTACK sample: {attack_s[:4]} ...")
    print(f"[06] NORMAL sample: {normal_s[:4]} ...")

    # Rewrite lut_kan_model.h with clean 3D arrays for C indexing
    orig_h = HW_DIR / "lut_kan_model.h"
    if not orig_h.exists():
        print(f"ERROR: {orig_h} not found — run scripts/03_train_lut_kan.py first")
        return

    print("[06] Rewriting lut_kan_model.h with 3D array layout...")
    new_h_content = "/* lut_kan_model.h — rewritten by 06_export_hw_sketch.py */\n"
    new_h_content += f"/* dims={dims}  K={K}  L={L} */\n"
    new_h_content += "#pragma once\n#include <stdint.h>\n\n"
    new_h_content += generate_lut_tables_header(orig_h, K, L, dims)
    orig_h.write_text(new_h_content, encoding="utf-8")

    # Generate main.cpp
    print("[06] Generating main.cpp...")
    cpp = generate_main_cpp(
        attack_sample=attack_s,
        normal_sample=normal_s,
        n_features=dims[0],
        K=K, L=L, dims=dims,
        test_f1=res["test"]["f1"],
        test_roc=res["test"]["roc_auc"],
        flash_kb=fp["total_flash_kb"],
        sram_b=fp["sram_inference_bytes"],
    )
    (HW_DIR / "main.cpp").write_text(cpp, encoding="utf-8")

    # Generate platformio.ini for this sketch
    pio_ini = f"""\
; platformio.ini for LUT-KAN IDS benchmark
; mirrors ids_hw pattern exactly

[platformio]
src_dir = .

[env:esp32_lut_kan]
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
    (HW_DIR / "platformio.ini").write_text(pio_ini, encoding="utf-8")

    # Generate flash instructions
    instructions = f"""\
# LUT-KAN IDS — ESP32-C3 Hardware Benchmark

## Flash and measure

```powershell
cd hardware/ids_esp32_lut_kan

# Flash + monitor (manual)
pio run -e esp32_lut_kan -t upload
pio device monitor -b 115200

# Or collect N cycles automatically (same as ids_hw):
# Each cycle = 1 ATTACK + 1 NORMAL row
# .\\..\\..\\ids_hw\\flash.ps1 -Device esp32c3 -Model lut_kan -Collect 20
```

## Expected output

```
READY
MODEL=LUT_KAN_K{K}_L{L}
BOARD=ESP32-C3-SuperMini
F1={res['test']['f1']:.4f}
FLASH_KB={fp['total_flash_kb']:.2f}
SRAM_INFER_BYTES={fp['sram_inference_bytes']}
HEADER:label,pred,logit,latency_us,sram_free,correct
ATTACK,1,0.8423,XX,XXXXXX,1
NORMAL,0,-1.2341,XX,XXXXXX,1
```

## What to record

- latency_us (column 4) — compare against ids_hw benchmark_log.csv
- sram_free  (column 5) — sanity check: should be >400KB (model fits in Flash, not SRAM)

## Reference (ids_hw benchmark_log.csv)
| Model          | Latency µs | SRAM bytes |
|----------------|-----------|------------|
| LogReg         | 144.0      | 1012       |
| DecisionTree   | 3.0        | 1010       |
| MLP TFLite INT8| 805.5      | 407924     |
| LUT-KAN (ours) | ???        | ???        |
"""
    (HW_DIR / "FLASH_INSTRUCTIONS.md").write_text(instructions, encoding="utf-8")

    print(f"\n[06] Generated:")
    print(f"     {HW_DIR}/main.cpp")
    print(f"     {HW_DIR}/lut_kan_model.h  (rewritten with 3D arrays)")
    print(f"     {HW_DIR}/platformio.ini")
    print(f"     {HW_DIR}/FLASH_INSTRUCTIONS.md")
    print(f"\n[06] To flash:")
    print(f"     cd hardware/ids_esp32_lut_kan")
    print(f"     pio run -e esp32_lut_kan -t upload")
    print(f"     pio device monitor -b 115200")


if __name__ == "__main__":
    main()
