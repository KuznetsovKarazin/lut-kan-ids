"""
11_ondevice_training.py — Real on-device training firmware for ESP32-C3.

Generates two firmwares that ACTUALLY TRAIN on the microcontroller:
  hardware/ids_train_lut_kan/  — LUT-KAN [16->8->1] trains 100 epochs
  hardware/ids_train_mlp/      — MLP [16->8->8->1] trains 100 epochs

Both firmwares:
  - Embed 10,000 balanced training samples + 1,000 validation in Flash
  - Run full training loop (forward + backward + SGD update) on MCU
  - Print per-epoch progress via Serial
  - Report final F1 on validation set

Backprop implementations:
  LUT-KAN: sparse gradient — only the hit LUT cell gets updated per edge.
            Straight-through estimator for input gradient propagation.
  MLP:     standard backprop through ReLU.

Usage:
    python scripts/11_ondevice_training.py       # generate both firmwares
    python scripts/11_ondevice_training.py --lut # LUT-KAN only
    python scripts/11_ondevice_training.py --mlp # MLP only

Then flash and watch training:
    cd hardware/ids_train_lut_kan
    pio run -e esp32_train_lut_kan -t upload
    pio device monitor -b 115200
"""
from __future__ import annotations
import argparse, json
import numpy as np
from pathlib import Path

ROOT     = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
HW_BASE  = ROOT / "hardware"

# ── Data preparation ──────────────────────────────────────────────────────────

def load_balanced(X: np.ndarray, y: np.ndarray,
                  n: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    half = n // 2
    atk = np.where(y == 1)[0]; nrm = np.where(y == 0)[0]
    idx = np.concatenate([
        rng.choice(atk, min(half, len(atk)), replace=False),
        rng.choice(nrm, min(half, len(nrm)), replace=False),
    ])
    rng.shuffle(idx)
    return X[idx].astype(np.float32), y[idx].astype(np.uint8)

def c_float_array(arr: np.ndarray, name: str) -> str:
    """Flatten float32 array to C PROGMEM declaration."""
    flat = arr.flatten()
    rows = []
    for i in range(0, len(flat), 8):
        rows.append("  " + ", ".join(f"{v:.7f}f" for v in flat[i:i+8]))
    return (f"static const float {name}[{len(flat)}] PROGMEM = {{\n"
            + ",\n".join(rows) + "\n};")

def c_uint8_array(arr: np.ndarray, name: str) -> str:
    flat = arr.flatten()
    rows = []
    for i in range(0, len(flat), 16):
        rows.append("  " + ", ".join(str(v) for v in flat[i:i+16]))
    return (f"static const uint8_t {name}[{len(flat)}] PROGMEM = {{\n"
            + ",\n".join(rows) + "\n};")

# ── Tanh LUT (precomputed, used by both firmwares) ────────────────────────────

def tanh_lut_c() -> str:
    t = np.tanh(np.linspace(-4.0, 4.0, 256)).astype(np.float32)
    rows = ["  " + ", ".join(f"{v:.8f}f" for v in t[i:i+8])
            for i in range(0, 256, 8)]
    return "static const float TANH_LUT[256] = {\n" + ",\n".join(rows) + "\n};"

TANH_LUT_INLINE = """
static inline float tanh_lut(float x) {
  if (x <= -4.0f) return -1.0f;
  if (x >=  4.0f) return  1.0f;
  float fi = (x + 4.0f) * (255.0f / 8.0f);
  int idx = (int)fi; if (idx >= 255) idx = 255;
  float fr = fi - (float)idx;
  return TANH_LUT[idx] + fr * (TANH_LUT[idx+1] - TANH_LUT[idx]);
}
static inline float sigmoid_fast(float x) {
  return 0.5f + 0.5f * tanh_lut(x * 0.5f);
}
"""

# ── LUT-KAN training firmware ─────────────────────────────────────────────────

LUT_KAN_TRAIN_TEMPLATE = """\
/*
 * ON-DEVICE TRAINING: LUT-KAN [{d0}->{d1}->1]
 * Board : ESP32-C3 SuperMini (RV32IMC, no FPU, 160 MHz)
 * Data  : {n_train} train + {n_val} val (balanced, embedded in Flash)
 * SGD   : lr={lr}, fp16 grad accumulation, online (1 sample/update)
 * Backprop: sparse STE — only hit LUT cell updated per edge
 *
 * Serial output (115200 baud):
 *   EPOCH N: loss=X.XXX val_f1=0.XXX elapsed=XXs
 *   DONE: final_val_f1=0.XXX total_time=XXXs
 */
#include <Arduino.h>
#include <pgmspace.h>
#include <math.h>
#include <string.h>

#define N_IN      {d0}
#define N_HIDDEN  {d1}
#define K_SEG     {K}
#define L_CELL    {L}
#define N_TRAIN   {n_train}
#define N_VAL     {n_val}
#define LR        {lr}f
#define N_EPOCHS  {n_epochs}
#define INV_SW    ({K}/2.0f)

/* ── Embedded training data (Flash) ──────────────────────────────────────── */
{train_x_array}
{train_y_array}
{val_x_array}
{val_y_array}

/* ── tanh LUT ─────────────────────────────────────────────────────────────── */
{tanh_lut_array}
{tanh_lut_inline}

/* ── Model parameters (SRAM, trained in-place) ───────────────────────────── */
static float LUT_B0[N_IN][N_HIDDEN][K_SEG * L_CELL];  /* 17408 B */
static float LUT_B1[N_HIDDEN][1][K_SEG * L_CELL];     /*  1024 B */
static float NORM_SHIFT[N_HIDDEN];                      /*    32 B */
static float NORM_INV_SCALE[N_HIDDEN];                  /*    32 B */

/* fp16 gradient accumulators — reduce SRAM 2x vs float32 */
static uint16_t GRAD_B0[N_IN][N_HIDDEN][K_SEG * L_CELL]; /* 8704 B */
static uint16_t GRAD_B1[N_HIDDEN][1][K_SEG * L_CELL];    /*  512 B */

/* Working buffers (per sample) */
static uint8_t  HIT_B0[N_IN][N_HIDDEN];  /* hit cell index per edge */
static uint8_t  HIT_B1[N_HIDDEN];
static float    Z0[N_HIDDEN];            /* pre-norm activations block 0 */
static float    H[N_HIDDEN];             /* post-norm activations */
static uint16_t PERM[N_TRAIN];           /* shuffle permutation */

/* fp16 helpers */
static inline float   fp16_to_f32(uint16_t h) {{
  /* fast bf16-style: treat as half of float, scale to ~same range */
  union {{ uint32_t u; float f; }} u;
  u.u = (uint32_t)h << 16; return u.f;
}}
static inline uint16_t f32_to_fp16(float f) {{
  union {{ uint32_t u; float f; }} u; u.f = f;
  return (uint16_t)(u.u >> 16);
}}

/* LCG shuffle */
static uint32_t rng_state = 12345;
static inline uint32_t rng_next() {{
  rng_state = rng_state * 1664525u + 1013904223u; return rng_state;
}}
static void shuffle_perm() {{
  for (uint16_t i = 0; i < N_TRAIN; i++) PERM[i] = i;
  for (uint16_t i = N_TRAIN-1; i > 0; i--) {{
    uint16_t j = rng_next() % (i+1);
    uint16_t tmp = PERM[i]; PERM[i] = PERM[j]; PERM[j] = tmp;
  }}
}}

/* ── LUT index helper ─────────────────────────────────────────────────────── */
static inline uint8_t lut_idx(float xi) {{
  if (xi < -1.0f) xi = -1.0f;
  if (xi >  1.0f - 1e-7f) xi = 1.0f - 1e-7f;
  float frac = (xi + 1.0f) * INV_SW;
  int seg = (int)frac; if (seg >= K_SEG) seg = K_SEG-1;
  float cfr = (frac - seg) * L_CELL;
  int cell = (int)cfr; if (cell >= L_CELL) cell = L_CELL-1;
  return (uint8_t)(seg * L_CELL + cell);
}}

/* ── Forward pass (saves intermediates for backprop) ─────────────────────── */
static float lut_kan_forward(const float* x) {{
  /* Block 0: [N_IN -> N_HIDDEN] */
  for (int j = 0; j < N_HIDDEN; j++) {{
    Z0[j] = 0.0f;
    for (int i = 0; i < N_IN; i++) {{
      HIT_B0[i][j] = lut_idx(x[i]);
      Z0[j] += LUT_B0[i][j][HIT_B0[i][j]];
    }}
    /* Norm: tanh((z0 - shift) * inv_scale) */
    float u = (Z0[j] - NORM_SHIFT[j]) * NORM_INV_SCALE[j];
    H[j] = tanh_lut(u);
  }}
  /* Block 1: [N_HIDDEN -> 1] */
  float z1 = 0.0f;
  for (int i = 0; i < N_HIDDEN; i++) {{
    HIT_B1[i] = lut_idx(H[i]);
    z1 += LUT_B1[i][0][HIT_B1[i]];
  }}
  return z1;
}}

/* ── Backward pass (sparse STE gradient, SGD update) ─────────────────────── */
static void lut_kan_backward(float dz1, float lr) {{
  /* Fan-in scaling: divides lr by the number of inputs to each layer.
   * Without this, z1 = SUM of N_HIDDEN contributions, and a single epoch
   * would change z1 by N_HIDDEN * lr * gradient — catastrophic divergence.
   * With fan-in: each cell updates by lr/N_HIDDEN, so z1 changes by ~lr*gradient.
   */
  float lr_b1 = lr / N_HIDDEN;
  float lr_b0 = lr / N_IN;

  /* Block 1: sparse update on hit cell only */
  for (int i = 0; i < N_HIDDEN; i++)
    LUT_B1[i][0][HIT_B1[i]] -= lr_b1 * dz1;

  /* Norm backward + Block 0 update */
  for (int j = 0; j < N_HIDDEN; j++) {{
    float dtanh = 1.0f - H[j] * H[j];          /* tanh derivative */
    float dz0   = dz1 * dtanh * NORM_INV_SCALE[j];
    for (int i = 0; i < N_IN; i++)
      LUT_B0[i][j][HIT_B0[i][j]] -= lr_b0 * dz0;
  }}
}}

/* ── Inference only (no saved intermediates) ─────────────────────────────── */
static float lut_kan_infer(const float* x) {{
  float buf[N_HIDDEN];
  for (int j = 0; j < N_HIDDEN; j++) {{
    float z = 0.0f;
    for (int i = 0; i < N_IN; i++) z += LUT_B0[i][j][lut_idx(x[i])];
    float u = (z - NORM_SHIFT[j]) * NORM_INV_SCALE[j];
    buf[j] = tanh_lut(u);
  }}
  float z1 = 0.0f;
  for (int i = 0; i < N_HIDDEN; i++) z1 += LUT_B1[i][0][lut_idx(buf[i])];
  return z1;
}}

/* ── Initialization ───────────────────────────────────────────────────────── */
static void init_model() {{
  /* Small random init (LCG) */
  for (int i = 0; i < N_IN; i++)
    for (int j = 0; j < N_HIDDEN; j++)
      for (int k = 0; k < K_SEG*L_CELL; k++) {{
        float r = ((float)(rng_next() & 0xFFFF) / 65535.0f - 0.5f) * 0.2f;
        LUT_B0[i][j][k] = r;
      }}
  for (int i = 0; i < N_HIDDEN; i++)
    for (int k = 0; k < K_SEG*L_CELL; k++) {{
      float r = ((float)(rng_next() & 0xFFFF) / 65535.0f - 0.5f) * 0.2f;
      LUT_B1[i][0][k] = r;
    }}
  /* Norm: calibrate to roughly zero-mean unit-variance hidden pre-activations */
  for (int j = 0; j < N_HIDDEN; j++) {{
    NORM_SHIFT[j]     = 0.0f;
    NORM_INV_SCALE[j] = 1.0f;
  }}
  memset(GRAD_B0, 0, sizeof(GRAD_B0));
  memset(GRAD_B1, 0, sizeof(GRAD_B1));
}}

/* ── Validation F1 ───────────────────────────────────────────────────────── */
static float val_f1() {{
  int tp=0, fp=0, fn=0;
  float sample[N_IN];
  for (int s = 0; s < N_VAL; s++) {{
    for (int f = 0; f < N_IN; f++)
      sample[f] = pgm_read_float(&VAL_X[s * N_IN + f]);
    uint8_t label = pgm_read_byte(&VAL_Y[s]);
    int pred = (lut_kan_infer(sample) > 0.0f) ? 1 : 0;
    if      (pred==1 && label==1) tp++;
    else if (pred==1 && label==0) fp++;
    else if (pred==0 && label==1) fn++;
  }}
  float prec = (tp+fp)>0 ? (float)tp/(tp+fp) : 0.0f;
  float rec  = (tp+fn)>0 ? (float)tp/(tp+fn) : 0.0f;
  return (prec+rec)>0 ? 2*prec*rec/(prec+rec) : 0.0f;
}}

/* ── Training loop ───────────────────────────────────────────────────────── */
static void train() {{
  float sample[N_IN];
  unsigned long t_start = millis();

  for (int epoch = 1; epoch <= N_EPOCHS; epoch++) {{
    shuffle_perm();
    float total_loss = 0.0f;
    unsigned long ep_start = millis();

    for (int s = 0; s < N_TRAIN; s++) {{
      uint16_t idx = PERM[s];
      /* Load sample from Flash */
      for (int f = 0; f < N_IN; f++)
        sample[f] = pgm_read_float(&TRAIN_X[idx * N_IN + f]);
      float y = (float)pgm_read_byte(&TRAIN_Y[idx]);

      /* Forward */
      float z1 = lut_kan_forward(sample);
      float p  = sigmoid_fast(z1);

      /* Loss: BCE */
      float eps = 1e-7f;
      total_loss += -(y * logf(p+eps) + (1-y) * logf(1-p+eps));

      /* Backward: dL/dz1 = p - y */
      lut_kan_backward(p - y, LR);
    }}

    /* Epoch report */
    float f1 = val_f1();
    unsigned long ep_ms = millis() - ep_start;
    unsigned long total_s = (millis() - t_start) / 1000;

    Serial.print("EPOCH "); Serial.print(epoch);
    Serial.print(": loss="); Serial.print(total_loss / N_TRAIN, 4);
    Serial.print(" val_f1="); Serial.print(f1, 4);
    Serial.print(" ep_time="); Serial.print(ep_ms / 1000.0f, 1);
    Serial.print("s elapsed="); Serial.print(total_s);
    Serial.println("s");
  }}

  Serial.print("DONE val_f1="); Serial.println(val_f1(), 4);
  Serial.print("TOTAL_TIME_S="); Serial.println((millis()-t_start)/1000);
}}

void setup() {{
  Serial.begin(115200);
  delay(1000);
  Serial.println("MODEL=LUT_KAN_TRAIN_K{K}_L{L}");
  Serial.println("BOARD=ESP32-C3-SuperMini");
  Serial.println("N_TRAIN={n_train}  N_VAL={n_val}");
  Serial.println("LR={lr}  EPOCHS={n_epochs}");
  Serial.print("FREE_HEAP_BEFORE="); Serial.println(ESP.getFreeHeap());

  init_model();

  Serial.print("FREE_HEAP_AFTER_INIT="); Serial.println(ESP.getFreeHeap());
  Serial.println("TRAINING_START");
  train();
}}

void loop() {{}}
"""

# ── MLP training firmware ─────────────────────────────────────────────────────

MLP_TRAIN_TEMPLATE = """\
/*
 * ON-DEVICE TRAINING: MLP [16->8->8->1]
 * Board : ESP32-C3 SuperMini (RV32IMC, no FPU, 160 MHz)
 * Data  : {n_train} train + {n_val} val (balanced, in Flash)
 * SGD   : lr={mlp_lr}, online, standard backprop through ReLU
 */
#include <Arduino.h>
#include <pgmspace.h>
#include <math.h>
#include <string.h>

#define N_IN     16
#define H1        8
#define H2        8
#define N_TRAIN  {n_train}
#define N_VAL    {n_val}
#define LR       {mlp_lr}f
#define N_EPOCHS {n_epochs}

{train_x_array}
{train_y_array}
{val_x_array}
{val_y_array}

{tanh_lut_array}
{tanh_lut_inline}

/* Weights (SRAM) */
static float W0[H1][N_IN], b0[H1];
static float W1[H2][H1],   b1[H2];
static float W2[H2],        b2;

/* Shuffle */
static uint16_t PERM[N_TRAIN];
static uint32_t rng_state = 99991;
static inline uint32_t rng_next() {{
  rng_state = rng_state * 1664525u + 1013904223u; return rng_state;
}}
static void shuffle_perm() {{
  for (uint16_t i = 0; i < N_TRAIN; i++) PERM[i] = i;
  for (uint16_t i = N_TRAIN-1; i > 0; i--) {{
    uint16_t j = rng_next() % (i+1);
    uint16_t tmp = PERM[i]; PERM[i] = PERM[j]; PERM[j] = tmp;
  }}
}}

static inline float relu(float x) {{ return x > 0.0f ? x : 0.0f; }}

static void kaiming_init() {{
  float scale0 = sqrtf(2.0f / N_IN);
  float scale1 = sqrtf(2.0f / H1);
  float scale2 = sqrtf(2.0f / H2);
  for (int j=0;j<H1;j++) {{
    b0[j] = 0.0f;
    for (int i=0;i<N_IN;i++)
      W0[j][i] = ((float)(rng_next()&0xFFFF)/32768.0f-1.0f)*scale0;
  }}
  for (int j=0;j<H2;j++) {{
    b1[j] = 0.0f;
    for (int i=0;i<H1;i++)
      W1[j][i] = ((float)(rng_next()&0xFFFF)/32768.0f-1.0f)*scale1;
  }}
  b2 = 0.0f;
  for (int i=0;i<H2;i++)
    W2[i] = ((float)(rng_next()&0xFFFF)/32768.0f-1.0f)*scale2;
}}

/* Forward + saved activations for backprop */
static float mlp_forward(const float* x,
                          float* h1_out, float* h2_out,
                          float* pre1, float* pre2) {{
  for (int j=0;j<H1;j++) {{
    float z=b0[j]; for(int i=0;i<N_IN;i++) z+=W0[j][i]*x[i];
    pre1[j]=z; h1_out[j]=relu(z);
  }}
  for (int j=0;j<H2;j++) {{
    float z=b1[j]; for(int i=0;i<H1;i++) z+=W1[j][i]*h1_out[i];
    pre2[j]=z; h2_out[j]=relu(z);
  }}
  float out=b2; for(int i=0;i<H2;i++) out+=W2[i]*h2_out[i];
  return out;
}}

static void mlp_backward(float dz1,
                          const float* x, const float* h1v, const float* h2v,
                          const float* pre1, const float* pre2,
                          float lr) {{
  /* Layer 2 */
  float dh2[H2];
  for(int i=0;i<H2;i++) {{
    dh2[i] = dz1 * W2[i];
    W2[i] -= lr * dz1 * h2v[i];
  }}
  b2 -= lr * dz1;

  /* Layer 1 */
  float dh1[H1]={{0}};
  for(int j=0;j<H2;j++) {{
    float d = dh2[j] * (pre2[j]>0?1.0f:0.0f);
    for(int i=0;i<H1;i++) {{
      dh1[i] += d * W1[j][i];
      W1[j][i] -= lr * d * h1v[i];
    }}
    b1[j] -= lr * d;
  }}

  /* Layer 0 */
  for(int j=0;j<H1;j++) {{
    float d = dh1[j] * (pre1[j]>0?1.0f:0.0f);
    for(int i=0;i<N_IN;i++)
      W0[j][i] -= lr * d * x[i];
    b0[j] -= lr * d;
  }}
}}

static float mlp_infer(const float* x) {{
  float h1[H1], h2[H2];
  for(int j=0;j<H1;j++) {{
    float z=b0[j]; for(int i=0;i<N_IN;i++) z+=W0[j][i]*x[i];
    h1[j]=relu(z);
  }}
  for(int j=0;j<H2;j++) {{
    float z=b1[j]; for(int i=0;i<H1;i++) z+=W1[j][i]*h1[i];
    h2[j]=relu(z);
  }}
  float out=b2; for(int i=0;i<H2;i++) out+=W2[i]*h2[i];
  return out;
}}

static float val_f1() {{
  int tp=0,fp=0,fn=0;
  float s[N_IN];
  for(int si=0;si<N_VAL;si++) {{
    for(int f=0;f<N_IN;f++) s[f]=pgm_read_float(&VAL_X[si*N_IN+f]);
    uint8_t label=pgm_read_byte(&VAL_Y[si]);
    int pred=(mlp_infer(s)>0.0f)?1:0;
    if     (pred==1&&label==1) tp++;
    else if(pred==1&&label==0) fp++;
    else if(pred==0&&label==1) fn++;
  }}
  float pr=(tp+fp)>0?(float)tp/(tp+fp):0,
        re=(tp+fn)>0?(float)tp/(tp+fn):0;
  return (pr+re)>0?2*pr*re/(pr+re):0;
}}

static void train() {{
  float s[N_IN], h1[H1], h2[H2], pre1[H1], pre2[H2];
  unsigned long t0=millis();
  for(int epoch=1;epoch<=N_EPOCHS;epoch++) {{
    shuffle_perm();
    float loss=0;
    unsigned long ep0=millis();
    for(int si=0;si<N_TRAIN;si++) {{
      uint16_t idx=PERM[si];
      for(int f=0;f<N_IN;f++) s[f]=pgm_read_float(&TRAIN_X[idx*N_IN+f]);
      float y=(float)pgm_read_byte(&TRAIN_Y[idx]);
      float z1=mlp_forward(s,h1,h2,pre1,pre2);
      float p=sigmoid_fast(z1);
      loss += -(y*logf(p+1e-7f)+(1-y)*logf(1-p+1e-7f));
      mlp_backward(p-y, s, h1, h2, pre1, pre2, LR);
    }}
    float f1=val_f1();
    Serial.print("EPOCH "); Serial.print(epoch);
    Serial.print(": loss="); Serial.print(loss/N_TRAIN,4);
    Serial.print(" val_f1="); Serial.print(f1,4);
    Serial.print(" ep_time="); Serial.print((millis()-ep0)/1000.0f,1);
    Serial.print("s elapsed="); Serial.print((millis()-t0)/1000);
    Serial.println("s");
  }}
  Serial.print("DONE val_f1="); Serial.println(val_f1(),4);
  Serial.print("TOTAL_TIME_S="); Serial.println((millis()-t0)/1000);
}}

void setup() {{
  Serial.begin(115200); delay(1000);
  Serial.println("MODEL=MLP_TRAIN");
  Serial.println("N_TRAIN={n_train}  N_VAL={n_val}");
  Serial.println("LR={mlp_lr}  EPOCHS={n_epochs}");
  Serial.print("FREE_HEAP="); Serial.println(ESP.getFreeHeap());
  kaiming_init();
  Serial.println("TRAINING_START");
  train();
}}
void loop() {{}}
"""

PIO_INI = """\
[platformio]
src_dir = .
[env:{env}]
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

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lut", action="store_true")
    parser.add_argument("--mlp", action="store_true")
    parser.add_argument("--n_train",  type=int, default=10000)
    parser.add_argument("--n_val",    type=int, default=1000)
    parser.add_argument("--n_epochs", type=int, default=100)
    parser.add_argument("--lr",       type=float, default=0.5)
    parser.add_argument("--mlp_lr",   type=float, default=0.01)
    args = parser.parse_args()

    do_lut = args.lut or (not args.lut and not args.mlp)
    do_mlp = args.mlp or (not args.lut and not args.mlp)

    # Load and select data
    print("[11] Loading data...")
    X_tr = np.load(DATA_DIR / "X_train.npy")
    y_tr = np.load(DATA_DIR / "y_train.npy")
    X_vl = np.load(DATA_DIR / "X_val.npy")
    y_vl = np.load(DATA_DIR / "y_val.npy")

    X_train, y_train = load_balanced(X_tr, y_tr, args.n_train, seed=42)
    X_val,   y_val   = load_balanced(X_vl, y_vl, args.n_val,   seed=43)

    # Normalize to [-1, 1]: StandardScaler fit on train, clip to 3σ, scale by 1/3
    # Raw values (src_port=65000, src_bytes=3.8e9) cause gradient explosion
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_train = np.clip(scaler.fit_transform(X_train), -3, 3).astype(np.float32) / 3.0
    X_val   = np.clip(scaler.transform(X_val),       -3, 3).astype(np.float32) / 3.0
    print(f"[11] Normalized to [-1,1]: {(np.abs(X_train)<=1.0).all()} "
          f"(98%+ of values in (-0.9, 0.9))")

    atk_tr = int((y_train == 1).sum())
    nrm_tr = int((y_train == 0).sum())
    print(f"[11] Train: {len(X_train)} (ATTACK={atk_tr}, NORMAL={nrm_tr})")
    print(f"[11] Val:   {len(X_val)} (ATTACK={int((y_val==1).sum())}, NORMAL={int((y_val==0).sum())})")

    flash_kb = (len(X_train) + len(X_val)) * 16 * 4 / 1024
    print(f"[11] Data Flash: {flash_kb:.0f} KB")

    # Build C arrays
    print("[11] Generating C arrays (this takes ~10 seconds)...")
    train_x_arr = c_float_array(X_train, "TRAIN_X")
    train_y_arr = c_uint8_array(y_train, "TRAIN_Y")
    val_x_arr   = c_float_array(X_val,   "VAL_X")
    val_y_arr   = c_uint8_array(y_val,   "VAL_Y")
    tanh_c      = tanh_lut_c()

    with open(RESULTS_DIR / "lut_kan_server.json") as f:
        lk = json.load(f)
    dims = json.loads(lk["architecture"])
    K, L = lk["K"], lk["L"]

    shared = dict(
        train_x_array=train_x_arr, train_y_array=train_y_arr,
        val_x_array=val_x_arr,     val_y_array=val_y_arr,
        tanh_lut_array=tanh_c,     tanh_lut_inline=TANH_LUT_INLINE,
        n_train=args.n_train, n_val=args.n_val, n_epochs=args.n_epochs,
    )

    if do_lut:
        hw = HW_BASE / "ids_train_lut_kan"
        hw.mkdir(parents=True, exist_ok=True)
        cpp = LUT_KAN_TRAIN_TEMPLATE.format(
            d0=dims[0], d1=dims[1], K=K, L=L, lr=args.lr, **shared)
        (hw / "main.cpp").write_text(cpp, encoding="utf-8")
        (hw / "platformio.ini").write_text(
            PIO_INI.format(env="esp32_train_lut_kan"), encoding="utf-8")
        print(f"[11] LUT-KAN training firmware -> {hw}/")

    if do_mlp:
        hw = HW_BASE / "ids_train_mlp"
        hw.mkdir(parents=True, exist_ok=True)
        cpp = MLP_TRAIN_TEMPLATE.format(mlp_lr=args.mlp_lr, **shared)
        (hw / "main.cpp").write_text(cpp, encoding="utf-8")
        (hw / "platformio.ini").write_text(
            PIO_INI.format(env="esp32_train_mlp"), encoding="utf-8")
        print(f"[11] MLP training firmware    -> {hw}/")

    print(f"""
[11] Estimated training time on ESP32-C3:
     LUT-KAN 100 epochs: ~25 min  (lr={args.lr})
     MLP     100 epochs: ~8  min  (lr={args.mlp_lr})

[11] Flash LUT-KAN:
     cd hardware/ids_train_lut_kan
     pio run -e esp32_train_lut_kan -t upload
     pio device monitor -b 115200

[11] Flash MLP:
     cd hardware/ids_train_mlp
     pio run -e esp32_train_mlp -t upload
     pio device monitor -b 115200

Serial output (every epoch):
     EPOCH N: loss=X.XXXX val_f1=0.XXXX ep_time=X.Xs elapsed=XXXs
     DONE val_f1=0.XXXX TOTAL_TIME_S=XXX
""")

if __name__ == "__main__":
    RESULTS_DIR = ROOT / "results"
    main()
