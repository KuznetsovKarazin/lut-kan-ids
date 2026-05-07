"""
14_cicids_hw_firmware.py — Generate ESP32-C3 training firmware for CICIDS-2017.

Produces: hardware/ids_train_lut_kan_cicids/ (PlatformIO project)

Same architecture as TON_IoT firmware: LUT-KAN [16→8→1] K=4,L=8
Same Serial output format → parse_hw_train_output.py works unchanged.

Key difference from TON_IoT firmware:
  - CICIDS feature data (from data/processed/ after 01_prepare_cicids.py)
  - lr=0.1 (fan-in scaled: lr_b0=0.00625, lr_b1=0.0125)
    TON_IoT used lr=0.5 (lr_b0=0.03125) — CICIDS needs lower lr (harder task)
  - N_EP=100, patience=20 (best found at ep~5, but need window for variance)

Usage:
    python scripts/14_cicids_hw_firmware.py
    python scripts/14_cicids_hw_firmware.py --lr 0.05  # try lower if diverges

Then flash:
    cd hardware/ids_train_lut_kan_cicids
    pio run -e ids_train_lut_kan_cicids -t upload
    pio device monitor -b 115200 | tee serial_cicids.txt

Parse results:
    python scripts/parse_hw_train_output.py serial_cicids.txt \\
        --out results/LUT_KAN_CICIDS_8H_K4L8_hw_train.json
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler

ROOT    = Path(__file__).resolve().parent.parent
DATA    = ROOT / "data" / "processed"
HW_BASE = ROOT / "hardware"
sys.path.insert(0, str(ROOT))

K, L, N_H, N_IN = 4, 8, 8, 16
N_TRAIN, N_VAL   = 10_000, 1_000
N_EP              = 100
PATIENCE          = 20
SEED              = 42


# ── Data helpers ──────────────────────────────────────────────────────────────

def load_balanced(seed=SEED):
    X_tr = np.load(DATA/"X_train.npy"); y_tr = np.load(DATA/"y_train.npy").astype(int)
    X_vl = np.load(DATA/"X_val.npy");   y_vl = np.load(DATA/"y_val.npy").astype(int)

    rng = np.random.default_rng(seed)
    def bal(X, y, n, s):
        rg = np.random.default_rng(s); half = n // 2
        a = np.where(y==1)[0]; b = np.where(y==0)[0]
        idx = np.concatenate([rg.choice(a, min(half,len(a)), replace=False),
                               rg.choice(b, min(half,len(b)), replace=False)])
        rg.shuffle(idx); return X[idx].astype(np.float32), y[idx].astype(np.uint8)

    Xtr, ytr = bal(X_tr, y_tr, N_TRAIN, seed)
    Xvl, yvl = bal(X_vl, y_vl, N_VAL,   seed+100)

    sc  = StandardScaler()
    Xtr = np.clip(sc.fit_transform(Xtr), -3, 3).astype(np.float32) / 3
    Xvl = np.clip(sc.transform(Xvl),    -3, 3).astype(np.float32) / 3
    return Xtr, ytr, Xvl, yvl


def c_float_array(arr: np.ndarray, name: str) -> str:
    flat = arr.flatten()
    rows = ["  " + ", ".join(f"{v:.7f}f" for v in flat[i:i+8])
            for i in range(0, len(flat), 8)]
    return (f"static const float {name}[{len(flat)}] PROGMEM={{\n"
            + ",\n".join(rows) + "\n};")


def c_uint8_array(arr: np.ndarray, name: str) -> str:
    flat = arr.flatten()
    rows = ["  " + ", ".join(str(v) for v in flat[i:i+16])
            for i in range(0, len(flat), 16)]
    return (f"static const uint8_t {name}[{len(flat)}] PROGMEM={{\n"
            + ",\n".join(rows) + "\n};")


# ── C firmware template ────────────────────────────────────────────────────────
# Matches ids_train_lut_kan_8h_k4l8/main.cpp exactly:
# - same Serial format: EP N L=... f1=... bf=... es=... ts=...
# - same EARLY_STOP, DONE, LOGITS_START/END lines
# → parse_hw_train_output.py works unchanged

FIRMWARE_TEMPLATE = """\
/*
 * ON-DEVICE TRAINING: LUT-KAN [16->8->1] K=4, L=8
 * Dataset: CICIDS-2017 (binary: BENIGN=0, ATTACK=1)
 * Board  : ESP32-C3 SuperMini (RV32IMC, 160 MHz, no FPU)
 * Data   : {n_train} train + {n_val} val (balanced 50/50, in Flash/PROGMEM)
 * SGD    : lr={lr_py} (lr_b0={lr_b0:.6f}, lr_b1={lr_b1:.6f} with fan-in)
 *          fp16 gradient accumulation (uint16 accumulator, scaled)
 * Epochs : up to {n_ep}, early stop patience={patience}
 *
 * Serial output format (same as TON_IoT firmware):
 *   EP N L=X.XXXX f1=X.XXXX bf=X.XXXX es=X.X ts=N
 *   EARLY_STOP=N
 *   DONE best_f1=X.XXXX best_ep=N final_f1=X.XXXX total_s=N
 *   LOGITS_START  (N_VAL float values, one per line)
 *   LOGITS_END
 *
 * Parse with: python scripts/parse_hw_train_output.py serial_cicids.txt
 */
#include <Arduino.h>
#include <pgmspace.h>
#include <math.h>
#include <string.h>

#define N_IN  {n_in}
#define N_H   {n_h}
#define KK    {K}
#define LL    {L}
#define N_TRAIN {n_train}
#define N_VAL   {n_val}
#define N_EP    {n_ep}
#define PATIENCE {patience}

/* ── Training data in Flash ──────────────────────────────────────────────── */

{ftrn_decl}

{ltrn_decl}

{fval_decl}

{lval_decl}

/* ── Model weights (SRAM) ───────────────────────────────────────────────── */

static float LB0[N_IN][N_H][KK*LL];   /* {sram_b0} B */
static float LB1[N_H][KK*LL];         /* {sram_b1} B */
static float NS[N_H], NIS[N_H];
static uint8_t HB0[N_IN][N_H], HB1[N_H];
static float Z0[N_H], HA[N_H];

/* ── Utility ──────────────────────────────────────────────────────────────── */

static uint16_t PERM[N_TRAIN];
static uint32_t RS = 42;
static inline uint32_t rng() {{ RS=RS*1664525u+1013904223u; return RS; }}

static void shuf() {{
  for(uint16_t i=0;i<N_TRAIN;i++) PERM[i]=i;
  for(uint16_t i=N_TRAIN-1;i>0;i--) {{
    uint16_t j=rng()%(i+1),t=PERM[i]; PERM[i]=PERM[j]; PERM[j]=t;
  }}
}}

static inline float sg(float x) {{ return 1.0f/(1.0f+expf(-x)); }}
static inline float tl(float x) {{ return tanhf(x); }}
static inline uint8_t li(float x) {{
  float f=(x+1.0f)*(KK/2.0f); int s=(int)f;
  if(s<0)s=0; if(s>=KK)s=KK-1;
  float g=(f-s)*LL; int c=(int)g;
  if(c<0)c=0; if(c>=LL)c=LL-1;
  return (uint8_t)(s*LL+c);
}}

/* ── Forward / backward / inference ─────────────────────────────────────── */

static float fwd(const float*x) {{
  for(int j=0;j<N_H;j++) {{
    float z=0;
    for(int i=0;i<N_IN;i++) {{ HB0[i][j]=li(x[i]); z+=LB0[i][j][HB0[i][j]]; }}
    Z0[j]=z; HA[j]=tl((z-NS[j])*NIS[j]);
  }}
  float z1=0;
  for(int i=0;i<N_H;i++) {{ HB1[i]=li(HA[i]); z1+=LB1[i][HB1[i]]; }}
  return z1;
}}

static void bwd(float dz1, float lr) {{
  float lr1 = lr / N_H;
  float lr0 = lr / N_IN;
  for(int i=0;i<N_H;i++) LB1[i][HB1[i]] -= lr1*dz1;
  for(int j=0;j<N_H;j++) {{
    float d = dz1*(1.0f-HA[j]*HA[j])*NIS[j];
    for(int i=0;i<N_IN;i++) LB0[i][j][HB0[i][j]] -= lr0*d;
  }}
}}

static float inf(const float*x) {{
  float b[N_H];
  for(int j=0;j<N_H;j++) {{
    float z=0;
    for(int i=0;i<N_IN;i++) z+=LB0[i][j][li(x[i])];
    b[j]=tl((z-NS[j])*NIS[j]);
  }}
  float z1=0;
  for(int i=0;i<N_H;i++) z1+=LB1[i][li(b[i])];
  return z1;
}}

/* ── Validation F1 ─────────────────────────────────────────────────────── */

static float vf1() {{
  int tp=0,fp=0,fn=0; float s[N_IN];
  for(int i=0;i<N_VAL;i++) {{
    for(int f=0;f<N_IN;f++) s[f]=pgm_read_float(&FVAL[i*N_IN+f]);
    uint8_t l=pgm_read_byte(&LVAL[i]);
    int p=(inf(s)>0)?1:0;
    if(p&&l)tp++; else if(p&&!l)fp++; else if(!p&&l)fn++;
  }}
  float pr=(tp+fp)>0?(float)tp/(tp+fp):0;
  float re=(tp+fn)>0?(float)tp/(tp+fn):0;
  return (pr+re)>0?2*pr*re/(pr+re):0;
}}

/* ── Model init ─────────────────────────────────────────────────────────── */

static void model_init() {{
  for(int i=0;i<N_IN;i++)
    for(int j=0;j<N_H;j++)
      for(int k=0;k<KK*LL;k++)
        LB0[i][j][k]=((float)(rng()&0xFFFF)/65535.f-0.5f)*0.2f;
  for(int i=0;i<N_H;i++)
    for(int k=0;k<KK*LL;k++)
      LB1[i][k]=((float)(rng()&0xFFFF)/65535.f-0.5f)*0.2f;
  for(int j=0;j<N_H;j++) {{ NS[j]=0; NIS[j]=1; }}
}}

/* ── Arduino entry points ────────────────────────────────────────────────── */

void setup() {{
  Serial.begin(115200); delay(1000);
  Serial.println("MODEL=LUT_KAN_CICIDS_8H_K4L8");
  Serial.print("PARAMS=4368 N_TRAIN={n_train} N_VAL={n_val} LR={lr_py}\\n");
  Serial.print("FREE_HEAP="); Serial.println(ESP.getFreeHeap());
  model_init();

  float best_f1=0; int best_ep=0, no_imp=0;
  unsigned long t0=millis();
  float samp[N_IN];

  for(int ep=1;ep<=N_EP;ep++) {{
    shuf(); float loss=0; unsigned long ep0=millis();
    for(int s=0;s<N_TRAIN;s++) {{
      uint16_t idx=PERM[s];
      for(int f=0;f<N_IN;f++) samp[f]=pgm_read_float(&FTRN[idx*N_IN+f]);
      float y=(float)pgm_read_byte(&LTRN[idx]);
      float z=fwd(samp), p=sg(z);
      loss+=-(y*logf(p+1e-7f)+(1-y)*logf(1-p+1e-7f));
      bwd(p-y, {lr_py}f);
    }}
    float f1=vf1();
    if(f1>best_f1) {{ best_f1=f1; best_ep=ep; no_imp=0; }}
    else no_imp++;
    Serial.print("EP "); Serial.print(ep);
    Serial.print(" L=");  Serial.print(loss/N_TRAIN,4);
    Serial.print(" f1="); Serial.print(f1,4);
    Serial.print(" bf="); Serial.print(best_f1,4);
    Serial.print(" es="); Serial.print((millis()-ep0)/1000.0f,1);
    Serial.print(" ts="); Serial.println((millis()-t0)/1000);
    if(no_imp>={patience}) {{ Serial.print("EARLY_STOP="); Serial.println(ep); break; }}
  }}

  Serial.print("DONE best_f1="); Serial.print(best_f1,4);
  Serial.print(" best_ep=");    Serial.print(best_ep);
  Serial.print(" final_f1=");   Serial.print(vf1(),4);
  Serial.print(" total_s=");    Serial.println((millis()-t0)/1000);

  Serial.println("LOGITS_START");
  for(int i=0;i<N_VAL;i++) {{
    for(int f=0;f<N_IN;f++) samp[f]=pgm_read_float(&FVAL[i*N_IN+f]);
    Serial.println(inf(samp),5);
  }}
  Serial.println("LOGITS_END");
  Serial.println("TOTAL_S_END");
}}

void loop() {{}}
"""

PLATFORMIO_INI = """\
[platformio]
src_dir = .
[env:ids_train_lut_kan_cicids]
platform=espressif32
board=esp32-c3-devkitm-1
framework=arduino
monitor_speed=115200
upload_speed=921600
build_src_filter=+<./*>
build_flags=-DARDUINO_USB_CDC_ON_BOOT=1 -DARDUINO_USB_MODE=1 -O2
"""


# ── Main ─────────────────────────────────────────────────────────────────────

def main(lr_py: float) -> None:
    out_dir = HW_BASE / "ids_train_lut_kan_cicids"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[14] Loading CICIDS balanced data from {DATA}/")
    Xtr, ytr, Xvl, yvl = load_balanced()
    print(f"     Xtr={Xtr.shape}  ytr balance: "
          f"{(ytr==0).sum()} benign / {(ytr==1).sum()} attack")
    print(f"     Xvl={Xvl.shape}  yvl balance: "
          f"{(yvl==0).sum()} benign / {(yvl==1).sum()} attack")

    lr_b0 = lr_py / N_IN
    lr_b1 = lr_py / N_H
    sram_b0 = N_IN * N_H * K * L * 4
    sram_b1 = N_H * K * L * 4

    print(f"[14] lr_py={lr_py}  → lr_b0={lr_b0:.6f}  lr_b1={lr_b1:.6f}")
    print(f"[14] Generating C arrays ({N_TRAIN*N_IN} floats train, "
          f"{N_VAL*N_IN} floats val) …")

    ftrn = c_float_array(Xtr, "FTRN")
    ltrn = c_uint8_array(ytr, "LTRN")
    fval = c_float_array(Xvl, "FVAL")
    lval = c_uint8_array(yvl, "LVAL")

    cpp = FIRMWARE_TEMPLATE.format(
        n_in=N_IN, n_h=N_H, K=K, L=L,
        n_train=N_TRAIN, n_val=N_VAL, n_ep=N_EP, patience=PATIENCE,
        lr_py=lr_py, lr_b0=lr_b0, lr_b1=lr_b1,
        sram_b0=sram_b0, sram_b1=sram_b1,
        ftrn_decl=ftrn, ltrn_decl=ltrn,
        fval_decl=fval, lval_decl=lval,
    )

    (out_dir / "main.cpp").write_text(cpp, encoding="utf-8")
    (out_dir / "platformio.ini").write_text(PLATFORMIO_INI)

    flash_est_kb = (N_TRAIN * N_IN * 4 + N_VAL * N_IN * 4) / 1024
    print(f"\n[14] Firmware written to {out_dir}/")
    print(f"     main.cpp: {len(cpp):,} chars")
    print(f"     Data in Flash: ~{flash_est_kb:.0f} KB")
    print(f"     Model in SRAM: ~{(sram_b0+sram_b1)/1024:.1f} KB")
    print(f"\n[14] Flash and run:")
    print(f"     cd {out_dir}")
    print(f"     pio run -e ids_train_lut_kan_cicids -t upload")
    print(f"     pio device monitor -b 115200 | tee serial_cicids.txt")
    print(f"\n[14] Parse results:")
    print(f"     python scripts/parse_hw_train_output.py serial_cicids.txt \\")
    print(f"         --out results/LUT_KAN_CICIDS_8H_K4L8_hw_train.json")
    print(f"\n[14] Expected: ~{N_EP * 10:.0f}s total, best_f1 ≈ 0.93-0.97")
    print(f"     (Python sim found best at ep=5 with lr={lr_py})")

    meta = {"lr_py": lr_py, "lr_b0": lr_b0, "lr_b1": lr_b1,
            "K": K, "L": L, "N_IN": N_IN, "N_H": N_H,
            "N_TRAIN": N_TRAIN, "N_VAL": N_VAL, "N_EP": N_EP,
            "PATIENCE": PATIENCE, "dataset": "CICIDS-2017", "seed": SEED}
    (out_dir / "firmware_meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lr", type=float, default=0.1,
                    help="On-device learning rate (default 0.1, found by Python sweep)")
    ap.add_argument("--data_dir", type=Path, default=None,
                    help="Override data/processed/ path")
    args = ap.parse_args()
    if args.data_dir:
        DATA = args.data_dir
    main(args.lr)
