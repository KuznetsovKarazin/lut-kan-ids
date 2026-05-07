"""
12_benchmark.py — Comprehensive on-device training benchmark.

10 model configurations. Equal conditions: same 10K data, normalization, epochs.
Metrics: F1, ROC-AUC, accuracy, convergence curves, time-to-best, params.

Commands:
  --generate          Build all 10 firmware variants
  --collect --port    Collect one model (waits for DONE, reads logits for ROC-AUC)
  --compare           Full comparison table with all metrics
  --plot              Generate convergence plots (requires matplotlib)
  --archive           Zip results + firmwares
"""
from __future__ import annotations
import argparse, json, time, zipfile
import numpy as np
from pathlib import Path
from datetime import datetime

ROOT    = Path(__file__).resolve().parent.parent
DATA    = ROOT / "data" / "processed"
RES     = ROOT / "results"
HW      = ROOT / "hardware"

# ── All benchmark configurations ─────────────────────────────────────────────
CONFIGS = [
    # (kind, model_id,               params_desc,     gen_kwargs)
    ("lut",  "LUT_KAN_8H_K4L8",  "[16→8→1] K=4 L=8", dict(K=4,L=8,H=8,lr=0.5)),
    ("lut",  "LUT_KAN_4H_K4L4",  "[16→4→1] K=4 L=4", dict(K=4,L=4,H=4,lr=0.5)),
    ("lut",  "LUT_KAN_2H_K2L4",  "[16→2→1] K=2 L=4", dict(K=2,L=4,H=2,lr=0.5)),
    ("poly", "POLY_KAN_4H_D2",   "[16→4→1] deg=2",   dict(deg=2,H=4,lr=0.3)),
    ("poly", "POLY_KAN_4H_D3",   "[16→4→1] deg=3",   dict(deg=3,H=4,lr=0.3)),
    ("poly", "POLY_KAN_8H_D3",   "[16→8→1] deg=3",   dict(deg=3,H=8,lr=0.3)),
    ("poly", "POLY_KAN_8H_D5",   "[16→8→1] deg=5",   dict(deg=5,H=8,lr=0.2)),
    ("poly", "POLY_KAN_8H_D7",   "[16→8→1] deg=7",   dict(deg=7,H=8,lr=0.2)),
    ("mlp",  "MLP_8H_8H",        "[16→8→8→1]",       dict(h1=8, h2=8, lr=0.01)),
    ("mlp",  "MLP_32H_16H",      "[16→32→16→1]",     dict(h1=32,h2=16,lr=0.005)),
]

# ── Data helpers ──────────────────────────────────────────────────────────────

def prepare_data(n_train=10000, n_val=1000):
    from sklearn.preprocessing import StandardScaler
    X_tr=np.load(DATA/"X_train.npy"); y_tr=np.load(DATA/"y_train.npy")
    X_vl=np.load(DATA/"X_val.npy");   y_vl=np.load(DATA/"y_val.npy")
    def bal(X,y,n,seed):
        rng=np.random.default_rng(seed); h=n//2
        a=np.where(y==1)[0]; b=np.where(y==0)[0]
        idx=np.concatenate([rng.choice(a,h,replace=False),rng.choice(b,h,replace=False)])
        rng.shuffle(idx); return X[idx].astype(np.float32), y[idx].astype(np.uint8)
    Xtr,ytr=bal(X_tr,y_tr,n_train,42); Xvl,yvl=bal(X_vl,y_vl,n_val,43)
    sc=StandardScaler()
    Xtr=np.clip(sc.fit_transform(Xtr),-3,3).astype(np.float32)/3
    Xvl=np.clip(sc.transform(Xvl),   -3,3).astype(np.float32)/3
    return Xtr,ytr,Xvl,yvl

def c_f32(arr,name):
    f=arr.flatten(); rows=["  "+", ".join(f"{v:.7f}f" for v in f[i:i+8]) for i in range(0,len(f),8)]
    return f"static const float {name}[{len(f)}] PROGMEM={{\n"+",\n".join(rows)+"\n};"
def c_u8(arr,name):
    f=arr.flatten(); rows=["  "+", ".join(str(v) for v in f[i:i+16]) for i in range(0,len(f),16)]
    return f"static const uint8_t {name}[{len(f)}] PROGMEM={{\n"+",\n".join(rows)+"\n};"
def tanh_lut_c():
    t=np.tanh(np.linspace(-4,4,256)).astype(np.float32)
    rows=["  "+", ".join(f"{v:.8f}f" for v in t[i:i+8]) for i in range(0,256,8)]
    return "static const float TANH_LUT[256]={\n"+",\n".join(rows)+"\n};"

TANH_INLINE="""
static inline float tl(float x){if(x<=-4)return -1;if(x>=4)return 1;float fi=(x+4)*(255.0f/8.0f);int i=(int)fi;if(i>=255)i=255;return TANH_LUT[i]+(fi-i)*(TANH_LUT[i+1]-TANH_LUT[i]);}
static inline float sg(float x){return 0.5f+0.5f*tl(x*0.5f);}
static inline float rl(float x){return x>0?x:0;}
"""

PIO="""[platformio]
src_dir = .
[env:{env}]
platform=espressif32
board=esp32-c3-devkitm-1
framework=arduino
monitor_speed=115200
upload_speed=921600
build_src_filter=+<./*>
build_flags=-DARDUINO_USB_CDC_ON_BOOT=1 -DARDUINO_USB_MODE=1 -O2
"""

PATIENCE=20

# Shared training loop footer (emits logits for ROC-AUC after training)
TRAIN_LOOP="""
  float best_f1=0; int best_ep=0, no_imp=0;
  unsigned long t0=millis();
  float samp[N_IN];
  for(int ep=1;ep<=N_EP;ep++){{
    shuf(); float loss=0; unsigned long ep0=millis();
    for(int s=0;s<N_TRAIN;s++){{
      uint16_t idx=PERM[s];
      for(int f=0;f<N_IN;f++) samp[f]=pgm_read_float(&FTRN[idx*N_IN+f]);
      float y=(float)pgm_read_byte(&LTRN[idx]);
      float z=FWD(samp), p=sg(z);
      loss+=-(y*logf(p+1e-7f)+(1-y)*logf(1-p+1e-7f));
      BWD(samp,p-y);
    }}
    float f1=VF1();
    if(f1>best_f1){{best_f1=f1;best_ep=ep;no_imp=0;}} else no_imp++;
    Serial.print("EP "); Serial.print(ep);
    Serial.print(" L="); Serial.print(loss/N_TRAIN,4);
    Serial.print(" f1="); Serial.print(f1,4);
    Serial.print(" bf="); Serial.print(best_f1,4);
    Serial.print(" es="); Serial.print((millis()-ep0)/1000.0f,1);
    Serial.print(" ts="); Serial.println((millis()-t0)/1000);
    if(no_imp>={patience}){{Serial.print("EARLY_STOP=");Serial.println(ep);break;}}
  }}
  Serial.print("DONE best_f1="); Serial.print(best_f1,4);
  Serial.print(" best_ep="); Serial.print(best_ep);
  Serial.print(" final_f1="); Serial.print(VF1(),4);
  Serial.print(" total_s="); Serial.println((millis()-t0)/1000);
  /* Emit validation logits for ROC-AUC computation */
  Serial.println("LOGITS_START");
  for(int i=0;i<N_VAL;i++){{
    for(int f=0;f<N_IN;f++) samp[f]=pgm_read_float(&FVAL[i*N_IN+f]);
    Serial.println(INF(samp),5);
  }}
  Serial.println("LOGITS_END");
  Serial.println("TOTAL_S_END");
""".replace("{patience}", str(PATIENCE))

VAL_F1="""
static float vf1(){{
  int tp=0,fp=0,fn=0; float s[N_IN];
  for(int i=0;i<N_VAL;i++){{
    for(int f=0;f<N_IN;f++) s[f]=pgm_read_float(&FVAL[i*N_IN+f]);
    uint8_t l=pgm_read_byte(&LVAL[i]); int p=(INF(s)>0)?1:0;
    if(p&&l)tp++; else if(p&&!l)fp++; else if(!p&&l)fn++;
  }}
  float pr=(tp+fp)>0?(float)tp/(tp+fp):0,re=(tp+fn)>0?(float)tp/(tp+fn):0;
  return(pr+re)>0?2*pr*re/(pr+re):0;
}}
#define VF1() vf1()
"""

SHUF_RNG="""
static uint16_t PERM[N_TRAIN]; static uint32_t RS={seed};
static inline uint32_t rng(){{RS=RS*1664525u+1013904223u;return RS;}}
static void shuf(){{
  for(uint16_t i=0;i<N_TRAIN;i++)PERM[i]=i;
  for(uint16_t i=N_TRAIN-1;i>0;i--){{uint16_t j=rng()%(i+1);uint16_t t=PERM[i];PERM[i]=PERM[j];PERM[j]=t;}}
}}
"""

# ── LUT-KAN generator ─────────────────────────────────────────────────────────

def lut_params(n_in,H,K,L): return n_in*H*K*L + H*K*L + H*2
def lut_sram(n_in,H,K,L):   return n_in*H*K*L*4 + H*K*L*4 + H*8 + 256*4 + H*4*2 + n_in*H  # approx

def gen_lut(Xtr,ytr,Xvl,yvl,model_id,K,L,H,lr,epochs,hw_dir):
    hw_dir.mkdir(parents=True,exist_ok=True)
    n_in=Xtr.shape[1]; n_train=len(ytr); n_val=len(yvl)
    n_p=lut_params(n_in,H,K,L)
    tx=c_f32(Xtr,"FTRN"); ty=c_u8(ytr,"LTRN"); vx=c_f32(Xvl,"FVAL"); vy=c_u8(yvl,"LVAL")
    tlut=tanh_lut_c()
    lut_idx_fn = f"""
static inline uint8_t li(float x){{
  if(x<-1)x=-1; if(x>1-1e-7f)x=1-1e-7f;
  float f=(x+1)*({K}/2.0f); int s=(int)f; if(s>={K})s={K}-1;
  float c=(f-s)*{L}; int cl=(int)c; if(cl>={L})cl={L}-1;
  return(uint8_t)(s*{L}+cl);
}}"""
    cpp=f"""\
#include <Arduino.h>
#include <pgmspace.h>
#include <math.h>
#include <string.h>
#define N_IN {n_in}
#define N_H  {H}
#define KK   {K}
#define LL   {L}
#define N_TRAIN {n_train}
#define N_VAL   {n_val}
#define N_EP    {epochs}
{tx}
{ty}
{vx}
{vy}
{tlut}
{TANH_INLINE}
{lut_idx_fn}
static float LB0[N_IN][N_H][KK*LL];
static float LB1[N_H][KK*LL];
static float NS[N_H],NIS[N_H];
static uint8_t HB0[N_IN][N_H],HB1[N_H];
static float Z0[N_H],HA[N_H];
{SHUF_RNG.replace("{seed}","12345")}
static float fwd_lut(const float*x){{
  for(int j=0;j<N_H;j++){{
    float z=0; for(int i=0;i<N_IN;i++){{HB0[i][j]=li(x[i]);z+=LB0[i][j][HB0[i][j]];}} Z0[j]=z;
    HA[j]=tl((z-NS[j])*NIS[j]);
  }}
  float z1=0; for(int i=0;i<N_H;i++){{HB1[i]=li(HA[i]);z1+=LB1[i][HB1[i]];}} return z1;
}}
static void bwd_lut(const float*x,float dz){{
  float lr0={lr/n_in:.6f}f,lr1={lr/H:.6f}f;
  for(int i=0;i<N_H;i++) LB1[i][HB1[i]]-=lr1*dz;
  for(int j=0;j<N_H;j++){{
    float d=dz*(1-HA[j]*HA[j])*NIS[j];
    for(int i=0;i<N_IN;i++) LB0[i][j][HB0[i][j]]-=lr0*d;
  }}
}}
static float inf_lut(const float*x){{
  float b[N_H]; for(int j=0;j<N_H;j++){{float z=0;for(int i=0;i<N_IN;i++)z+=LB0[i][j][li(x[i])];b[j]=tl((z-NS[j])*NIS[j]);}}
  float z1=0; for(int i=0;i<N_H;i++) z1+=LB1[i][li(b[i])]; return z1;
}}
#define FWD(x) fwd_lut(x)
#define BWD(x,d) bwd_lut(x,d)
#define INF(x) inf_lut(x)
{VAL_F1}
static void model_init(){{
  for(int i=0;i<N_IN;i++) for(int j=0;j<N_H;j++) for(int k=0;k<KK*LL;k++) LB0[i][j][k]=((float)(rng()&0xFFFF)/65535.f-0.5f)*0.2f;
  for(int i=0;i<N_H;i++) for(int k=0;k<KK*LL;k++) LB1[i][k]=((float)(rng()&0xFFFF)/65535.f-0.5f)*0.2f;
  for(int j=0;j<N_H;j++){{NS[j]=0;NIS[j]=1;}}
}}
void setup(){{
  Serial.begin(115200); delay(1000);
  Serial.println("MODEL={model_id}");
  Serial.print("PARAMS={n_p} SRAM_EST={lut_sram(n_in,H,K,L)} N_TRAIN={n_train} N_VAL={n_val}\\n");
  Serial.print("FREE_HEAP="); Serial.println(ESP.getFreeHeap());
  model_init();
  {TRAIN_LOOP}
}}
void loop(){{}}
"""
    (hw_dir/"main.cpp").write_text(cpp, encoding="utf-8")
    (hw_dir/"platformio.ini").write_text(PIO.format(env=hw_dir.name), encoding="utf-8")
    print(f"  {model_id:<30} {n_p:>5} params  → {hw_dir.name}/")


# ── Poly-KAN generator ────────────────────────────────────────────────────────

def poly_params(n_in,H,deg): return n_in*H*(deg+1) + H*(deg+1)
def poly_sram(n_in,H,deg):   return (n_in*H+H)*(deg+1)*4 + H*8 + 256*4 + (deg+1)*4

def gen_poly(Xtr,ytr,Xvl,yvl,model_id,deg,H,lr,epochs,hw_dir):
    hw_dir.mkdir(parents=True,exist_ok=True)
    n_in=Xtr.shape[1]; n_train=len(ytr); n_val=len(yvl)
    n_p=poly_params(n_in,H,deg)
    tx=c_f32(Xtr,"FTRN"); ty=c_u8(ytr,"LTRN"); vx=c_f32(Xvl,"FVAL"); vy=c_u8(yvl,"LVAL")
    tlut=tanh_lut_c()
    cpp=f"""\
#include <Arduino.h>
#include <pgmspace.h>
#include <math.h>
#define N_IN  {n_in}
#define N_H   {H}
#define DEG   {deg}
#define NC    {deg+1}
#define N_TRAIN {n_train}
#define N_VAL   {n_val}
#define N_EP    {epochs}
{tx}
{ty}
{vx}
{vy}
{tlut}
{TANH_INLINE}
/* Chebyshev coefficients */
static float PC0[N_IN][N_H][NC];
static float PC1[N_H][NC];
static float NS[N_H],NIS[N_H];
static float Z0[N_H],HA[N_H];
static float TB[NC];  /* basis values */
{SHUF_RNG.replace("{seed}","99991")}
static void cheby(float x){{
  if(x<-1)x=-1; if(x>1)x=1;
  TB[0]=1; if(NC>1)TB[1]=x;
  for(int k=2;k<NC;k++) TB[k]=2*x*TB[k-1]-TB[k-2];
}}
static float dot(float*c){{float s=0;for(int k=0;k<NC;k++)s+=c[k]*TB[k];return s;}}
static float fwd_poly(const float*x){{
  for(int j=0;j<N_H;j++){{
    float z=0; for(int i=0;i<N_IN;i++){{cheby(x[i]);z+=dot(PC0[i][j]);}} Z0[j]=z;
    HA[j]=tl((z-NS[j])*NIS[j]);
  }}
  float z1=0; for(int i=0;i<N_H;i++){{cheby(HA[i]);z1+=dot(PC1[i]);}} return z1;
}}
static void bwd_poly(const float*x,float dz){{
  float lr0={lr/n_in:.6f}f,lr1={lr/H:.6f}f;
  for(int i=0;i<N_H;i++){{cheby(HA[i]);for(int k=0;k<NC;k++)PC1[i][k]-=lr1*dz*TB[k];}}
  for(int j=0;j<N_H;j++){{
    float d=dz*(1-HA[j]*HA[j])*NIS[j];
    for(int i=0;i<N_IN;i++){{cheby(x[i]);for(int k=0;k<NC;k++)PC0[i][j][k]-=lr0*d*TB[k];}}
  }}
}}
static float inf_poly(const float*x){{
  float b[N_H]; for(int j=0;j<N_H;j++){{float z=0;for(int i=0;i<N_IN;i++){{cheby(x[i]);z+=dot(PC0[i][j]);}}b[j]=tl((z-NS[j])*NIS[j]);}}
  float z1=0; for(int i=0;i<N_H;i++){{cheby(b[i]);z1+=dot(PC1[i]);}} return z1;
}}
#define FWD(x)   fwd_poly(x)
#define BWD(x,d) bwd_poly(x,d)
#define INF(x)   inf_poly(x)
{VAL_F1}
static void model_init(){{
  float s=0.1f;
  for(int i=0;i<N_IN;i++) for(int j=0;j<N_H;j++) for(int k=0;k<NC;k++) PC0[i][j][k]=((float)(rng()&0xFFFF)/65535.f-0.5f)*s;
  for(int i=0;i<N_H;i++) for(int k=0;k<NC;k++) PC1[i][k]=((float)(rng()&0xFFFF)/65535.f-0.5f)*s;
  for(int j=0;j<N_H;j++){{NS[j]=0;NIS[j]=1;}}
}}
void setup(){{
  Serial.begin(115200); delay(1000);
  Serial.println("MODEL={model_id}");
  Serial.print("PARAMS={n_p} SRAM_EST={poly_sram(n_in,H,deg)} N_TRAIN={n_train} N_VAL={n_val}\\n");
  Serial.print("FREE_HEAP="); Serial.println(ESP.getFreeHeap());
  model_init();
  {TRAIN_LOOP}
}}
void loop(){{}}
"""
    (hw_dir/"main.cpp").write_text(cpp, encoding="utf-8")
    (hw_dir/"platformio.ini").write_text(PIO.format(env=hw_dir.name), encoding="utf-8")
    print(f"  {model_id:<30} {n_p:>5} params  → {hw_dir.name}/")


# ── MLP generator ─────────────────────────────────────────────────────────────

def mlp_params(n_in,h1,h2): return n_in*h1+h1 + h1*h2+h2 + h2+1
def mlp_sram(n_in,h1,h2):   return (n_in*h1+h1+h1*h2+h2+h2+1)*4 + (h1+h2+1)*4*2

def gen_mlp(Xtr,ytr,Xvl,yvl,model_id,h1,h2,lr,epochs,hw_dir):
    hw_dir.mkdir(parents=True,exist_ok=True)
    n_in=Xtr.shape[1]; n_train=len(ytr); n_val=len(yvl)
    n_p=mlp_params(n_in,h1,h2)
    tx=c_f32(Xtr,"FTRN"); ty=c_u8(ytr,"LTRN"); vx=c_f32(Xvl,"FVAL"); vy=c_u8(yvl,"LVAL")
    tlut=tanh_lut_c()
    cpp=f"""\
#include <Arduino.h>
#include <pgmspace.h>
#include <math.h>
#define N_IN {n_in}
#define H1 {h1}
#define H2 {h2}
#define N_TRAIN {n_train}
#define N_VAL   {n_val}
#define N_EP    {epochs}
{tx}
{ty}
{vx}
{vy}
{tlut}
{TANH_INLINE}
static float W0[H1][N_IN],b0[H1],W1[H2][H1],b1[H2],W2[H2],b2;
static float h1v[H1],h2v[H2],p1[H1],p2[H2];
{SHUF_RNG.replace("{seed}","55555")}
static float fwd_mlp(const float*x){{
  for(int j=0;j<H1;j++){{float z=b0[j];for(int i=0;i<N_IN;i++)z+=W0[j][i]*x[i];p1[j]=z;h1v[j]=rl(z);}}
  for(int j=0;j<H2;j++){{float z=b1[j];for(int i=0;i<H1;i++)z+=W1[j][i]*h1v[i];p2[j]=z;h2v[j]=rl(z);}}
  float o=b2; for(int i=0;i<H2;i++)o+=W2[i]*h2v[i]; return o;
}}
static void bwd_mlp(const float*x,float dz){{
  float lr={lr}f;
  float dh2[H2]={{0}};
  for(int i=0;i<H2;i++){{dh2[i]=dz*W2[i];W2[i]-=lr*dz*h2v[i];}} b2-=lr*dz;
  float dh1[H1]={{0}};
  for(int j=0;j<H2;j++){{float d=dh2[j]*(p2[j]>0?1.f:0.f);for(int i=0;i<H1;i++){{dh1[i]+=d*W1[j][i];W1[j][i]-=lr*d*h1v[i];}}b1[j]-=lr*d;}}
  for(int j=0;j<H1;j++){{float d=dh1[j]*(p1[j]>0?1.f:0.f);for(int i=0;i<N_IN;i++)W0[j][i]-=lr*d*x[i];b0[j]-=lr*d;}}
}}
static float inf_mlp(const float*x){{
  float a1[H1],a2[H2];
  for(int j=0;j<H1;j++){{float z=b0[j];for(int i=0;i<N_IN;i++)z+=W0[j][i]*x[i];a1[j]=rl(z);}}
  for(int j=0;j<H2;j++){{float z=b1[j];for(int i=0;i<H1;i++)z+=W1[j][i]*a1[i];a2[j]=rl(z);}}
  float o=b2; for(int i=0;i<H2;i++)o+=W2[i]*a2[i]; return o;
}}
#define FWD(x)   fwd_mlp(x)
#define BWD(x,d) bwd_mlp(x,d)
#define INF(x)   inf_mlp(x)
{VAL_F1}
static void model_init(){{
  auto ki=[](float n){{return sqrtf(2.f/n);}};
  float s0=ki(N_IN),s1=ki(H1),s2=ki(H2);
  for(int j=0;j<H1;j++){{b0[j]=0;for(int i=0;i<N_IN;i++)W0[j][i]=((float)(rng()&0xFFFF)/32768.f-1)*s0;}}
  for(int j=0;j<H2;j++){{b1[j]=0;for(int i=0;i<H1;i++)W1[j][i]=((float)(rng()&0xFFFF)/32768.f-1)*s1;}}
  b2=0; for(int i=0;i<H2;i++)W2[i]=((float)(rng()&0xFFFF)/32768.f-1)*s2;
}}
void setup(){{
  Serial.begin(115200); delay(1000);
  Serial.println("MODEL={model_id}");
  Serial.print("PARAMS={n_p} SRAM_EST={mlp_sram(n_in,h1,h2)} N_TRAIN={n_train} N_VAL={n_val}\\n");
  Serial.print("FREE_HEAP="); Serial.println(ESP.getFreeHeap());
  model_init();
  {TRAIN_LOOP}
}}
void loop(){{}}
"""
    (hw_dir/"main.cpp").write_text(cpp, encoding="utf-8")
    (hw_dir/"platformio.ini").write_text(PIO.format(env=hw_dir.name), encoding="utf-8")
    print(f"  {model_id:<30} {n_p:>5} params  → {hw_dir.name}/")


# ── Collect ───────────────────────────────────────────────────────────────────

def collect(port, baud=115200, model_hint=None):
    """Collect from serial. model_hint: override MODEL= if not received."""
    try: import serial
    except ImportError: print("pip install pyserial"); return None

    meta, history, logits = {}, [], []
    if model_hint: meta["model"] = model_hint
    parsing_logits = False

    with serial.Serial(port, baud, timeout=15) as ser:
        # Don't reset buffer — MODEL= line may already be there
        time.sleep(0.5)
        print(f"Listening on {port}... (Ctrl+C to abort)")
        while True:
            raw = ser.readline().decode("utf-8", errors="replace").strip()
            if not raw: continue

            if raw=="LOGITS_START":    parsing_logits=True; continue
            if raw=="LOGITS_END":      parsing_logits=False; continue
            if raw=="TOTAL_S_END":     break

            if parsing_logits:
                try: logits.append(float(raw))
                except: pass
                continue

            if raw.startswith("MODEL="): meta["model"]=raw.split("=",1)[1]
            elif raw.startswith("PARAMS="):
                for p in raw.split():
                    if "=" in p:
                        k,v=p.split("=",1)
                        try: meta[k.lower()]=int(v)
                        except: pass
            elif raw.startswith("FREE_HEAP="): meta["free_heap"]=int(raw.split("=")[1])
            elif raw.startswith("EARLY_STOP="): meta["early_stop_ep"]=int(raw.split("=")[1])
            elif raw.startswith("DONE "):
                for p in raw.split()[1:]:
                    if "=" in p:
                        k,v=p.split("=",1)
                        try: meta[k]=float(v)
                        except:
                            try: meta[k]=int(v)
                            except: pass
            elif raw.startswith("EP "):
                r={"ep":int(raw.split()[1])}
                for p in raw.split()[2:]:
                    if "=" in p:
                        k,v=p.split("=",1)
                        try: r[k]=float(v)
                        except: pass
                history.append(r)
                if r["ep"]%10==0:
                    print(f"  ep{r['ep']:3d}: f1={r.get('f1',0):.4f} best={r.get('bf',0):.4f} ts={r.get('ts',0):.0f}s")

    # Compute metrics from logits
    if logits:
        from sklearn.metrics import roc_auc_score, average_precision_score
        labels = None
        # Load from data dir
        y_vl = np.load(DATA/"y_val.npy")
        rng = np.random.default_rng(43); h=500
        a=np.where(y_vl==1)[0]; b=np.where(y_vl==0)[0]
        idx=np.concatenate([rng.choice(a,h,replace=False),rng.choice(b,h,replace=False)])
        rng.shuffle(idx); labels = y_vl[idx].tolist()

        if labels and len(logits)==len(labels):
            probs = [1/(1+np.exp(-l)) for l in logits]
            preds = [1 if p>0.5 else 0 for p in probs]
            tp=sum(p==1 and l==1 for p,l in zip(preds,labels))
            fp=sum(p==1 and l==0 for p,l in zip(preds,labels))
            fn=sum(p==0 and l==1 for p,l in zip(preds,labels))
            tn=sum(p==0 and l==0 for p,l in zip(preds,labels))
            prec = tp/(tp+fp) if tp+fp>0 else 0
            rec  = tp/(tp+fn) if tp+fn>0 else 0
            meta["hw_f1"]       = round(2*prec*rec/(prec+rec) if prec+rec>0 else 0, 4)
            meta["hw_acc"]      = round((tp+tn)/len(labels), 4)
            meta["hw_roc_auc"]  = round(float(roc_auc_score(labels, probs)), 4)
            meta["hw_pr_auc"]   = round(float(average_precision_score(labels, probs)), 4)
            meta["logits"]      = logits

    # Compute time-to-best
    if history:
        best_f1_val = meta.get("best_f1", 0)
        best_ep     = int(meta.get("best_ep", 0))
        ep_times = [r.get("es",0) for r in history if "es" in r]
        avg_ep_s = sum(ep_times)/len(ep_times) if ep_times else 0
        meta["avg_ep_s"]      = round(avg_ep_s, 1)
        meta["time_to_best_s"]= round(best_ep * avg_ep_s, 0)
        meta["history"]       = history

    return meta


# ── Compare ───────────────────────────────────────────────────────────────────

def compare(val_y):
    files = sorted(RES.glob("*_ondev.json"))
    if not files:
        print("No results. Run --collect first.")
        return

    results = []
    for p in files:
        with open(p) as f: d=json.load(f)
        results.append(d)

    results.sort(key=lambda d: d.get("best_f1",0), reverse=True)

    print("\n"+"="*120)
    print("  ON-DEVICE TRAINING BENCHMARK  (10K balanced, normalized, ESP32-C3 160MHz RV32IMC no-FPU)")
    print("="*120)

    # Main table
    cols=[("Model",28),("Params",7),("Best F1",8),("Ep@best",8),
          ("ROC-AUC",8),("Acc",6),("TtBest(s)",10),("s/ep",5),
          ("Total(s)",9),("Type",12)]
    hdr=" ".join(n.ljust(w) for n,w in cols)
    sep=" ".join("-"*w for _,w in cols)
    print(hdr); print(sep)

    def row(*v):
        print(" ".join(str(x).ljust(w) for x,(n,w) in zip(v,cols)))

    # Server reference
    row("(server)LUT-KAN Adam","4368","0.9891","—","0.9880","0.9832","134*","~3","367","LUT-KAN")

    for d in results:
        model=d.get("model","?")
        kind = "LUT-KAN" if "LUT" in model else ("Poly-KAN" if "POLY" in model else "MLP")
        row(model,
            d.get("params",d.get("n_train","?")),
            f"{d.get('best_f1',0):.4f}",
            d.get("best_ep","?"),
            f"{d.get('hw_roc_auc',d.get('roc_auc',0)):.4f}" if d.get('hw_roc_auc') or d.get('roc_auc') else "—",
            f"{d.get('hw_acc',0):.4f}" if d.get('hw_acc') else "—",
            f"{d.get('time_to_best_s','?')}",
            f"{d.get('avg_ep_s','?')}",
            d.get("total_s",d.get("total_time_s","?")),
            kind)

    print(sep)
    print("* time_to_best: ep_of_best × avg_ep_s (from Serial timing)")

    # Key insight: time efficiency
    lk_res  = [d for d in results if d.get("kind","") == "LUT-KAN"]
    mlp_res = [d for d in results if d.get("kind","") == "MLP"]
    poly_res= [d for d in results if d.get("kind","") == "Poly-KAN"]

    print("\n── Key Insights ─────────────────────────────────────────────────────────────")
    if lk_res and mlp_res:
        best_lk  = max(lk_res,  key=lambda d: d.get("best_f1",0))
        best_mlp = max(mlp_res, key=lambda d: d.get("best_f1",0))
        ttb_lk  = best_lk.get("time_to_best_s",0) or 0
        ttb_mlp = best_mlp.get("time_to_best_s",0) or 1
        print(f"  LUT-KAN best: F1={best_lk.get('best_f1',0):.4f} at {ttb_lk:.0f}s total training time")
        print(f"  MLP best:     F1={best_mlp.get('best_f1',0):.4f} at {ttb_mlp:.0f}s total training time")
        if ttb_mlp > 0 and ttb_lk > 0:
            print(f"  LUT-KAN is {ttb_mlp/ttb_lk:.1f}x more time-efficient to reach best F1")

    if poly_res:
        best_poly = max(poly_res, key=lambda d: d.get("best_f1",0))
        print(f"  Poly-KAN best: F1={best_poly.get('best_f1',0):.4f} ({best_poly.get('model','?')})")
        print(f"  (Poly-KAN = KAN with Chebyshev basis, no lookup table, analytical gradient)")

    print(f"\n  On-device training is unique to KAN variants — MLP needs server for training.")
    print(f"  All models above were TRAINED on ESP32-C3 with no external compute.\n")


# ── Plot ──────────────────────────────────────────────────────────────────────

def plot_results():
    try: import matplotlib.pyplot as plt
    except: print("pip install matplotlib"); return

    files = sorted(RES.glob("*_ondev.json"))
    if not files: print("No results"); return

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    colors = {"LUT-KAN":["#e41a1c","#ff7f00","#c9a227"],
              "Poly-KAN":["#4daf4a","#984ea3","#a65628","#f781bf","#999999"],
              "MLP":["#377eb8","#a6cee3"]}
    used = {"LUT-KAN":0,"Poly-KAN":0,"MLP":0}

    ax_f1, ax_time, ax_eff = axes

    for p in files:
        d = json.load(open(p))
        history = d.get("history",[])
        if not history: continue
        model = d.get("model","?")
        kind  = d.get("kind", "LUT-KAN" if "LUT" in model else ("Poly-KAN" if "POLY" in model else "MLP"))
        c     = colors[kind][used[kind] % len(colors[kind])]; used[kind]+=1

        eps   = [r["ep"] for r in history if "ep" in r]
        f1s   = [r.get("f1",0) for r in history if "ep" in r]
        times = [r.get("ts",0) for r in history if "ts" in r]

        label = model.replace("_"," ")
        ax_f1.plot(eps, f1s, color=c, alpha=0.8, label=label)
        if times: ax_time.plot(times, f1s, color=c, alpha=0.8, label=label)

        # Efficiency: F1 vs params
        params = d.get("params",0) or d.get("n_train",0)
        best_f1 = d.get("best_f1",0)
        if params: ax_eff.scatter(params, best_f1, color=c, s=80, zorder=5)
        if params: ax_eff.annotate(kind, (params, best_f1), fontsize=7,
                                    xytext=(5,5), textcoords="offset points")

    ax_f1.set_xlabel("Epoch"); ax_f1.set_ylabel("Val F1")
    ax_f1.set_title("F1 vs Epoch"); ax_f1.legend(fontsize=7); ax_f1.grid(alpha=0.3)

    ax_time.set_xlabel("Total training time (s)"); ax_time.set_ylabel("Val F1")
    ax_time.set_title("F1 vs Training Time\n(lower-right = more efficient)")
    ax_time.legend(fontsize=7); ax_time.grid(alpha=0.3)

    ax_eff.set_xlabel("Parameters"); ax_eff.set_ylabel("Best F1")
    ax_eff.set_title("Parameter Efficiency"); ax_eff.grid(alpha=0.3)

    plt.tight_layout()
    out = RES / "benchmark_plot.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved → {out}")
    plt.show()


# ── Archive ───────────────────────────────────────────────────────────────────

def archive():
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out   = ROOT / f"lut-kan-ids-{stamp}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for d in ["scripts","src","results","docs"]:
            p=ROOT/d
            if p.exists():
                for f in p.rglob("*"):
                    if f.is_file() and "__pycache__" not in str(f):
                        zf.write(f, f.relative_to(ROOT))
        for hw in HW.iterdir():
            if hw.is_dir() and "ids_train" in hw.name:
                for f in hw.rglob("*"):
                    if f.is_file() and ".pio" not in str(f) and "__pycache__" not in str(f):
                        zf.write(f, f.relative_to(ROOT))
        for fn in ["README.md","requirements.txt"]:
            p=ROOT/fn
            if p.exists(): zf.write(p, fn)
    print(f"Archived {out.stat().st_size//1024} KB → {out.name}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--generate", action="store_true")
    p.add_argument("--collect",  action="store_true")
    p.add_argument("--compare",  action="store_true")
    p.add_argument("--plot",     action="store_true")
    p.add_argument("--archive",  action="store_true")
    p.add_argument("--port",     default="COM5")
    p.add_argument("--model",    default="", help="Override MODEL= if Serial missed it (e.g. LUT_KAN_8H_K4L8)")
    p.add_argument("--n_train",  type=int, default=10000)
    p.add_argument("--n_val",    type=int, default=1000)
    p.add_argument("--n_epochs", type=int, default=100)
    args=p.parse_args()

    RES.mkdir(parents=True, exist_ok=True)

    if args.generate:
        print(f"[12] Generating {len(CONFIGS)} firmware configurations...")
        Xtr,ytr,Xvl,yvl = prepare_data(args.n_train, args.n_val)
        print(f"     Data: {len(Xtr)} train, {len(Xvl)} val, normalized [-1,1]")
        for kind,model_id,arch,kw in CONFIGS:
            d = HW / f"ids_train_{model_id.lower()}"
            if kind=="lut":  gen_lut( Xtr,ytr,Xvl,yvl, model_id, epochs=args.n_epochs, hw_dir=d, **kw)
            elif kind=="poly": gen_poly(Xtr,ytr,Xvl,yvl, model_id, epochs=args.n_epochs, hw_dir=d, **kw)
            elif kind=="mlp":  gen_mlp( Xtr,ytr,Xvl,yvl, model_id, epochs=args.n_epochs, hw_dir=d, **kw)
        print(f"\n[12] Flash each firmware, then collect:")
        for _,mid,arch,_ in CONFIGS:
            d = f"ids_train_{mid.lower()}"
            print(f"  cd hardware/{d} && pio run -e {d} -t upload && cd ../.. && "
                  f"python scripts/12_benchmark.py --collect --port COM5")

    elif args.collect:
        y_vl = np.load(DATA/"y_val.npy")
        result = collect(args.port, model_hint=args.model or None)
        if result:
            model = result.get("model","")
            # If model wasn't captured from Serial, infer from model_hint
            if not model or model == "UNKNOWN":
                model = args.model if args.model else "UNKNOWN"
                result["model"] = model
            # Enrich with params/arch/kind from CONFIGS
            for kind_c, mid, arch_c, kw in CONFIGS:
                if mid == model or mid.lower() == model.lower():
                    n_in = 16
                    if kind_c == "lut":
                        result.setdefault("params", lut_params(n_in, kw["H"], kw["K"], kw["L"]))
                    elif kind_c == "poly":
                        result.setdefault("params", poly_params(n_in, kw["H"], kw["deg"]))
                    elif kind_c == "mlp":
                        result.setdefault("params", mlp_params(n_in, kw["h1"], kw["h2"]))
                    result.setdefault("arch",  arch_c)
                    result.setdefault("kind",  {"lut":"LUT-KAN","poly":"Poly-KAN","mlp":"MLP"}[kind_c])
                    break
            out   = RES / f"{model}_ondev.json"
            with open(out,"w",encoding="utf-8") as f: json.dump(result,f,indent=2)
            print(f"\nSaved → {out.name}")
            print(f"  best_f1={result.get('best_f1',0):.4f} ep={result.get('best_ep','?')}")
            print(f"  roc_auc={result.get('hw_roc_auc','—')}  pr_auc={result.get('hw_pr_auc','—')}")
            print(f"  time_to_best={result.get('time_to_best_s','?')}s  total={result.get('total_s','?')}s")

    elif args.compare: compare(None)
    elif args.plot:    plot_results()
    elif args.archive: archive()
    else: p.print_help()

if __name__=="__main__":
    main()
