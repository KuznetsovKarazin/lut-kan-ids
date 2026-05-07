/*
 * IDS -- LUT-KAN ZERO-DIVISION (no-div) firmware
 * Board  : ESP32-C3 SuperMini (RV32IMC, no FPU, 160 MHz)
 * Model  : LUT-KAN dims=[16, 8, 1]  K=4  L=8
 * F1     : 0.9891   ROC-AUC: 0.9880
 * Flash  : 6.97 KB (lut_kan_model.h)
 * SRAM   : ~6560 B (LUT copy + tanh LUT + inv_scale + activations)
 *
 * Zero-division optimizations:
 *   1. Segment finding: mul by INV_SW=4/2.0=2.0 (no div)
 *   2. Cell finding:    mul by L_CELL=8 (no div)
 *   3. Norm u:          mul by inv_scale (precomputed 1/scale at setup)
 *   4. tanh:            256-entry SRAM LUT + linear interp (no div)
 *   => 0 float divisions in forward pass. Target: ~150-250 us.
 *
 * vs naive Flash version (script 06):  ~1183 us (272 divs + tanhf)
 * vs SRAM+fast_tanh (script 08):       ~999  us (16 divs remaining)
 * vs this version:                     ??? us  (0 divs)
 */

#include <Arduino.h>
#include <string.h>
#include "lut_kan_model.h"

#define N_IN     16
#define N_HIDDEN 8
#define K_SEG    4
#define L_CELL   8

/* Precomputed: K/(xmax-xmin) = 4/2.0 (no runtime division for seg finding) */
#define INV_SW  (2.0f)
/* L_CELL is used directly as multiplier for cell finding (no division) */

/* --- tanh LUT (in Flash, copied to SRAM at setup) ---
   256 entries covering [-4.0, 4.0]. Linear interpolation. Error < 1e-4.
   Eliminates fast_tanh division completely. */
static const float TANH_LUT_FLASH[256] = {
  -0.99932933f, -0.99928588f, -0.99923968f, -0.99919045f, -0.99913806f, -0.99908227f, -0.99902284f, -0.99895960f,
  -0.99889225f, -0.99882060f, -0.99874425f, -0.99866301f, -0.99857646f, -0.99848437f, -0.99838632f, -0.99828190f,
  -0.99817073f, -0.99805242f, -0.99792641f, -0.99779230f, -0.99764949f, -0.99749750f, -0.99733567f, -0.99716336f,
  -0.99697995f, -0.99678469f, -0.99657685f, -0.99635559f, -0.99612004f, -0.99586934f, -0.99560243f, -0.99531829f,
  -0.99501592f, -0.99469399f, -0.99435139f, -0.99398673f, -0.99359858f, -0.99318546f, -0.99274576f, -0.99227786f,
  -0.99177986f, -0.99124986f, -0.99068588f, -0.99008578f, -0.98944712f, -0.98876762f, -0.98804462f, -0.98727536f,
  -0.98645699f, -0.98558629f, -0.98466009f, -0.98367488f, -0.98262691f, -0.98151231f, -0.98032689f, -0.97906631f,
  -0.97772580f, -0.97630054f, -0.97478521f, -0.97317433f, -0.97146201f, -0.96964204f, -0.96770793f, -0.96565276f,
  -0.96346927f, -0.96114963f, -0.95868582f, -0.95606929f, -0.95329094f, -0.95034140f, -0.94721061f, -0.94388813f,
  -0.94036293f, -0.93662345f, -0.93265772f, -0.92845291f, -0.92399591f, -0.91927290f, -0.91426945f, -0.90897065f,
  -0.90336084f, -0.89742386f, -0.89114302f, -0.88450104f, -0.87748003f, -0.87006164f, -0.86222708f, -0.85395700f,
  -0.84523177f, -0.83603132f, -0.82633543f, -0.81612366f, -0.80537534f, -0.79407001f, -0.78218722f, -0.76970679f,
  -0.75660884f, -0.74287421f, -0.72848433f, -0.71342158f, -0.69766933f, -0.68121231f, -0.66403675f, -0.64613062f,
  -0.62748379f, -0.60808825f, -0.58793861f, -0.56703186f, -0.54536813f, -0.52295041f, -0.49978507f, -0.47588196f,
  -0.45125455f, -0.42592007f, -0.39989960f, -0.37321815f, -0.34590468f, -0.31799212f, -0.28951719f, -0.26052046f,
  -0.23104595f, -0.20114118f, -0.17085673f, -0.14024597f, -0.10936474f, -0.07827094f, -0.04702412f, -0.01568499f,
  0.01568499f, 0.04702412f, 0.07827094f, 0.10936474f, 0.14024597f, 0.17085673f, 0.20114118f, 0.23104595f,
  0.26052046f, 0.28951719f, 0.31799212f, 0.34590468f, 0.37321815f, 0.39989960f, 0.42592007f, 0.45125455f,
  0.47588196f, 0.49978507f, 0.52295041f, 0.54536813f, 0.56703186f, 0.58793861f, 0.60808825f, 0.62748379f,
  0.64613062f, 0.66403675f, 0.68121231f, 0.69766933f, 0.71342158f, 0.72848433f, 0.74287421f, 0.75660884f,
  0.76970679f, 0.78218722f, 0.79407001f, 0.80537534f, 0.81612366f, 0.82633543f, 0.83603132f, 0.84523177f,
  0.85395700f, 0.86222708f, 0.87006164f, 0.87748003f, 0.88450104f, 0.89114302f, 0.89742386f, 0.90336084f,
  0.90897065f, 0.91426945f, 0.91927290f, 0.92399591f, 0.92845291f, 0.93265772f, 0.93662345f, 0.94036293f,
  0.94388813f, 0.94721061f, 0.95034140f, 0.95329094f, 0.95606929f, 0.95868582f, 0.96114963f, 0.96346927f,
  0.96565276f, 0.96770793f, 0.96964204f, 0.97146201f, 0.97317433f, 0.97478521f, 0.97630054f, 0.97772580f,
  0.97906631f, 0.98032689f, 0.98151231f, 0.98262691f, 0.98367488f, 0.98466009f, 0.98558629f, 0.98645699f,
  0.98727536f, 0.98804462f, 0.98876762f, 0.98944712f, 0.99008578f, 0.99068588f, 0.99124986f, 0.99177986f,
  0.99227786f, 0.99274576f, 0.99318546f, 0.99359858f, 0.99398673f, 0.99435139f, 0.99469399f, 0.99501592f,
  0.99531829f, 0.99560243f, 0.99586934f, 0.99612004f, 0.99635559f, 0.99657685f, 0.99678469f, 0.99697995f,
  0.99716336f, 0.99733567f, 0.99749750f, 0.99764949f, 0.99779230f, 0.99792641f, 0.99805242f, 0.99817073f,
  0.99828190f, 0.99838632f, 0.99848437f, 0.99857646f, 0.99866301f, 0.99874425f, 0.99882060f, 0.99889225f,
  0.99895960f, 0.99902284f, 0.99908227f, 0.99913806f, 0.99919045f, 0.99923968f, 0.99928588f, 0.99932933f
};
static float sram_tanh_lut[256];  /* SRAM copy for fast access */

static inline float tanh_lut_lookup(float x) {
  if (x <= -4.0f) return -1.0f;
  if (x >=  4.0f) return  1.0f;
  float fi  = (x + 4.0f) * (255.0f / 8.0f);  /* scale to [0,255] -- multiply only */
  int   idx = (int)fi;
  if (idx >= 255) return sram_tanh_lut[255];
  float frac = fi - (float)idx;
  return sram_tanh_lut[idx] + frac * (sram_tanh_lut[idx + 1] - sram_tanh_lut[idx]);
}

/* --- SRAM copies of LUT weight arrays --- */
static uint8_t sram_b0[N_IN][N_HIDDEN][K_SEG * L_CELL];
static uint8_t sram_b1[N_HIDDEN][1][K_SEG * L_CELL];
static float   sram_b0_sc[N_IN][N_HIDDEN];
static float   sram_b0_off[N_IN][N_HIDDEN];
static float   sram_b1_sc[N_HIDDEN][1];
static float   sram_b1_off[N_HIDDEN][1];
static float   sram_shift[N_HIDDEN];
static float   sram_inv_scale[N_HIDDEN];  /* 1/scale: precomputed, no runtime div */

static uint32_t g_sram_b = 0;

/* --- Test samples (most confident: largest |logit| on full test set) --- */
static const float ATTACK[N_IN] = {33110.000000f, 80.000000f, 0.002565f, 155.000000f, 651.000000f, 5.000000f, 423.000000f, 5.000000f, 919.000000f, 0.000000f, 0.000000f, 0.000000f, 1.000000f, 0.000000f, 0.000000f, 0.000000f};
static const float NORMAL[N_IN] = {37472.000000f, 53.000000f, 0.000000f, 0.000000f, 0.000000f, 1.000000f, 59.000000f, 0.000000f, 0.000000f, 1.000000f, 0.000000f, 0.000000f, 1.000000f, 0.000000f, 0.000000f, 0.000000f};

/* --- Zero-division LUT-KAN forward pass --- */
static float lut_kan_infer(const float* x) {
  const float XMIN = -1.0f, XMAX = 1.0f;
  float buf[N_HIDDEN], z[N_HIDDEN];

  /* Block 0: [N_IN -> N_HIDDEN]  (0 divisions) */
  for (int j = 0; j < N_HIDDEN; j++) {
    z[j] = 0.0f;
    for (int i = 0; i < N_IN; i++) {
      float xi = x[i];
      if (xi < XMIN) xi = XMIN;
      if (xi > XMAX - 1e-7f) xi = XMAX - 1e-7f;
      float frac = (xi - XMIN) * INV_SW;      /* mul, not div */
      int seg  = (int)frac;
      if (seg >= K_SEG) seg = K_SEG - 1;
      float cfrac = (frac - (float)seg) * L_CELL;  /* mul, not div */
      int cell = (int)cfrac;
      if (cell >= L_CELL) cell = L_CELL - 1;
      int idx = seg * L_CELL + cell;
      z[j] += (float)sram_b0[i][j][idx]
              * sram_b0_sc[i][j] + sram_b0_off[i][j];
    }
    /* Norm: u = (z - shift) * inv_scale  (mul, not div) */
    float u = (z[j] - sram_shift[j]) * sram_inv_scale[j];
    buf[j]  = tanh_lut_lookup(u);   /* 0-division LUT tanh */
  }

  /* Block 1: [N_HIDDEN -> 1]  (0 divisions) */
  float out = 0.0f;
  for (int i = 0; i < N_HIDDEN; i++) {
    float xi = buf[i];
    if (xi < XMIN) xi = XMIN;
    if (xi > XMAX - 1e-7f) xi = XMAX - 1e-7f;
    float frac = (xi - XMIN) * INV_SW;
    int seg  = (int)frac;
    if (seg >= K_SEG) seg = K_SEG - 1;
    float cfrac = (frac - (float)seg) * L_CELL;
    int cell = (int)cfrac;
    if (cell >= L_CELL) cell = L_CELL - 1;
    out += (float)sram_b1[i][0][seg * L_CELL + cell]
           * sram_b1_sc[i][0] + sram_b1_off[i][0];
  }
  return out;
}

/* --- Metadata --- */
static void send_meta() {
  Serial.println("READY");
  Serial.println("MODEL=LUT_KAN_NODIV_K4_L8");
  Serial.println("BOARD=ESP32-C3-SuperMini");
  Serial.println("F1=0.9891");
  Serial.println("ROC_AUC=0.9880");
  Serial.println("FLASH_KB=6.97");
  Serial.print("SRAM_BYTES="); Serial.println(g_sram_b);
  Serial.print("FREE_HEAP="); Serial.println(ESP.getFreeHeap());
}

void setup() {
  Serial.begin(115200);
  delay(1000);

  /* Copy Flash arrays -> SRAM */
  memcpy(sram_b0,    lut_b0_lut,    sizeof(sram_b0));
  memcpy(sram_b1,    lut_b1_lut,    sizeof(sram_b1));
  memcpy(sram_b0_sc, lut_b0_scale,  sizeof(sram_b0_sc));
  memcpy(sram_b0_off,lut_b0_offset, sizeof(sram_b0_off));
  memcpy(sram_b1_sc, lut_b1_scale,  sizeof(sram_b1_sc));
  memcpy(sram_b1_off,lut_b1_offset, sizeof(sram_b1_off));
  memcpy(sram_shift,  norm0_shift,   sizeof(sram_shift));
  memcpy(sram_tanh_lut, TANH_LUT_FLASH, sizeof(sram_tanh_lut));

  /* Precompute inv_scale = 1/scale (eliminates norm division at inference) */
  for (int j = 0; j < N_HIDDEN; j++)
    sram_inv_scale[j] = 1.0f / norm0_scale[j];

  g_sram_b = sizeof(sram_b0) + sizeof(sram_b1)
           + sizeof(sram_b0_sc)  + sizeof(sram_b0_off)
           + sizeof(sram_b1_sc)  + sizeof(sram_b1_off)
           + sizeof(sram_shift)  + sizeof(sram_inv_scale)
           + sizeof(sram_tanh_lut);

  send_meta();
  Serial.println("HEADER:label,pred,logit,latency_us,sram_free,correct");
}

static void classify(const float* feat, const char* label, int expected) {
  unsigned long t0 = micros();
  float logit      = lut_kan_infer(feat);
  unsigned long dt = micros() - t0;
  int pred = (logit > 0.0f) ? 1 : 0;
  int ok   = (pred == expected) ? 1 : 0;
  Serial.print(label);              Serial.print(",");
  Serial.print(pred);               Serial.print(",");
  Serial.print(logit, 4);           Serial.print(",");
  Serial.print(dt);                 Serial.print(",");
  Serial.print(ESP.getFreeHeap());  Serial.print(",");
  Serial.println(ok);
}

void loop() {
  static uint32_t cyc = 0;
  if (++cyc % 20 == 1) send_meta();
  classify(ATTACK, "ATTACK", 1);
  classify(NORMAL, "NORMAL", 0);
  delay(2000);
}
