/*
 * IDS -- MLP float32 (ours, 16 features, confident samples)
 * Board  : ESP32-C3 SuperMini
 * Model  : [16->8->8->1]  217 parameters
 * F1     : 0.9484   ROC-AUC: 0.8944
 * Flash  : 0.85 KB (weights as static const -- in Flash, NOT SRAM)
 * SRAM   : 68 B (activation buffers on stack only: h1[8]+h2[8]+out)
 *
 * Test samples: MOST CONFIDENT from full test set (max |logit|).
 * hw_accuracy should be 1.00 for both.
 */
#include <Arduino.h>

#define N_IN  16
#define H1     8
#define H2     8

static const float W0[128] = {0.14494880f, -0.00935256f, 0.89030790f, -0.08829520f, 0.17367236f, -0.28036436f, -0.04047053f, 1.48390281f, -0.81493026f, -2.00476789f, -1.47630572f, 9.37728882f, -0.31688258f, -7.62741852f, 5.04180527f, 9.02315235f, -0.54671007f, -0.31377730f, -0.48236415f, 0.03576148f, -0.17081134f, 0.09226329f, -0.07324515f, -0.53174162f, -0.30944797f, -0.87158030f, 0.07980320f, 0.20572503f, -1.70156312f, -0.01916171f, 0.12981778f, 0.24137473f, -0.57583141f, -0.93422860f, -0.80488294f, 0.03382861f, 0.03370935f, -0.45658064f, -0.41163686f, -0.48723343f, -0.87309551f, -0.98576277f, -0.15633252f, 0.84836358f, -0.51624227f, 0.20981756f, -0.17794564f, 0.06946659f, -0.00137353f, -0.77668136f, -0.62606966f, -0.06589463f, -0.06017024f, -0.30437160f, 0.29354668f, -0.00527799f, 0.39853671f, -2.29070759f, -3.21281123f, 10.44787598f, 2.16106439f, -10.56780338f, 8.82728386f, 4.33794355f, 0.07986220f, -0.04452312f, -0.58699381f, -0.03790125f, 0.13562001f, 1.11900699f, 0.19133022f, -2.89113402f, 0.14035130f, 2.69711185f, 2.75478315f, -10.56897259f, 0.12880386f, 12.90049934f, -7.84613657f, -13.25149536f, 0.05305907f, -0.03640465f, 0.19167343f, -0.00932978f, 0.18229444f, -0.99605781f, 0.13039644f, 0.23434013f, -0.23154421f, -0.89300561f, -1.57153225f, 10.73104191f, 0.98035908f, -6.93937826f, 2.97893023f, 6.32990599f, 0.10900248f, -0.01089381f, 0.19066854f, -0.00660115f, 0.06846430f, -0.26005161f, 0.02225389f, -1.23310590f, 0.02933335f, 0.32738221f, -0.10150953f, 2.15559125f, 3.59671593f, 2.55617690f, -1.25553894f, -2.62793994f, 0.03844256f, -0.10055902f, -0.03096495f, -0.07576735f, 0.13163571f, 0.61750263f, 0.40378317f, -0.29536620f, 0.61569929f, 2.82298589f, 1.18570089f, -9.21003246f, -2.13487768f, 5.84703112f, -1.33810544f, -1.67243659f};
static const float b0[8] = {-0.14273314f, -1.48039198f, -0.55459046f, 1.04466665f, 0.08197895f, 0.71471465f, 3.74335885f, -1.84693205f};
static const float W1[64] = {0.11772745f, 0.34328970f, 0.12666735f, -0.50989336f, 0.18766776f, -0.20902869f, -0.08887356f, 0.33497423f, 0.08050599f, 0.03832877f, -0.37305614f, -0.16395091f, 0.20584205f, -0.20638122f, 0.07541563f, -0.38115820f, 0.06426425f, -0.05365760f, 0.07110438f, 0.04087150f, -0.14629664f, -0.32230422f, -0.58570385f, -0.03247746f, -0.29552600f, 0.29364672f, 0.12168973f, -0.14089468f, -0.10002746f, 0.30017811f, 0.26703209f, 0.14108692f, 0.24700810f, -0.12759064f, 0.11783828f, -0.00562901f, -0.08143252f, 0.03704147f, -0.04211025f, -0.08699824f, -0.08405530f, 0.10417027f, -0.43175474f, -0.29472157f, -0.09675396f, 0.18542646f, 0.02912773f, 0.15005836f, -0.11009429f, 0.03428086f, -0.28205678f, -0.55961877f, 0.33181590f, 0.04528086f, 0.22931746f, -0.26027039f, 0.30748892f, -0.14798854f, -0.14906594f, 0.20043990f, -0.27128237f, 0.35549852f, -0.06758986f, -0.38961363f};
static const float b1[8] = {1.73473263f, 0.85573381f, -0.26771742f, 1.25269735f, -0.04147684f, -3.05740952f, -0.73180366f, -0.00876075f};
static const float W2[8] = {-0.04273240f, -0.15395209f, 0.09201733f, 0.08282176f, 0.03417698f, -0.12246401f, 0.00531038f, 0.09150558f};
static const float b2[1] = {1.34400201f};

static const float ATTACK[N_IN] = {41830.000000f, 443.000000f, 358.308807f, 1303018368.000000f, 1303178624.000000f, 4.000000f, 216.000000f, 2.000000f, 112.000000f, 0.000000f, 0.000000f, 0.000000f, 1.000000f, 0.000000f, 0.000000f, 0.000000f};
static const float NORMAL[N_IN] = {53669.000000f, 80.000000f, 135.928986f, 87200.000000f, 42137268.000000f, 4097.000000f, 255956.000000f, 1408.000000f, 2050616.000000f, 0.000000f, 0.000000f, 0.000000f, 1.000000f, 0.000000f, 0.000000f, 0.000000f};

static float mlp_infer(const float* x) {
  float h1[H1], h2[H2];
  for (int j=0;j<H1;j++) {
    float z=b0[j]; for(int i=0;i<N_IN;i++) z+=W0[j*N_IN+i]*x[i];
    h1[j]=(z>0.0f)?z:0.0f;
  }
  for (int j=0;j<H2;j++) {
    float z=b1[j]; for(int i=0;i<H1;i++) z+=W1[j*H1+i]*h1[i];
    h2[j]=(z>0.0f)?z:0.0f;
  }
  float out=b2[0]; for(int i=0;i<H2;i++) out+=W2[i]*h2[i];
  return out;
}

static void send_meta() {
  Serial.println("READY");
  Serial.println("MODEL=MLP_ours_16feat_v2");
  Serial.println("BOARD=ESP32-C3-SuperMini");
  Serial.println("F1=0.9484");
  Serial.println("ROC_AUC=0.8944");
  Serial.println("FLASH_KB=0.85");
  Serial.println("SRAM_BYTES=68");
  Serial.print("FREE_HEAP="); Serial.println(ESP.getFreeHeap());
}

void setup() {
  Serial.begin(115200); delay(1000);
  send_meta();
  Serial.println("HEADER:label,pred,logit,latency_us,sram_free,correct");
}

static void classify(const float* feat,const char* label,int expected) {
  unsigned long t0=micros();
  float logit=mlp_infer(feat);
  unsigned long dt=micros()-t0;
  int pred=(logit>0.0f)?1:0, ok=(pred==expected)?1:0;
  Serial.print(label);            Serial.print(",");
  Serial.print(pred);             Serial.print(",");
  Serial.print(logit,4);          Serial.print(",");
  Serial.print(dt);               Serial.print(",");
  Serial.print(ESP.getFreeHeap());Serial.print(",");
  Serial.println(ok);
}

void loop() {
  static uint32_t cyc=0;
  if(++cyc%20==1) send_meta();
  classify(ATTACK,"ATTACK",1);
  classify(NORMAL,"NORMAL",0);
  delay(2000);
}
