# lut-kan-ids

**On-device LUT-KAN training for IoT intrusion detection on ESP32-C3 SuperMini.**

Companion repository to [lut-kan-native](https://github.com/KuznetsovKarazin/lut-kan-native).
First real-world validation of direct LUT activation training on FPU-free microcontroller hardware.

> **What this project demonstrates:** A 4,368-parameter LUT-KAN model can be trained
> *directly on an ESP32-C3* (RISC-V, no FPU, 160 MHz) using float32 SGD with early stopping,
> achieving F₁ = 0.986 on TON_IoT and F₁ = 0.960 on CICIDS-2017 — without any server
> involvement after initial feature selection. Inference uses 5.5 KB SRAM vs 408 KB for TFLite MLP.

---

## Honest framing

LUT-KAN (4,368 params) is compared against MLP [16→8→8→1] (217 params) as a **typical
tinyML baseline** — not as an equal-capacity comparison. The MLP is ~20× smaller.
The contribution is **gradient-trainability at MCU scale**, not architectural superiority
over a smaller network. For reference, MLP [16→32→16→1] (1,089 params, closer in capacity)
achieves server F₁ = 0.971 on TON_IoT but cannot be retrained on the ESP32-C3 without FPU.

**On fp16:** The Python simulation validates that fp16 gradient accumulation is
equivalent to float32 (lut-kan-native experiments, 5 seeds). The deployed firmware
uses float32 SGD throughout — fp16 is a validated future optimization that would
halve the gradient buffer from ~17 KB to ~8.7 KB.

---

## Results summary

### Accuracy

| Dataset | Model | Params | Training | F₁ | ROC-AUC | ΔF₁ |
|---------|-------|--------|----------|-----|---------|-----|
| TON_IoT | LUT-KAN | 4368 | server Adam | 0.9910 | 0.9979 | — |
| TON_IoT | **LUT-KAN** | **4368** | **on-device hw** | **0.9860** | 0.9965 | **+0.005** |
| TON_IoT | LUT-KAN | 4368 | server (5-seed) | 0.980±0.005 | 0.997±0.001 | — |
| TON_IoT | MLP [16→32→16→1] | 1089 | server | 0.9707 | 0.9906 | — |
| TON_IoT | MLP [16→8→8→1] | 217 | server | 0.9414 | 0.8944 | — |
| CICIDS-2017 | LUT-KAN | 4368 | server (5-seed) | 0.976±0.004 | 0.996±0.001 | — |
| CICIDS-2017 | LUT-KAN sim | 4368 | SGD sim (5-seed) | 0.959±0.006 | 0.989±0.005 | +0.017 |
| CICIDS-2017 | **LUT-KAN** | **4368** | **on-device hw** | **0.960** | 0.988 | **+0.016** |
| CICIDS-2017 | MLP [16→32→16→1] | 1089 | server (5-seed) | 0.971±0.005 | 0.995±0.001 | — |
| CICIDS-2017 | MLP [16→8→8→1] | 217 | server (5-seed) | 0.952±0.004 | 0.989±0.004 | — |

**ΔF₁** = server F₁ − on-device F₁. TON_IoT hardware uses fixed preprocessing (same scaler as firmware);
5-seed balanced uses per-fold scaler (difference ≈0.011, not cherry-picking — see Methodology).

### Hardware inference (ESP32-C3, TON_IoT model)

| Model | Params | F₁ | Latency | SRAM | Re-trainable on MCU |
|-------|--------|-----|---------|------|---------------------|
| Decision Tree d=5 | — | 0.994 | 3 µs | 1 KB | ✗ (not gradient-based) |
| LogReg (m2cgen) | 17 | 0.990 | 144 µs | 1 KB | ✗ |
| MLP [16→8→8→1] | 217 | 0.948 | 273 µs | 68 B† | ✗ (no FPU for backward) |
| MLP TFLite INT8 | — | 0.996 | 806 µs | 408 KB | ✗ |
| **LUT-KAN NODIV** | **4368** | **0.989** | **888 µs** | **6.4 KB** | **✓** |
| LUT-KAN SRAM | 4368 | 0.989 | 999 µs | 5.5 KB | ✓ |

†MLP runtime SRAM only; weights in Flash. Backward pass requires FPU instruction set.

---

## Result files

```
results/
├── LUT_KAN_8H_K4L8_server.json            TON_IoT server (single seed, fixed pipeline)
├── LUT_KAN_8H_K4L8_ondev.json             TON_IoT hardware training ★ (Serial log embedded)
├── TON_IoT_LUT_KAN_8H_K4L8_server_5seed.json   TON_IoT server, 5 seeds, balanced test
├── TON_IoT_LUT_KAN_8H_K4L8_ondev_5seed.json    TON_IoT sim, 5 seeds, lr=2.0
├── lut_kan_ondevice_sim.json               TON_IoT Python SGD sim (original pipeline)
│
├── lut_kan_hw_sram.json                    Inference hw (SRAM variant): 999 µs, 5.5 KB
├── LUT_KAN_NODIV_K4_L8_hw.json            Inference hw (NODIV):        888 µs, 6.4 KB
├── lut_kan_hw_flash.json                   Inference hw (Flash):        1183 µs
│
├── CICIDS_LUT_KAN_8H_K4L8_server.json     CICIDS server, 5 seeds, lr=0.1 sweep
├── CICIDS_LUT_KAN_8H_K4L8_ondev.json      CICIDS sim, 5 seeds, lr=0.1
├── LUT_KAN_CICIDS_8H_K4L8_hw_train.json   CICIDS hardware training ★ (Serial log)
├── CICIDS_MLP_8H_server.json              CICIDS MLP [16→8→8→1], 5 seeds
├── CICIDS_summary.json                     CICIDS combined summary
│
├── MLP_32H_16H_server.json                TON_IoT MLP [16→32→16→1] server
├── MLP_32H_16H_ondev.json                 TON_IoT MLP large, MCU sim
├── compare.txt                             10-config TON_IoT MCU vs server benchmark
└── comparison_table.csv                    Hardware inference comparison
```

★ = real hardware run, Serial output embedded in JSON as `logits` and `history` arrays.

### Important caveats on result files

- `LUT_KAN_8H_K4L8_ondev.json` and `lut_kan_ondevice_sim.json` are **different runs** with different pipelines. The `_ondev.json` is the hardware run (matching firmware scaler); `_sim.json` is the original Python sim.
- `TON_IoT_*_5seed.json` uses a per-seed balanced test set (different normalization than firmware). The 5-seed mean F₁ ≈ 0.957 vs hardware 0.986 — this ~0.029 gap is due to different StandardScaler fit, **not** a reproducibility issue.
- `CICIDS_*_ondev.json` uses lr=0.1 (found by sweep). Using lr=2.0 on CICIDS data causes divergence.

---

## Methodology

### Data preprocessing

**TON_IoT**: binary classification (normal=0, attack=1). Top-16 features by LightGBM importance.
Balanced sampling: 50% benign, 50% attack. StandardScaler fitted on full 10K training set,
clipped to [−3, 3], divided by 3. Same scaler parameters baked into hardware firmware.

**CICIDS-2017**: 78 CICFlowMeter features, 15 attack types, binarised.  
Known data quality issues handled:
- `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv`: Windows-1252 encoding (not UTF-8)
- Multiple columns contain `Inf` values (Flow Bytes/s, IAT columns) → replaced with NaN, rows dropped
- After cleaning: 2.4M valid rows from 2.8M total

### On-device training

Architecture: `[16→8→1]`, K=4, L=8, 4368 params  
Optimizer: SGD, batch=1 (online), float32  
Learning rate is **dataset-specific** and must be determined server-side:

| Dataset | Optimal lr | Reason |
|---------|-----------|--------|
| TON_IoT | 2.0 | Near-linear boundary; top feature dns_qtype (corr=0.26) |
| CICIDS-2017 | 0.1 | 15 heterogeneous attack classes; lr≥0.5 diverges |

**Why lr differs:** The firmware uses fan-in scaling (`lr_b0 = lr/N_IN`, `lr_b1 = lr/N_H`) in the backward pass. The effective per-cell update magnitude depends on both the lr and the input distribution after normalization. CICIDS has a harder, non-linear boundary requiring smaller steps.

**Divergence pattern** (lr too high): model oscillates between predicting all-attack (F₁≈0.667 on balanced val) and all-benign (F₁=0.0). Detectable in 30 epochs.

**Early stopping** (patience=20): the firmware saves the best checkpoint and uses it for final logit output — critical because the model often finds its best point early and then degrades.

### Fixed pipeline vs 5-seed evaluation

The hardware firmware uses a StandardScaler fitted **once** on the full 10,000-sample training set.
Multi-seed Python evaluations refit the scaler on each balanced subsample (different random samples → different scale parameters → different effective lr → different F₁).

The ~0.011 F₁ difference on TON_IoT is entirely due to this normalization difference, not to cherry-picking. To reproduce the hardware result in Python: use `scripts/04_simulate_ondevice.py` (original pipeline), not `scripts/run_toniot_multiseed.py`.

---

## Datasets

| Dataset | Download | File needed | Size |
|---------|----------|-------------|------|
| TON_IoT | [Kaggle](https://www.kaggle.com/datasets/arnobbhowmik/ton-iot-network-dataset) | `train_test_network.csv` | ~500 MB |
| CICIDS-2017 | [CIC/UNB](https://www.unb.ca/cic/datasets/ids-2017.html) | `GeneratedLabelledFlows.zip` | ~900 MB |

Place at `data/train_test_network.csv` and `data/GeneratedLabelledFlows.zip`.

---

## Pipeline

```bash
pip install -r requirements.txt

# ── TON_IoT ──────────────────────────────────────────────────────────────
python scripts/01_prepare_features.py --csv data/train_test_network.csv
python scripts/03_train_lut_kan.py           # server training + exports .h header
python scripts/04_simulate_ondevice.py       # Python SGD sim (fixed pipeline)
python scripts/05_compare_results.py
python scripts/run_toniot_multiseed.py --seeds 5   # 5-seed balanced eval

# ── CICIDS-2017 ───────────────────────────────────────────────────────────
python scripts/01_prepare_cicids.py --zip data/GeneratedLabelledFlows.zip
python scripts/run_cicids_experiment.py --seeds 5 --lr 0.1

# Larger MLP baseline for fair capacity comparison:
python scripts/run_mlp32h_cicids.py --seeds 5     # MLP [16→32→16→1], 1089 params

# ── Hardware (ESP32-C3 required) ──────────────────────────────────────────
# Inference latency:
python scripts/07_sram_benchmark.py
# cd hardware/ids_infer_*/; pio run -t upload; pio device monitor

# On-device training — TON_IoT:
python scripts/11_ondevice_training.py
# cd hardware/ids_train_lut_kan_8h_k4l8/
# pio run -t upload; pio device monitor -b 115200 | tee serial_output.txt
python scripts/parse_hw_train_output.py serial_output.txt

# On-device training — CICIDS:
python scripts/14_cicids_hw_firmware.py      # lr=0.1 hardcoded
# cd hardware/ids_train_lut_kan_cicids/
# pio run -t upload; pio device monitor -b 115200 | tee serial_cicids.txt
python scripts/parse_hw_train_output.py serial_cicids.txt \
    --out results/LUT_KAN_CICIDS_8H_K4L8_hw_train.json

# ── Combined paper table ───────────────────────────────────────────────────
python scripts/compare_cicids_vs_toniot.py --latex
```

---

## Hardware setup

**Device:** ESP32-C3 SuperMini (22.52 × 18 mm, ~$1.5 USD)  
**Processor:** RISC-V RV32IMC, 160 MHz  
**Memory:** 400 KB SRAM, 4 MB Flash  
**FPU:** None — all float operations software-emulated (~20× slower than hardware float)  
**Framework:** PlatformIO with Arduino-ESP32 framework  
**Serial:** 115200 baud, USB-CDC (requires `ARDUINO_USB_CDC_ON_BOOT=1`)

**Timing:** ~10-12 seconds/epoch for TON_IoT/CICIDS [16→8→1] K=4,L=8.  
Total training: 338s (TON_IoT, 33 epochs) and 673s (CICIDS, 58 epochs).

---

## Known issues and limitations

1. **Training data embedded in Flash**: The firmware bakes 10K training samples at compile time. Streaming samples from external storage (SD card, UART) is not implemented.

2. **lr must be pre-determined server-side**: No adaptive lr scheduling on-device. Run `--lr_sweep` before generating firmware.

3. **Single MCU family validated**: All hardware results on ESP32-C3 (RISC-V). Cortex-M4 compatibility validated only in Python simulation via lut-kan-native.

4. **MLP capacity mismatch**: The MLP baseline (217 params) is ~20× smaller than LUT-KAN (4368 params). This is intentional — the small MLP represents a *deployable* tinyML model, not a fair-capacity comparison. Run `scripts/run_mlp32h_cicids.py` for a closer-capacity (1089 params) comparison.

5. **fp16 in firmware**: The deployed C firmware uses float32 throughout. fp16 gradient accumulation was validated in Python simulation to be equivalent (lut-kan-native, 5 seeds, 23/23 configurations) and would reduce gradient buffer from ~17KB to ~8.7KB.

---

## Project structure

```
src/lut_kan/        LUT-KAN core (from lut-kan-native v0.16)
src/ids/            TON_IoT preprocessing
scripts/01–05       Core TON_IoT pipeline
scripts/06–13       Hardware export, SRAM benchmark, full 10-config benchmark
scripts/14          CICIDS hardware firmware generation
scripts/run_toniot_multiseed.py    5-seed TON_IoT evaluation
scripts/run_cicids_experiment.py   5-seed CICIDS with lr sweep
scripts/run_mlp32h_cicids.py       Fair-capacity MLP comparison
scripts/parse_hw_train_output.py   Parse Serial log → JSON
hardware/           PlatformIO firmware (source only; .pio/ excluded)
results/            All JSON metrics (see table above)
docs/PLAN.md        Original project plan
```

---

## Citation

If you use this work, please cite:

```bibtex
@software{lut_kan_ids,
  title  = {lut-kan-ids: On-Device LUT-KAN Training for IoT Intrusion Detection},
  author = {Kuznetsov, Oleksandr},
  year   = {2024},
  url    = {https://github.com/KuznetsovKarazin/lut-kan-ids}
}
```

---

## Related

- **[lut-kan-native](https://github.com/KuznetsovKarazin/lut-kan-native)** —
  core library: coverage density rule, gradient stability analysis, synthetic benchmarks,
  Cortex-M4 hardware validation, fp16 equivalence experiments.

---

## License

MIT
