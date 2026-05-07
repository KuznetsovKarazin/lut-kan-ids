# lut-kan-ids — Project Plan

## Goal
Demonstrate that LUT-KAN can be trained on-device (ESP32-C3, RISC-V, no FPU)
and is competitive with MLP on a real binary IDS task (TON_IoT dataset).

## Core claim
"Among gradient-trainable neural-style models, LUT-KAN achieves MLP-level
accuracy at significantly lower inference cost and SRAM footprint on MCU,
AND can be trained from scratch on the device itself."

## Why not just use Decision Trees?
Decision Trees are optimal for this task in isolation. But:
  - They cannot be trained with federated learning (no gradient)
  - They cannot be fine-tuned on-device after deployment
  - LUT-KAN is the only gradient-based model trainable on MCU without FPU

## Pipeline

### Step 1 — Feature preparation (01_prepare_features.py)
- Load TON_IoT CSV via ids.preprocessing
- Fit LGBM, extract feature importances
- Select top-K features (default K=16)
- 60/20/20 train/val/test split (stratified)
- Save: data/processed/{X_train,X_val,X_test,y_*}.npy + metadata.json

### Step 2 — MLP baseline (02_train_mlp_baseline.py)
- Small PyTorch MLP matched to LUT-KAN parameter budget
- Architecture: [K -> H -> 1], H=8, ReLU, Adam, BCE
- Output: results/mlp_baseline.json

### Step 3 — LUT-KAN server-side (03_train_lut_kan.py)
- Architecture: [K -> H -> 1], H=8, K=4, L=8 (start)
- Uses train_lut_stack, Adam, float32
- Exports model as C header for MCU
- Output: results/lut_kan_server.json + hardware/ids_esp32_lut_kan/lut_kan_model.h

### Step 4 — On-device simulation (04_simulate_ondevice.py)
- Same architecture, SGD lr=2.0, fp16 gradient accumulation
- Validates that on-device training matches server-side quality
- Output: results/lut_kan_ondevice_sim.json

### Step 5 — Comparison table (05_compare_results.py)
- Reads all results/*.json
- Prints paper-ready table: F1, accuracy, KB, SRAM estimate, latency estimate
- Saves: results/comparison_table.csv

## Hardware (future)
- Flash lut_kan_model.h to ESP32-C3 SuperMini
- Measure real inference latency
- Compare against existing MLP TFLite (805µs, 408KB SRAM)
