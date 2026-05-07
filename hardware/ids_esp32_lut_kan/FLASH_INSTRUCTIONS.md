# LUT-KAN IDS — ESP32-C3 Hardware Benchmark

## Flash and measure

```powershell
cd hardware/ids_esp32_lut_kan

# Flash + monitor (manual)
pio run -e esp32_lut_kan -t upload
pio device monitor -b 115200

# Or collect N cycles automatically (same as ids_hw):
# Each cycle = 1 ATTACK + 1 NORMAL row
# .\..\..\ids_hw\flash.ps1 -Device esp32c3 -Model lut_kan -Collect 20
```

## Expected output

```
READY
MODEL=LUT_KAN_K4_L8
BOARD=ESP32-C3-SuperMini
F1=0.9891
FLASH_KB=6.97
SRAM_INFER_BYTES=128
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
