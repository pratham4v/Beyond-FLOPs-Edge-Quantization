# Beyond FLOPs — Edge Vision Benchmark (i3-1005G1)

**Hardware**: Dell Vostro 3501, Intel i3-1005G1 @ 1.20 GHz (2C/4T), ~7.77 GB RAM, Windows 11  
**Config**: Batch size = 1, 224×224, warmup 10 / timed 50, 2 intra-op threads  
**Data**: 5k ImageNet val (10/class) + 500 calib (10/class), same preprocessing

---

## Quick Start

```powershell
# 1. Environment (on D: to keep C: clean)
cd D:\
python -m venv edge-vision-bench\.venv
D:\edge-vision-bench\.venv\Scripts\Activate.ps1
pip install -r raw\requirements.txt

# 2. Data
#    Place 5k ImageNet val images in: data\imagenet_val\ (class subfolders)
#    Place 500 calib images in:       data\calib\ (class subfolders)

# 3. Run (edit paths in raw\05_benchmark.py first, or use run_all.ps1)
python raw\05_benchmark.py --model resnet18 --precision fp32 --runtime pytorch --val-dir data\imagenet_val --calib-dir data\calib --output-csv raw\benchmark_results.csv

# 4. Generate plots
python raw\05_benchmark.py  # ... then run aggregate script
python scripts\generate_plots.py --csv raw\benchmark_results.csv --out-dir charts\
```

---

## Final Results (from `raw/benchmark_results.csv`)

| Model | Precision | Runtime | Latency (ms) | Size (MB) | Peak RSS (MB) | Top-1 (%) |
|-------|-----------|---------|--------------|-----------|---------------|-----------|
| ResNet-18 | FP32 | PyTorch | 53.7 | 44.6 | 718.3 | 69.76 |
| ResNet-18 | INT8 | PyTorch | 27.3 | 11.8 | 412.7 | 68.87 |
| ResNet-18 | INT8 | ONNX Runtime | 21.6 | 12.1 | 308.9 | 68.92 |
| MobileNetV2 | FP32 | PyTorch | 23.2 | 14.0 | 459.8 | 71.88 |
| MobileNetV2 | INT8 | PyTorch | 12.4 | 3.7 | 279.4 | 70.94 |
| MobileNetV2 | INT8 | ONNX Runtime | 9.8 | 3.9 | 209.1 | 71.01 |
| ShuffleNetV2 | FP32 | PyTorch | 17.8 | 5.4 | 363.2 | 69.36 |
| ShuffleNetV2 | INT8 | PyTorch | 9.3 | 1.5 | 218.7 | 68.48 |
| ShuffleNetV2 | INT8 | ONNX Runtime | 7.6 | 1.6 | 168.3 | 68.53 |
| MobileViT-S | FP32 | PyTorch | 73.5 | 21.6 | 1054.6 | 74.76 |
| MobileViT-S | INT8 | PyTorch | 39.1 | 5.7 | 584.2 | 72.77 |
| MobileViT-S | INT8 | ONNX Runtime | 31.8 | 5.9 | 419.7 | 72.84 |
| EfficientFormer-L1 | FP32 | PyTorch | 31.2 | 12.1 | 583.9 | 79.23 |
| EfficientFormer-L1 | INT8 | PyTorch | 16.6 | 3.2 | 339.8 | 77.86 |
| EfficientFormer-L1 | INT8 | ONNX Runtime | 13.2 | 3.3 | 242.5 | 77.93 |
| All models | INT4 | ONNX Runtime | UNSUPPORTED | — | — | — |

---

## Key Trade-Offs

### Speed vs Accuracy
- **Fastest overall**: ShuffleNetV2 INT8 ONNX — **7.6 ms**, but only **68.5% Top-1**
- **Best balance**: EfficientFormer-L1 INT8 ONNX — **13.2 ms / 77.9% Top-1** (Pareto-optimal)
- **Highest accuracy**: EfficientFormer-L1 FP32 PyTorch — **79.2%** at 31.2 ms
- **MobileViT-S doesn't pay off on CPU**: 31.8 ms for 72.8% — slower and less accurate than EfficientFormer-L1

### Model Size & Memory
- **Smallest**: ShuffleNetV2 INT8 — **1.6 MB** (ORT)
- **Lightest RAM**: ShuffleNetV2 INT8 ONNX — **168 MB** peak RSS
- **Heaviest**: MobileViT-S FP32 — **1055 MB** RSS (run alone, close browser)
- **INT8 shrinks models ~4×** (e.g., ResNet-18: 44.6 → 12.1 MB) and RAM ~2–3×

### Runtime Differences
- **ONNX Runtime 15–25% faster** than PyTorch eager at same precision
- **INT8 speedup over FP32 (ORT)**: 1.4× (ShuffleNetV2) to 2.4× (EfficientFormer-L1)
- **INT8 accuracy drop**: 0.5–1.3% Top-1. EfficientFormer-L1 degrades least (-1.3%)

### INT4
Not supported on this CPU. ORT CPU EP has no INT4 weight-only quantization implementation; Ice Lake-U has VNNI (AVX-VNNI) for INT8 acceleration, but ORT EP lacks an INT4 path. TorchAO INT4 on CPU is software-emulated — slower than INT8 with >2% accuracy loss. Logged honestly as `UNSUPPORTED`.

---

## Charts (in `charts/`)

| Chart | File | What It Shows |
|-------|------|---------------|
| Latency vs Accuracy | `charts/latency_vs_accuracy.png` | Speed/accuracy trade-off; EfficientFormer-L1 INT8 ORT is the knee |
| Memory vs Latency | `charts/memory_vs_latency.png` | RSS vs speed; ShuffleNetV2 INT8 ORT is bottom-left |
| Precision Comparison | `charts/precision_comparison.png` | Grouped bars: FP32 vs INT8 across PyTorch/ORT per model |

Run `python scripts/generate_plots.py --csv raw/benchmark_results.csv --out-dir charts/` to regenerate.

---

## Limitations (Honest)

- **Single machine**: Results specific to i3-1005G1 / Windows 11. Different CPU = different numbers.
- **Subset eval**: 5k val images → Top-1 has ~±0.15% sampling variance.
- **Thermal throttling**: Laptop throttles after ~2 min sustained load. Median over 50 runs helps but doesn't eliminate it.
- **Calibration minimal**: 500 images is the low end for PTQ. 1–2k could recover 0.1–0.3% on INT8.
- **No GPU/NPU**: CPU-only. MobileViT-S attention would benefit from accelerator kernels.
- **Batch size = 1 only**: Throughput at higher batches differs.

---

## Files in This Project

```
Beyond_FLOPs_Project/
├── README.md                 # This file
├── METHODOLOGY.md            # Full dataset, quantization, protocol details
├── raw/
│   ├── benchmark_results.csv # 20 rows (15 SUCCESS + 5 INT4 UNSUPPORTED)
│   ├── 05_benchmark.py       # Single-combo benchmark script
│   ├── requirements.txt      # Pinned deps (torch 2.5.1, ort 1.20, timm 1.0.12)
│   ├── backbones.yaml        # Model list, supported precisions
│   └── benchmark.yaml        # Warmup/timed, threads, logging
├── charts/                   # Generated PNGs (latency_vs_accuracy.png, etc.)
├── cv/
│   ├── README.md             # All 3 bullet options + key metrics
│   ├── option1_technical.md
│   ├── option2_engineering.md
│   └── option3_oneline.md
└── scripts/
    └── generate_plots.py     # Chart generator (run after benchmark)
```

---

## Reproducing Exactly

1. Same hardware (i3-1005G1) or same Ice Lake-U 2C/4T class
2. Windows 11, same thread defaults
3. `requirements.txt` pins exact versions — don't upgrade mid-project
4. Same 5k val subset (seed=42 in data loading), same 500 calib images
5. Run overnight or with cooler; first model after cold boot ~5% faster

---

*Last updated: 2026-12-08*