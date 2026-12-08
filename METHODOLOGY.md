# Methodology — Beyond FLOPs Edge Vision Benchmark

## Hardware & Platform
- **Device**: Dell Vostro 3501
- **CPU**: Intel Core i3-1005G1 @ 1.20 GHz (Ice Lake-U, 2 cores / 4 threads)
- **RAM**: ~7.77 GB total (~3–4 GB available after OS)
- **OS**: Windows 11 Home (Build 26300)
- **Storage**: Project on D: drive (keeps C: clean)

## Models Evaluated
| Model | Type | Params (M) | Source |
|-------|------|------------|--------|
| ResNet-18 | CNN | 11.2 | timm `resnet18` |
| MobileNetV2 | CNN (depthwise) | 3.5 | timm `mobilenetv2_100` |
| ShuffleNetV2 x1.0 | CNN (channel shuffle) | 1.3 | timm `shufflenet_v2_x1_0` |
| MobileViT-S | Hybrid CNN+Transformer | 5.6 | timm `mobilevit_s` |
| EfficientFormer-L1 | MetaFormer (attention) | 12.3 | timm `efficientformer_l1` |

## Precisions & Runtimes
| Precision | PyTorch | ONNX Runtime | Notes |
|-----------|---------|--------------|-------|
| FP32 | ✅ | ✅ | Baseline |
| INT8 (static PTQ) | ✅ FX graph mode | ✅ QDQ static quant | 100 calibration batches |
| INT4 | ❌ | ❌ | **ORT CPU EP lacks INT4 weight-only quantization**; Ice Lake-U has VNNI (AVX-VNNI) for INT8 |

## Dataset & Evaluation Split
- **Validation set**: ImageNet-1K val subset — **5,000 images** (10 per class, deterministic seed=42)
  - Preprocessing: Resize 256 → CenterCrop 224 → ToTensor → Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
  - No augmentation, single crop, batch_size=1
- **Calibration set**: **500 images** (10 per class, distinct from val, same preprocessing)
  - Used for static INT8 post-training quantization (both PyTorch FX and ORT)
  - 100 batches per model (batch_size=1)

## Benchmark Protocol
| Setting | Value |
|---------|-------|
| Batch size | 1 (fixed) |
| Input resolution | 224×224 |
| Warm-up runs | 10 (discarded) |
| Timed runs | 50 (median reported) |
| Threads | 2 intra-op, 1 inter-op (matches 2C/4T) |
| Latency metrics | Median, mean, p95, p99 (ms) |
| Memory metric | Peak RSS via psutil sampling (10 ms interval) |
| Accuracy | Top-1 (%) on logits |
| Model size | File size on disk (.onnx for ORT, state_dict for PT) |

## Quantization Details
- **PyTorch INT8**: `torch.ao.quantization.quantize_fx` with default x86 qconfig (static PTQ)
  - Prepare → calibrate (100 batches) → convert
- **ONNX Runtime INT8**: `onnxruntime.quantization.quantize_static`
  - Format: QDQ (Quantize-DeQuantize)
  - Activations: QUInt8 (asymmetric), Weights: QInt8 (symmetric, per-channel)
  - Calibration: Same 500-image set, 100 batches via `CalibrationDataReader`

## Result Logging
Every benchmark run appends one row to `raw/benchmark_results.csv` with:
- Model, precision, runtime, backend
- Latency: median, mean, p95, p99, min, max, std, count
- Model size (MB), peak RSS (MB), Top-1 (%)
- Status: SUCCESS / UNSUPPORTED / ERROR
- Notes: free-text (e.g., why INT4 unsupported)

## INT4 Handling
All 5 models logged as `UNSUPPORTED` for INT4 with note: "INT4 weight-only quantization not implemented in ORT CPU EP; Ice Lake-U has VNNI for INT8 but ORT EP lacks INT4 path". PyTorch INT4 via torchao falls back to software emulation — slower than INT8 with >2% accuracy drop. Not evaluated.

## Thermal / Run Order
- Models run sequentially (one at a time) to avoid RAM pressure
- 30-second cool-down between models
- Runs performed overnight to minimize background interference
- First model after cold boot may run ~5% faster (thermal)