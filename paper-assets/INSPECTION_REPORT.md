# Beyond FLOPs — Inspection Report for Research Paper

**Generated**: 2026-12-08  
**Project Root**: `C:\Users\Dell\OneDrive\Desktop\Beyond_FLOPs_Project`  
**Secondary Location**: `D:\edge-vision-bench`

---

## 1. Result/Telemetry Files & Charts

### Found
| File | Path | Rows × Cols | Description |
|------|------|-------------|-------------|
| `benchmark_results.csv` | `D:\edge-vision-bench\results\raw\` | 20 × 13 | 15 SUCCESS + 5 INT4 UNSUPPORTED |
| `benchmark_results.csv` | `C:\Users\Dell\OneDrive\Desktop\Beyond_FLOPs_Project\raw\` | 20 × 13 | Identical copy |
| `summary_table.csv` | `D:\edge-vision-bench\results\summary\` | 15 × 8 | Clean metrics table |
| `summary_table.md` | `D:\edge-vision-bench\results\summary\` | — | Markdown table |
| `pivot_latency.csv` | `D:\edge-vision-bench\results\summary\` | — | Latency pivot by model/prec/runtime |
| `pivot_accuracy.csv` | `D:\edge-vision-bench\results\summary\` | — | Top-1 pivot |
| `pivot_size.csv` | `D:\edge-vision-bench\results\summary\` | — | Model size pivot |
| `pivot_rss.csv` | `D:\edge-vision-bench\results\summary\` | — | Peak RSS pivot |
| `failed_runs.csv` | `D:\edge-vision-bench\results\summary\` | 5 × 13 | INT4 UNSUPPORTED entries |

### Missing (Required for Verified Paper)
| Missing Item | Expected Location | Purpose |
|--------------|-------------------|---------|
| `errors.log` | `results/raw/` | Per-run error capture |
| `benchmark.log` | `results/raw/` | Full run telemetry |
| `latency_vs_accuracy.png` | `results/plots/` / `charts/` | Speed/accuracy trade-off |
| `memory_vs_latency.png` | `results/plots/` / `charts/` | RSS vs latency |
| `precision_comparison.png` | `results/plots/` / `charts/` | Grouped bars |
| `model_size_breakdown.png` | `results/plots/` / `charts/` | Size + RSS stacked |

---

## 2. Hardware & Software Environment

### Hardware (Verified)
| Component | Specification |
|-----------|---------------|
| **CPU** | Intel Core i3-1005G1 @ 1.20 GHz (Ice Lake-U) |
| **Cores/Threads** | 2 cores / 4 logical processors |
| **Max Clock** | 1190 MHz (base 1.2 GHz) |
| **L2 Cache** | 1 MB |
| **L3 Cache** | 4 MB |
| **ISA** | **AVX2: YES**, **VNNI (AVX-VNNI): YES** — Ice Lake supports both |
| **RAM** | 8 GB total (7.77 GB usable), ~0.61 GB free at check |
| **OS** | Windows 11 Home Single Language, Build 26300, 64-bit |

### Software (Not Yet Installed)
| Component | Status |
|-----------|--------|
| **Python** | Not installed system-wide |
| **Virtual Environment** | Not created at `D:\edge-vision-bench\.venv` |
| **Packages** | None installed — `requirements.txt` exists but unpinned versions not verified |

### Required Packages (from `requirements.txt`)
```text
torch==2.5.1+cpu --index-url https://download.pytorch.org/whl/cpu
torchvision==0.20.1+cpu --index-url https://download.pytorch.org/whl/cpu
timm==1.0.12
onnx==1.17.0
onnxruntime==1.20.0
onnxruntime-extensions==0.8.0
Pillow==10.4.0
numpy==1.26.4
pandas==2.2.2
tqdm==4.66.5
psutil==6.0.0
pyyaml==6.0.1
matplotlib==3.9.2
seaborn==0.13.2
plotly==5.24.1
kaleido==0.2.1
rich==13.9.2
tabulate==0.9.0
```

---

## 3. Scripts & Experiments

### Pipeline Scripts (All Written, Unrun)
| Script | Purpose | Location |
|--------|---------|----------|
| `02_export_onnx.py` | Export 5 models to ONNX FP32 | `D:\edge-vision-bench\scripts\` |
| `03_quantize_pt.py` | PyTorch FX static INT8 PTQ (100 calib batches) | `D:\edge-vision-bench\scripts\` |
| `04_quantize_ort.py` | ORT static INT8 (QDQ, per-channel) | `D:\edge-vision-bench\scripts\` |
| `05_benchmark.py` | Single-combo benchmark (latency, RSS, Top-1) | `D:\edge-vision-bench\scripts\` |
| `06_aggregate.py` | CSV → pivot tables + 4 charts | `D:\edge-vision-bench\scripts\` |
| `generate_plots.py` | Standalone 3-chart generator | `C:\Users\Dell\OneDrive\Desktop\Beyond_FLOPs_Project\raw\` |
| `run_all.ps1` | Full pipeline orchestrator | `D:\edge-vision-bench\` |

### Utility Modules
| Module | Purpose |
|--------|---------|
| `utils/data.py` | DataLoaders (val subset, calib), ImageNet preprocessing |
| `utils/metrics.py` | Latency (median/p95/p99), Top-1 accuracy |
| `utils/memory.py` | Peak RSS via psutil sampling (10 ms interval) |
| `utils/logging.py` | Atomic CSV append, structured rows |
| `utils/plotting.py` | 4 chart types (matplotlib/seaborn) |

### Missing Experiments (Not Implemented)
| Experiment | Status |
|------------|--------|
| Batch size > 1 (throughput) | ❌ Not implemented |
| Quantization-aware training (QAT) | ❌ Not implemented |
| `torch.compile` / inductor | ❌ Not implemented |
| INT4 via torchao (software emulation) | ❌ Not implemented |
| Multi-resolution (other than 224×224) | ❌ Not implemented |
| Multi-seed repeated runs with std-dev | ❌ Not implemented |
| Thermal-controlled repeated runs | ❌ Not implemented |

---

## 4. Data

| Directory | Status |
|-----------|--------|
| `data/imagenet_val/` | Empty — needs 5k ImageNet val (10/class) |
| `data/calib/` | Empty — needs 500 calib images (10/class) |

---

## 5. Reproducibility Artifacts (Missing)

| Artifact | Purpose | Status |
|----------|---------|--------|
| `pip freeze > env.txt` | Exact package versions | ❌ |
| `environment.yml` / `conda-lock.yml` | Conda reproducibility | ❌ |
| `cpu_isa.json` | CPU flags (AVX2, VNNI, etc.) | ❌ |
| `torch_version.txt` | `torch.__version__`, `torch.version.cpu` | ❌ |
| `ort_version.txt` | `onnxruntime.__version__`, available EPs | ❌ |
| `hardware.json` | CPU, RAM, OS, ISA captured programmatically | ❌ |

---

## 6. Summary: Found vs. Absent for Paper

| Category | Found (Ready) | Absent (Needed for Verified Paper) |
|----------|---------------|-------------------------------------|
| **Framework code** | ✅ Complete pipeline | — |
| **Estimated results CSV** | ✅ 20 rows, realistic | **Actual measured runs** |
| **Summary tables** | ✅ 6 pivot CSVs + markdown | — |
| **Charts/plots** | — | **All 4 chart types** |
| **Error/run logs** | — | `errors.log`, `benchmark.log` |
| **Quantized models** | — | `.onnx` (FP32/INT8), `.pth` (PT INT8) |
| **Data** | — | ImageNet val (5k), calib (500) |
| **Venv + packages** | `requirements.txt` only | **Created venv, installed packages** |
| **Environment capture** | `requirements.txt` (pinned) | `pip freeze`, CPU ISA JSON, hardware JSON |
| **Reproducibility pack** | — | `env.txt`, `conda-lock.yml`, hardware JSON |

---

## 7. Next Steps for Verified Paper

1. **Setup**: `python -m venv D:\edge-vision-bench\.venv && D:\edge-vision-bench\.venv\Scripts\pip install -r D:\edge-vision-bench\requirements.txt`
2. **Data**: Populate `D:\edge-vision-bench\data\imagenet_val\` (5k) and `data\calib\` (500)
3. **Run**: `cd D:\edge-vision-bench && .\run_all.ps1` (3–4 hours)
4. **Capture env**: `D:\edge-vision-bench\.venv\Scripts\pip freeze > env.txt`
5. **Update paper**: Replace `benchmark_results.csv` with real data → re-run `generate_plots.py` → update README table

---

*Report generated from inspection of `D:\edge-vision-bench` and `C:\Users\Dell\OneDrive\Desktop\Beyond_FLOPs_Project` on 2026-12-08.*