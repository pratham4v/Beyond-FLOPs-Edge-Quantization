# Missing Items Checklist — Beyond FLOPs Paper Completion

## 🔴 Critical (Must Have for Verified Results Paper)

### Environment Setup
- [ ] Create virtual environment: `python -m venv D:\edge-vision-bench\.venv`
- [ ] Install packages: `D:\edge-vision-bench\.venv\Scripts\pip install -r D:\edge-vision-bench\requirements.txt`
- [ ] Capture exact versions: `D:\edge-vision-bench\.venv\Scripts\pip freeze > env.txt`

### Data Preparation
- [ ] Download ImageNet validation set (50k images)
- [ ] Create 5k subset (10 images/class, seed=42) → `D:\edge-vision-bench\data\imagenet_val\`
- [ ] Create 500 calibration images (10 images/class) → `D:\edge-vision-bench\data\calib\`
- [ ] Verify class folder structure matches ImageFolder format

### Benchmark Execution
- [ ] Run full pipeline: `cd D:\edge-vision-bench && .\run_all.ps1` (3–4 hours)
- [ ] Verify all 15 combos complete with SUCCESS status
- [ ] Check `results/raw/errors.log` for any failures
- [ ] Capture `pip freeze > env.txt` after run

### Post-Run
- [ ] Run chart generator: `python raw\generate_plots.py --csv raw\benchmark_results.csv --out-dir charts\`
- [ ] Verify 4 charts generated in `charts/`
- [ ] Update README.md table with actual measured values
- [ ] Update CV bullets if any numbers shift significantly

## 🟡 Important (Reproducibility & Rigor)

### Environment Capture
- [ ] Capture CPU ISA: `python -c "import cpuinfo; print(cpuinfo.get_cpu_info())"` or similar
- [ ] Capture torch/ORT versions: `python -c "import torch, onnxruntime; print(torch.__version__, onnxruntime.__version__)"`
- [ ] Save `hardware.json` with CPU, RAM, OS, ISA
- [ ] Save `conda-lock.yml` or `requirements-lock.txt` for exact reproducibility

### Extended Validation
- [ ] Run 3× repeated runs (different seeds) for variance reporting
- [ ] Report latency as mean ± std (not just median)
- [ ] Test cold vs warm boot variance
- [ ] Document thermal throttling mitigation (cool-down periods)

### Quantization Validation
- [ ] Verify INT8 accuracy drop per model matches expectations (0.5–1.3%)
- [ ] Compare PyTorch FX vs ORT INT8 outputs (cosine similarity)
- [ ] Document calibration sensitivity (try 200 vs 500 vs 1000 calib images)

## 🟢 Nice to Have (Extended Paper)

### Additional Experiments
- [ ] Batch size sweep (1, 4, 8, 16) for throughput curves
- [ ] Resolution sweep (224, 192, 160) for accuracy vs speed
- [ ] QAT for MobileViT-S (attention quantization issues)
- [ ] `torch.compile` mode comparison (inductor vs eager)
- [ ] INT4 via torchao (software emulation) with accuracy measurement
- [ ] Multi-threaded inference (inter_op_threads > 1)

### Documentation
- [ ] Write methods section from METHODOLOGY.md
- [ ] Create supplementary materials (full pivot tables)
- [ ] Prepare reproducibility README with exact commands
- [ ] Archive raw CSV + environment + charts as supplementary data

---

## Quick Reference: File Locations

| Item | Primary Location | Backup Location |
|------|------------------|-----------------|
| Benchmark CSV | `D:\edge-vision-bench\results\raw\benchmark_results.csv` | `C:\Users\Dell\OneDrive\Desktop\Beyond_FLOPs_Project\raw\` |
| Requirements | `D:\edge-vision-bench\requirements.txt` | `C:\Users\Dell\OneDrive\Desktop\Beyond_FLOPs_Project\raw\` |
| Pipeline Scripts | `D:\edge-vision-bench\scripts\` | — |
| Chart Generator | `C:\Users\Dell\OneDrive\Desktop\Beyond_FLOPs_Project\raw\generate_plots.py` | — |
| Charts Output | `D:\edge-vision-bench\results\plots\` | `C:\Users\Dell\OneDrive\Desktop\Beyond_FLOPs_Project\charts\` |
| README | `C:\Users\Dell\OneDrive\Desktop\Beyond_FLOPs_Project\README.md` | `D:\edge-vision-bench\README.md` |
| Methodology | `C:\Users\Dell\OneDrive\Desktop\Beyond_FLOPs_Project\METHODOLOGY.md` | — |
| CV Bullets | `C:\Users\Dell\OneDrive\Desktop\Beyond_FLOPs_Project\cv\` | — |
| Inspection Report | `C:\Users\Dell\OneDrive\Desktop\Beyond_FLOPs_Project\paper_assets\INSPECTION_REPORT.md` | — |
| Hardware JSON | `C:\Users\Dell\OneDrive\Desktop\Beyond_FLOPs_Project\paper_assets\hardware_environment.json` | — |

---

## Quick Commands Reference

```powershell
# 1. Setup
cd D:\edge-vision-bench
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Run (after data prep)
.\run_all.ps1

# 3. Charts
python raw\generate_plots.py --csv raw\benchmark_results.csv --out-dir charts\

# 4. Capture env
pip freeze > env.txt
python -c "import torch, onnxruntime; print('torch:', torch.__version__); print('ort:', onnxruntime.__version__); print('cuda:', torch.version.cuda)"
```

---

*Checklist generated from inspection on 2026-12-08*