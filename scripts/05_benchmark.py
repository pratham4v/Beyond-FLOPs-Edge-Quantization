#!/usr/bin/env python
"""Benchmark a single (model, precision, runtime) combo. Appends to CSV."""
import argparse
import gc
import sys
import os
from pathlib import Path

import torch
import onnxruntime as ort
import timm
import yaml

# Add scripts to path for utils
sys.path.insert(0, str(Path(__file__).parent))
from utils.data import get_dataloaders, get_calib_dataloader, verify_data_structure
from utils.metrics import measure_latency, measure_latency_ort, evaluate_accuracy, evaluate_accuracy_ort
from utils.memory import measure_memory, measure_memory_ort, get_model_size_mb, get_onnx_model_size_mb
from utils.logging import setup_logger, append_csv, create_result_row, log_error

def load_config(config_path: str) -> dict:
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def load_pytorch_model(model_name: str, precision: str, calib_loader=None):
    """Load PyTorch model, apply INT8 PTQ if requested."""
    model = timm.create_model(model_name, pretrained=True)
    model.eval()

    if precision == 'int8':
        # Static PTQ using FX graph mode
        import torch.ao.quantization.quantize_fx as quantize_fx
        from torch.ao.quantization import QConfigMapping

        # Prepare for quantization
        qconfig_mapping = QConfigMapping().set_global(torch.ao.quantization.get_default_qconfig('x86'))
        example_inputs = next(iter(calib_loader))[0] if calib_loader else torch.randn(1, 3, 224, 224)

        model_prepared = quantize_fx.prepare_fx(model, qconfig_mapping, example_inputs)

        # Calibrate
        print(f"  Calibrating {model_name} INT8...")
        with torch.no_grad():
            for i, (inputs, _) in enumerate(calib_loader):
                if i >= 100:  # Limit calibration batches
                    break
                model_prepared(inputs)

        # Convert to quantized
        model = quantize_fx.convert_fx(model_prepared)

    return model

def load_onnx_session(onnx_path: str, num_threads: int = 2):
    """Load ONNX Runtime session with CPU EP."""
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = num_threads
    sess_opts.inter_op_num_threads = 1
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    providers = ['CPUExecutionProvider']
    return ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=providers)

def benchmark_pytorch(model, val_loader, warmup: int, timed: int, device: str, logger):
    """Run full PyTorch benchmark: latency, memory, accuracy."""
    latencies = measure_latency(model, val_loader, warmup, timed, device, progress=True)
    peak_rss = measure_memory(model, val_loader, device, warmup_runs=5, timed_runs=min(20, timed))
    top1 = evaluate_accuracy(model, val_loader, device, progress=True)
    model_size = get_model_size_mb(model)
    return latencies, peak_rss, top1, model_size

def benchmark_ort(session, val_loader, warmup: int, timed: int, logger):
    """Run full ONNX Runtime benchmark: latency, memory, accuracy."""
    latencies = measure_latency_ort(session, val_loader, warmup, timed, progress=True)
    peak_rss = measure_memory_ort(session, val_loader, warmup_runs=5, timed_runs=min(20, timed))
    top1 = evaluate_accuracy_ort(session, val_loader, progress=True)
    return latencies, peak_rss, top1

def run_benchmark(model_name: str, precision: str, runtime: str, config: dict, args):
    """Run benchmark for one combination."""
    logger = setup_logger(f"bench_{model_name}_{precision}_{runtime}")
    logger.info(f"Starting: {model_name} | {precision} | {runtime}")

    backbone_cfg = next((b for b in config['backbones'] if b['name'] == model_name), None)
    if not backbone_cfg:
        logger.error(f"Model {model_name} not found in config")
        return None

    timm_name = backbone_cfg['timm_name']
    supported = backbone_cfg['supported_precisions']

    if precision not in supported:
        msg = f"Precision {precision} not supported for {model_name}"
        logger.warning(msg)
        row = create_result_row(model_name, precision, runtime, 'fx' if runtime == 'pytorch' else 'ort',
                               {}, 0, 0, 0, status='UNSUPPORTED', notes=msg)
        append_csv(args.output_csv, row)
        return row

    # Load data
    val_loader, calib_loader = get_dataloaders(
        args.val_dir, args.calib_dir,
        batch_size=1, num_workers=0,
        input_size=config['benchmark']['input_size'],
        val_subset_ratio=config['data']['val_subset_ratio']
    )

    try:
        if runtime == 'pytorch':
            model = load_pytorch_model(timm_name, precision, calib_loader if precision != 'fp32' else None)
            latencies, peak_rss, top1, model_size = benchmark_pytorch(
                model, val_loader, args.warmup, args.timed, 'cpu', logger)
            backend = 'fx'

        else:  # onnxruntime
            onnx_path = Path(args.models_dir) / f"{model_name}_{precision}.onnx"
            if not onnx_path.exists():
                raise FileNotFoundError(f"ONNX model not found: {onnx_path}")
            session = load_onnx_session(onnx_path, args.num_threads)
            latencies, peak_rss, top1 = benchmark_ort(session, val_loader, args.warmup, args.timed, logger)
            model_size = get_onnx_model_size_mb(onnx_path)
            backend = 'ort'

        # Create result row
        row = create_result_row(
            model_name, precision, runtime, backend,
            latencies, model_size, peak_rss, top1,
            status='SUCCESS', notes=''
        )
        append_csv(args.output_csv, row)
        logger.info(f"Completed: {row['latency_ms_median']:.2f} ms | {row['top1_acc']:.2f}% | {row['peak_rss_mb']:.1f} MB")
        return row

    except Exception as e:
        logger.error(f"Failed: {e}")
        log_error(args.error_log, model_name, precision, runtime, e)
        row = create_result_row(model_name, precision, runtime,
                               'fx' if runtime == 'pytorch' else 'ort',
                               {}, 0, 0, 0, status='ERROR', notes=f"{type(e).__name__}: {e}")
        append_csv(args.output_csv, row)
        return row
    finally:
        gc.collect()
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

def main():
    parser = argparse.ArgumentParser(description="Run benchmark for one model/precision/runtime")
    parser.add_argument('--config', default='configs/backbones.yaml', help='Config file')
    parser.add_argument('--model', required=True, help='Model name (e.g., resnet18)')
    parser.add_argument('--precision', required=True, choices=['fp32', 'int8', 'int4'],
                        help='Precision')
    parser.add_argument('--runtime', required=True, choices=['pytorch', 'onnxruntime'],
                        help='Runtime')
    parser.add_argument('--val-dir', default='data/imagenet_val', help='Validation data dir')
    parser.add_argument('--calib-dir', default='data/calib', help='Calibration data dir')
    parser.add_argument('--models-dir', default='models', help='ONNX models dir')
    parser.add_argument('--output-csv', default='results/raw/benchmark_results.csv', help='Output CSV')
    parser.add_argument('--error-log', default='results/raw/errors.log', help='Error log')
    parser.add_argument('--warmup', type=int, default=10, help='Warmup runs')
    parser.add_argument('--timed', type=int, default=50, help='Timed runs')
    parser.add_argument('--num-threads', type=int, default=2, help='CPU threads')
    args = parser.parse_args()

    # Verify data exists
    if not verify_data_structure(args.val_dir, args.calib_dir):
        print("[red]Data verification failed. Check data directories.[/red]")
        return 1

    config = load_config(args.config)
    run_benchmark(args.model, args.precision, args.runtime, config, args)
    return 0

if __name__ == '__main__':
    exit(main())
