#!/usr/bin/env python
"""Quantize ONNX models to INT8 using ONNX Runtime static quantization."""
import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import quantize_static, QuantType, QuantFormat
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from utils.data import get_calib_dataloader
from rich.console import Console

console = Console()

def load_config(config_path: str) -> dict:
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

class CalibrationDataReader(ort.quantization.CalibrationDataReader):
    """Data reader for ONNX Runtime static quantization calibration."""
    def __init__(self, calib_loader, input_name: str):
        self.calib_loader = calib_loader
        self.input_name = input_name
        self.data_iter = None
        self.enum_data = None

    def get_next(self):
        if self.enum_data is None:
            self.data_iter = iter(self.calib_loader)
            self.enum_data = []

        if len(self.enum_data) == 0:
            try:
                inputs, _ = next(self.data_iter)
                self.enum_data.append({self.input_name: inputs.numpy()})
            except StopIteration:
                return None

        return self.enum_data.pop(0)

    def rewind(self):
        self.data_iter = iter(self.calib_loader)
        self.enum_data = []

def quantize_onnx_model(fp32_path: Path, int8_path: Path, calib_loader, input_name: str = 'input'):
    """Quantize ONNX model to INT8 using static quantization."""
    console.log(f"[cyan]Quantizing {fp32_path.name} -> {int8_path.name} (ORT INT8)...[/cyan]")

    # Verify FP32 model exists
    if not fp32_path.exists():
        raise FileNotFoundError(f"FP32 model not found: {fp32_path}")

    # Create calibration data reader
    dr = CalibrationDataReader(calib_loader, input_name)

    # Quantize
    quantize_static(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        calibration_data_reader=dr,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        reduce_range=False,
        extra_options={
            'ActivationSymmetric': False,
            'WeightSymmetric': True,
        }
    )

    # Verify
    onnx_model = onnx.load(str(int8_path))
    onnx.checker.check_model(onnx_model)
    console.log(f"[green]  Saved: {int8_path} ({int8_path.stat().st_size / 1e6:.2f} MB)[/green]")

def main():
    parser = argparse.ArgumentParser(description="Quantize ONNX models to INT8 using ORT")
    parser.add_argument('--config', default='configs/backbones.yaml', help='Config file')
    parser.add_argument('--calib', default='data/calib', help='Calibration data dir')
    parser.add_argument('--models-dir', default='models', help='Models directory')
    parser.add_argument('--calib-batches', type=int, default=100, help='Calibration batches')
    parser.add_argument('--models', nargs='+', help='Specific models to quantize')
    args = parser.parse_args()

    config = load_config(args.config)
    models_dir = Path(args.models_dir)

    # Calibration loader
    calib_loader = get_calib_dataloader(
        args.calib, batch_size=1, num_workers=0,
        input_size=config['benchmark']['input_size'],
        max_samples=config['data']['calib_samples']
    )

    backbones = config['backbones']
    if args.models:
        backbones = [b for b in backbones if b['name'] in args.models]

    for backbone in backbones:
        name = backbone['name']
        supported = backbone['supported_precisions']

        if 'int8' not in supported:
            console.log(f"[yellow]Skipping {name}: INT8 not supported[/yellow]")
            continue

        fp32_path = models_dir / f"{name}_fp32.onnx"
        int8_path = models_dir / f"{name}_int8.onnx"

        try:
            quantize_onnx_model(fp32_path, int8_path, calib_loader)
        except Exception as e:
            console.print(f"[red]Failed to quantize {name}: {e}[/red]")

    console.print("[bold green]ONNX Runtime INT8 quantization complete![/bold green]")

if __name__ == '__main__':
    main()
