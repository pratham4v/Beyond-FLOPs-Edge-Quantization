#!/usr/bin/env python
"""Quantize PyTorch models to INT8 using FX graph mode PTQ."""
import argparse
import sys
from pathlib import Path

import torch
import timm
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from utils.data import get_calib_dataloader
from rich.console import Console

console = Console()

def load_config(config_path: str) -> dict:
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def quantize_model(timm_name: str, calib_loader, output_path: Path, num_calib_batches: int = 100):
    """Quantize model to INT8 using static PTQ."""
    console.log(f"[cyan]Quantizing {timm_name} to INT8 (PTQ)...[/cyan]")

    model = timm.create_model(timm_name, pretrained=True)
    model.eval()

    # FX graph mode quantization
    import torch.ao.quantization.quantize_fx as quantize_fx
    from torch.ao.quantization import QConfigMapping

    qconfig_mapping = QConfigMapping().set_global(torch.ao.quantization.get_default_qconfig('x86'))
    example_inputs = next(iter(calib_loader))[0]

    # Prepare
    model_prepared = quantize_fx.prepare_fx(model, qconfig_mapping, example_inputs)

    # Calibrate
    console.log(f"  Calibrating on {num_calib_batches} batches...")
    with torch.no_grad():
        for i, (inputs, _) in enumerate(calib_loader):
            if i >= num_calib_batches:
                break
            model_prepared(inputs)

    # Convert
    model_quantized = quantize_fx.convert_fx(model_prepared)

    # Save
    torch.save(model_quantized.state_dict(), output_path)
    console.log(f"[green]  Saved: {output_path} ({output_path.stat().st_size / 1e6:.2f} MB)[/green]")

    return model_quantized

def main():
    parser = argparse.ArgumentParser(description="Quantize PyTorch models to INT8 PTQ")
    parser.add_argument('--config', default='configs/backbones.yaml', help='Config file')
    parser.add_argument('--calib', default='data/calib', help='Calibration data dir')
    parser.add_argument('--output', default='models', help='Output directory')
    parser.add_argument('--calib-batches', type=int, default=100, help='Calibration batches per model')
    parser.add_argument('--models', nargs='+', help='Specific models to quantize')
    args = parser.parse_args()

    config = load_config(args.config)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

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
        timm_name = backbone['timm_name']
        supported = backbone['supported_precisions']

        if 'int8' not in supported:
            console.log(f"[yellow]Skipping {name}: INT8 not supported[/yellow]")
            continue

        output_path = output_dir / f"{name}_int8.pth"

        try:
            quantize_model(timm_name, calib_loader, output_path, args.calib_batches)
        except Exception as e:
            console.print(f"[red]Failed to quantize {name}: {e}[/red]")

    console.print("[bold green]PyTorch INT8 quantization complete![/bold green]")

if __name__ == '__main__':
    main()
