#!/usr/bin/env python
"""Export all models to ONNX FP32 format."""
import argparse
import sys
from pathlib import Path

import torch
import timm
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from rich.console import Console

console = Console()

def load_config(config_path: str) -> dict:
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def export_model(timm_name: str, output_path: Path, input_size: int = 224):
    """Export a single model to ONNX."""
    console.log(f"[cyan]Exporting {timm_name} -> {output_path}[/cyan]")

    model = timm.create_model(timm_name, pretrained=True)
    model.eval()

    dummy_input = torch.randn(1, 3, input_size, input_size)

    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    )

    # Verify
    import onnx
    onnx_model = onnx.load(str(output_path))
    onnx.checker.check_model(onnx_model)
    console.log(f"[green]  OK: {output_path.stat().st_size / 1e6:.2f} MB[/green]")

def main():
    parser = argparse.ArgumentParser(description="Export models to ONNX FP32")
    parser.add_argument('--config', default='configs/backbones.yaml', help='Config file')
    parser.add_argument('--output', default='models', help='Output directory')
    parser.add_argument('--models', nargs='+', help='Specific models to export (default: all)')
    args = parser.parse_args()

    config = load_config(args.config)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    backbones = config['backbones']
    if args.models:
        backbones = [b for b in backbones if b['name'] in args.models]

    for backbone in backbones:
        name = backbone['name']
        timm_name = backbone['timm_name']
        input_size = config['benchmark']['input_size']
        output_path = output_dir / f"{name}_fp32.onnx"

        try:
            export_model(timm_name, output_path, input_size)
        except Exception as e:
            console.print(f"[red]Failed to export {name}: {e}[/red]")

    console.print("[bold green]Export complete![/bold green]")

if __name__ == '__main__':
    main()
