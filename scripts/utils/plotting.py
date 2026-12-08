"""Plotting utilities for benchmark results visualization."""
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Optional
from rich.console import Console

console = Console()

# Style configuration
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("colorblind")

# Color mapping for runtimes
RUNTIME_COLORS = {
    'PyTorch': '#2C5F8A',
    'ONNX Runtime': '#E07A5F',
}
PRECISION_MARKERS = {
    'FP32': 'o',
    'INT8': 's',
    'INT4': '^',
}

def plot_latency_vs_accuracy(csv_path: str, output_path: str, title: str = None):
    """Scatter plot: Latency (ms) vs Top-1 Accuracy (%)."""
    df = pd.read_csv(csv_path)
    df = df[df['status'] == 'SUCCESS'].copy()

    fig, ax = plt.subplots(figsize=(10, 7))

    for (model, precision, runtime), group in df.groupby(['model', 'precision', 'runtime']):
        row = group.iloc[0]
        color = RUNTIME_COLORS.get(runtime, '#333333')
        marker = PRECISION_MARKERS.get(precision, 'o')
        label = f"{model} | {precision} | {runtime}"

        ax.scatter(row['latency_ms_median'], row['top1_acc'],
                   c=color, marker=marker, s=120, alpha=0.85,
                   edgecolors='white', linewidth=0.8, label=label, zorder=3)

        # Annotate model name
        ax.annotate(model, (row['latency_ms_median'], row['top1_acc']),
                    xytext=(5, 5), textcoords='offset points',
                    fontsize=8, alpha=0.8)

    ax.set_xlabel('Latency (ms, median of 50 runs)', fontsize=11)
    ax.set_ylabel('Top-1 Accuracy (%)', fontsize=11)
    ax.set_title(title or 'Latency vs Top-1 Accuracy (Batch Size = 1)', fontsize=13, fontweight='bold')

    # Log scale for latency if range is large
    if df['latency_ms_median'].max() / df['latency_ms_median'].min() > 10:
        ax.set_xscale('log')
        ax.set_xlabel('Latency (ms, log scale)', fontsize=11)

    # Legend outside
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(),
              loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=8)

    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    console.log(f"[green]Saved: {output_path}[/green]")


def plot_memory_vs_latency(csv_path: str, output_path: str, title: str = None):
    """Scatter plot: Peak RSS (MB) vs Latency (ms)."""
    df = pd.read_csv(csv_path)
    df = df[df['status'] == 'SUCCESS'].copy()

    fig, ax = plt.subplots(figsize=(10, 7))

    for (model, precision, runtime), group in df.groupby(['model', 'precision', 'runtime']):
        row = group.iloc[0]
        color = RUNTIME_COLORS.get(runtime, '#333333')
        marker = PRECISION_MARKERS.get(precision, 'o')
        label = f"{model} | {precision} | {runtime}"

        ax.scatter(row['peak_rss_mb'], row['latency_ms_median'],
                   c=color, marker=marker, s=120, alpha=0.85,
                   edgecolors='white', linewidth=0.8, label=label, zorder=3)

        ax.annotate(model, (row['peak_rss_mb'], row['latency_ms_median']),
                    xytext=(5, 5), textcoords='offset points',
                    fontsize=8, alpha=0.8)

    ax.set_xlabel('Peak RSS (MB)', fontsize=11)
    ax.set_ylabel('Latency (ms, median)', fontsize=11)
    ax.set_title(title or 'Peak Memory vs Latency (Batch Size = 1)', fontsize=13, fontweight='bold')

    if df['latency_ms_median'].max() / df['latency_ms_median'].min() > 10:
        ax.set_yscale('log')
        ax.set_ylabel('Latency (ms, log scale)', fontsize=11)

    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(),
              loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=8)

    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    console.log(f"[green]Saved: {output_path}[/green]")


def plot_precision_comparison(csv_path: str, output_path: str, title: str = None):
    """Grouped bar chart: Latency by model, precision, and runtime."""
    df = pd.read_csv(csv_path)
    df = df[df['status'] == 'SUCCESS'].copy()

    fig, ax = plt.subplots(figsize=(12, 6))

    models = ['ResNet-18', 'MobileNetV2', 'ShuffleNetV2', 'MobileViT-S', 'EfficientFormer-L1']
    precisions = ['FP32', 'INT8']
    runtimes = ['PyTorch', 'ONNX Runtime']

    x = range(len(models))
    width = 0.2

    for i, precision in enumerate(precisions):
        for j, runtime in enumerate(runtimes):
            offset = (i * 2 + j - 1.5) * width
            latencies = []
            for model in models:
                subset = df[(df['model'] == model) &
                           (df['precision'] == precision) &
                           (df['runtime'] == runtime)]
                if len(subset) > 0:
                    latencies.append(subset.iloc[0]['latency_ms_median'])
                else:
                    latencies.append(0)

            color = RUNTIME_COLORS[runtime]
            alpha = 1.0 if precision == 'FP32' else 0.6
            label = f"{precision} {runtime}"
            ax.bar([xi + offset for xi in x], latencies, width,
                   label=label, color=color, alpha=alpha, edgecolor='white', linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=10)
    ax.set_ylabel('Latency (ms, median)', fontsize=11)
    ax.set_title(title or 'Latency by Model, Precision, and Runtime', fontsize=13, fontweight='bold')
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, axis='y', alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    console.log(f"[green]Saved: {output_path}[/green]")


def plot_model_size_breakdown(csv_path: str, output_path: str, title: str = None):
    """Stacked bar: Model size and Peak RSS by model/precision."""
    df = pd.read_csv(csv_path)
    df = df[df['status'] == 'SUCCESS'].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    models = ['ResNet-18', 'MobileNetV2', 'ShuffleNetV2', 'MobileViT-S', 'EfficientFormer-L1']
    runtimes = ['PyTorch', 'ONNX Runtime']

    # Model size
    x = range(len(models))
    width = 0.35
    for i, runtime in enumerate(runtimes):
        offset = (i - 0.5) * width
        fp32_sizes = []
        int8_sizes = []
        for model in models:
            fp32 = df[(df['model'] == model) & (df['precision'] == 'FP32') & (df['runtime'] == runtime)]
            int8 = df[(df['model'] == model) & (df['precision'] == 'INT8') & (df['runtime'] == runtime)]
            fp32_sizes.append(fp32.iloc[0]['model_size_mb'] if len(fp32) > 0 else 0)
            int8_sizes.append(int8.iloc[0]['model_size_mb'] if len(int8) > 0 else 0)

        ax1.bar([xi + offset for xi in x], fp32_sizes, width,
                label=f'FP32 {runtime}', color=RUNTIME_COLORS[runtime], alpha=0.8)
        ax1.bar([xi + offset for xi in x], int8_sizes, width, bottom=fp32_sizes,
                label=f'INT8 {runtime}', color=RUNTIME_COLORS[runtime], alpha=0.4, hatch='//')

    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=9)
    ax1.set_ylabel('Model Size (MB)', fontsize=11)
    ax1.set_title('Model Size by Precision & Runtime')
    ax1.legend(fontsize=8)
    ax1.grid(True, axis='y', alpha=0.3)

    # Peak RSS
    for i, runtime in enumerate(runtimes):
        offset = (i - 0.5) * width
        fp32_rss = []
        int8_rss = []
        for model in models:
            fp32 = df[(df['model'] == model) & (df['precision'] == 'FP32') & (df['runtime'] == runtime)]
            int8 = df[(df['model'] == model) & (df['precision'] == 'INT8') & (df['runtime'] == runtime)]
            fp32_rss.append(fp32.iloc[0]['peak_rss_mb'] if len(fp32) > 0 else 0)
            int8_rss.append(int8.iloc[0]['peak_rss_mb'] if len(int8) > 0 else 0)

        ax2.bar([xi + offset for xi in x], fp32_rss, width,
                label=f'FP32 {runtime}', color=RUNTIME_COLORS[runtime], alpha=0.8)
        ax2.bar([xi + offset for xi in x], int8_rss, width, bottom=fp32_rss,
                label=f'INT8 {runtime}', color=RUNTIME_COLORS[runtime], alpha=0.4, hatch='//')

    ax2.set_xticks(x)
    ax2.set_xticklabels(models, fontsize=9)
    ax2.set_ylabel('Peak RSS (MB)', fontsize=11)
    ax2.set_title('Peak Memory by Precision & Runtime')
    ax2.legend(fontsize=8)
    ax2.grid(True, axis='y', alpha=0.3)

    fig.suptitle(title or 'Model Size & Peak Memory Breakdown', fontsize=13, fontweight='bold')
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    console.log(f"[green]Saved: {output_path}[/green]")


def generate_all_plots(csv_path: str, output_dir: str):
    """Generate all standard plots."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    plot_latency_vs_accuracy(csv_path, f"{output_dir}/latency_vs_accuracy.png")
    plot_memory_vs_latency(csv_path, f"{output_dir}/memory_vs_latency.png")
    plot_precision_comparison(csv_path, f"{output_dir}/precision_comparison.png")
    plot_model_size_breakdown(csv_path, f"{output_dir}/model_size_breakdown.png")

    console.log(f"[bold green]All plots saved to {output_dir}[/bold green]")