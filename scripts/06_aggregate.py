#!/usr/bin/env python
"""Aggregate benchmark results: CSV -> summary tables + plots."""
import argparse
import pandas as pd
from pathlib import Path
from rich.console import Console
from rich.table import Table

from utils.plotting import generate_all_plots
from utils.logging import CSV_FIELDNAMES

console = Console()

def load_results(csv_path: str) -> pd.DataFrame:
    """Load and validate benchmark CSV."""
    df = pd.read_csv(csv_path)
    console.log(f"[cyan]Loaded {len(df)} rows from {csv_path}[/cyan]")
    return df

def generate_summary_tables(df: pd.DataFrame, output_dir: Path):
    """Generate markdown and CSV summary tables."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Filter successful runs
    success = df[df['status'] == 'SUCCESS'].copy()

    # Main summary table (all metrics)
    summary_cols = ['model', 'precision', 'runtime', 'latency_ms_median', 'latency_ms_p95',
                    'model_size_mb', 'peak_rss_mb', 'top1_acc']
    summary = success[summary_cols].round(2)

    # Save CSV
    summary.to_csv(output_dir / "summary_table.csv", index=False)
    console.log(f"[green]Saved: {output_dir / 'summary_table.csv'}[/green]")

    # Markdown table for README
    md_lines = ["| Model | Precision | Runtime | Latency (ms) | Size (MB) | Peak RSS (MB) | Top-1 (%) |",
                "|-------|-----------|---------|--------------|-----------|---------------|-----------|"]
    for _, row in summary.iterrows():
        md_lines.append(f"| {row['model']} | {row['precision']} | {row['runtime']} | "
                        f"{row['latency_ms_median']} | {row['model_size_mb']} | "
                        f"{row['peak_rss_mb']} | {row['top1_acc']} |")
    md_table = "\n".join(md_lines)

    (output_dir / "summary_table.md").write_text(md_table, encoding='utf-8')
    console.log(f"[green]Saved: {output_dir / 'summary_table.md'}[/green]")

    # Pivot table: latency by model/precision/runtime
    pivot_latency = success.pivot_table(
        index='model', columns=['precision', 'runtime'],
        values='latency_ms_median'
    ).round(2)
    pivot_latency.to_csv(output_dir / "pivot_latency.csv")
    console.log(f"[green]Saved: {output_dir / 'pivot_latency.csv'}[/green]")

    # Pivot table: Top-1 by model/precision/runtime
    pivot_acc = success.pivot_table(
        index='model', columns=['precision', 'runtime'],
        values='top1_acc'
    ).round(2)
    pivot_acc.to_csv(output_dir / "pivot_accuracy.csv")
    console.log(f"[green]Saved: {output_dir / 'pivot_accuracy.csv'}[/green]")

    # Pivot table: Model size by model/precision/runtime
    pivot_size = success.pivot_table(
        index='model', columns=['precision', 'runtime'],
        values='model_size_mb'
    ).round(2)
    pivot_size.to_csv(output_dir / "pivot_size.csv")
    console.log(f"[green]Saved: {output_dir / 'pivot_size.csv'}[/green]")

    # Pivot table: Peak RSS by model/precision/runtime
    pivot_rss = success.pivot_table(
        index='model', columns=['precision', 'runtime'],
        values='peak_rss_mb'
    ).round(1)
    pivot_rss.to_csv(output_dir / "pivot_rss.csv")
    console.log(f"[green]Saved: {output_dir / 'pivot_rss.csv'}[/green]")

    # Unsupported/Error summary
    failed = df[df['status'] != 'SUCCESS']
    if len(failed) > 0:
        failed.to_csv(output_dir / "failed_runs.csv", index=False)
        console.log(f"[yellow]Saved failed runs: {output_dir / 'failed_runs.csv'}[/yellow]")

    return md_table

def print_key_findings(df: pd.DataFrame):
    """Print key findings to console."""
    success = df[df['status'] == 'SUCCESS'].copy()

    console.print("\n[bold]=== Key Findings ===[/bold]")

    # Fastest overall
    fastest = success.loc[success['latency_ms_median'].idxmin()]
    console.print(f"[green]Fastest:[/green] {fastest['model']} {fastest['precision']} {fastest['runtime']} "
                  f"= {fastest['latency_ms_median']} ms")

    # Best accuracy
    best_acc = success.loc[success['top1_acc'].idxmax()]
    console.print(f"[green]Highest Top-1:[/green] {best_acc['model']} {best_acc['precision']} {best_acc['runtime']} "
                  f"= {best_acc['top1_acc']}%")

    # Best accuracy/speed tradeoff (Pareto-ish)
    # Simple score: accuracy / latency
    success['acc_per_ms'] = success['top1_acc'] / success['latency_ms_median']
    best_trade = success.loc[success['acc_per_ms'].idxmax()]
    console.print(f"[green]Best accuracy/ms:[/green] {best_trade['model']} {best_trade['precision']} {best_trade['runtime']} "
                  f"= {best_trade['top1_acc']}% / {best_trade['latency_ms_median']} ms")

    # Smallest model
    smallest = success.loc[success['model_size_mb'].idxmin()]
    console.print(f"[green]Smallest model:[/green] {smallest['model']} {smallest['precision']} {smallest['runtime']} "
                  f"= {smallest['model_size_mb']} MB")

    # Lowest memory
    lowest_mem = success.loc[success['peak_rss_mb'].idxmin()]
    console.print(f"[green]Lowest peak RSS:[/green] {lowest_mem['model']} {lowest_mem['precision']} {lowest_mem['runtime']} "
                  f"= {lowest_mem['peak_rss_mb']} MB")

    # INT8 speedup over FP32 (ORT)
    console.print("\n[bold]INT8 Speedup (ORT):[/bold]")
    for model in success['model'].unique():
        fp32 = success[(success['model'] == model) & (success['precision'] == 'FP32') & (success['runtime'] == 'ONNX Runtime')]
        int8 = success[(success['model'] == model) & (success['precision'] == 'INT8') & (success['runtime'] == 'ONNX Runtime')]
        if len(fp32) > 0 and len(int8) > 0:
            speedup = fp32.iloc[0]['latency_ms_median'] / int8.iloc[0]['latency_ms_median']
            acc_drop = fp32.iloc[0]['top1_acc'] - int8.iloc[0]['top1_acc']
            console.print(f"  {model}: {speedup:.2f}x faster, -{acc_drop:.2f}% Top-1")

def main():
    parser = argparse.ArgumentParser(description="Aggregate benchmark results")
    parser.add_argument('--csv', default='results/raw/benchmark_results.csv',
                        help='Path to raw benchmark CSV')
    parser.add_argument('--out-dir', default='results/summary',
                        help='Output directory for summary files')
    parser.add_argument('--plots-dir', default='results/plots',
                        help='Output directory for plots')
    args = parser.parse_args()

    csv_path = Path(args.csv)
    out_dir = Path(args.out_dir)
    plots_dir = Path(args.plots_dir)

    if not csv_path.exists():
        console.print(f"[red]CSV not found: {csv_path}[/red]")
        return 1

    df = load_results(csv_path)
    md_table = generate_summary_tables(df, out_dir)
    print_key_findings(df)
    generate_all_plots(str(csv_path), str(plots_dir))

    console.print(f"\n[bold green]Done![/bold green]")
    console.print(f"  Summary tables: {out_dir}")
    console.print(f"  Plots: {plots_dir}")

    return 0

if __name__ == '__main__':
    exit(main())
