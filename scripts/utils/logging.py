"""Logging utilities for benchmark runs."""
import csv
import os
import logging
from pathlib import Path
from typing import Dict, Any, List
from datetime import datetime
from rich.console import Console
from rich.logging import RichHandler

console = Console()

# CSV fieldnames for benchmark results
CSV_FIELDNAMES = [
    "timestamp",
    "model",
    "precision",
    "runtime",
    "backend",
    "latency_ms_median",
    "latency_ms_mean",
    "latency_ms_p95",
    "latency_ms_p99",
    "latency_ms_min",
    "latency_ms_max",
    "latency_ms_std",
    "latency_count",
    "model_size_mb",
    "peak_rss_mb",
    "top1_acc",
    "status",
    "notes",
]

def setup_logger(name: str, level: str = "INFO", log_file: str = None) -> logging.Logger:
    """
    Set up a logger with rich console output and optional file output.

    Args:
        name: Logger name
        level: Logging level
        log_file: Optional log file path

    Returns:
        Configured logger
    """
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper()))

    # Clear existing handlers
    logger.handlers.clear()

    # Console handler with rich formatting
    console_handler = RichHandler(console=console, rich_tracebacks=True, markup=True)
    console_handler.setLevel(getattr(logging, level.upper()))
    console_format = logging.Formatter("%(message)s")
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)

    # File handler if specified
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path)
        file_handler.setLevel(logging.DEBUG)
        file_format = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        file_handler.setFormatter(file_format)
        logger.addHandler(file_handler)

    logger.propagate = False
    return logger


def append_csv(csv_path: str, row: Dict[str, Any]) -> None:
    """
    Append a row to CSV file atomically (write to temp, then rename).

    Args:
        csv_path: Path to CSV file
        row: Dictionary with CSV_FIELDNAMES keys
    """
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    # Add timestamp if not present
    if "timestamp" not in row:
        row["timestamp"] = datetime.now().isoformat()

    # Ensure all fields present
    for field in CSV_FIELDNAMES:
        if field not in row:
            row[field] = ""

    file_exists = csv_path.exists()
    temp_path = csv_path.with_suffix(".tmp")

    try:
        with open(temp_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)

        # Atomic rename
        temp_path.replace(csv_path)
    except Exception as e:
        console.print(f"[red]Failed to write CSV: {e}[/red]")
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)


def read_csv(csv_path: str) -> List[Dict[str, Any]]:
    """Read all rows from benchmark CSV."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        return []

    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def log_error(error_log: str, model: str, precision: str, runtime: str, error: Exception, context: str = "") -> None:
    """Log error to error log file."""
    Path(error_log).parent.mkdir(parents=True, exist_ok=True)
    with open(error_log, "a", encoding="utf-8") as f:
        f.write(f"{datetime.now().isoformat()} | {model} | {precision} | {runtime} | {type(error).__name__}: {error} | {context}\n")


def create_result_row(
    model: str,
    precision: str,
    runtime: str,
    backend: str,
    latency_stats: Dict[str, float],
    model_size_mb: float,
    peak_rss_mb: float,
    top1_acc: float,
    status: str = "SUCCESS",
    notes: str = "",
) -> Dict[str, Any]:
    """Create a standardized result row for CSV."""
    return {
        "model": model,
        "precision": precision,
        "runtime": runtime,
        "backend": backend,
        "latency_ms_median": round(latency_stats.get("median", 0), 2),
        "latency_ms_mean": round(latency_stats.get("mean", 0), 2),
        "latency_ms_p95": round(latency_stats.get("p95", 0), 2),
        "latency_ms_p99": round(latency_stats.get("p99", 0), 2),
        "latency_ms_min": round(latency_stats.get("min", 0), 2),
        "latency_ms_max": round(latency_stats.get("max", 0), 2),
        "latency_ms_std": round(latency_stats.get("std", 0), 2),
        "latency_count": latency_stats.get("count", 0),
        "model_size_mb": round(model_size_mb, 2),
        "peak_rss_mb": round(peak_rss_mb, 1),
        "top1_acc": round(top1_acc, 2),
        "status": status,
        "notes": notes,
    }