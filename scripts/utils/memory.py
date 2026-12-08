"""Memory measurement utilities for peak RSS tracking."""
import os
import gc
import threading
import time
from typing import Dict, Any, Optional
import psutil
import torch
import numpy as np
from rich.console import Console

console = Console()

class MemoryTracker:
    """Track peak RSS memory usage during inference."""

    def __init__(self, interval_ms: int = 10):
        self.interval = interval_ms / 1000.0
        self.peak_rss = 0
        self._stop = False
        self._thread = None
        self._process = psutil.Process(os.getpid())

    def start(self):
        """Start memory tracking in background thread."""
        self.peak_rss = 0
        self._stop = False
        self._thread = threading.Thread(target=self._track, daemon=True)
        self._thread.start()

    def stop(self) -> float:
        """Stop tracking and return peak RSS in MB."""
        self._stop = True
        if self._thread:
            self._thread.join(timeout=1.0)
        return self.peak_rss

    def _track(self):
        while not self._stop:
            try:
                rss = self._process.memory_info().rss / (1024 * 1024)  # MB
                if rss > self.peak_rss:
                    self.peak_rss = rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                break
            time.sleep(self.interval)

def measure_memory(
    model: torch.nn.Module,
    dataloader,
    device: str = "cpu",
    warmup_runs: int = 5,
    timed_runs: int = 20,
    interval_ms: int = 10,
) -> float:
    """
    Measure peak RSS memory during PyTorch model inference.

    Args:
        model: PyTorch model
        dataloader: DataLoader with batch_size=1
        device: Device to run on
        warmup_runs: Warmup iterations before measurement
        timed_runs: Timed iterations to measure
        interval_ms: Sampling interval in ms

    Returns:
        Peak RSS in MB
    """
    gc.collect()
    torch.cuda.empty_cache() if device == "cuda" else None

    tracker = MemoryTracker(interval_ms)
    tracker.start()

    model.eval()
    model.to(device)

    run_count = 0
    with torch.no_grad():
        for inputs, _ in dataloader:
            if run_count >= warmup_runs + timed_runs:
                break

            inputs = inputs.to(device, non_blocking=True)
            _ = model(inputs)

            run_count += 1

    peak_rss = tracker.stop()
    console.log(f"[cyan]Peak RSS: {peak_rss:.1f} MB[/cyan]")
    return peak_rss


def measure_memory_ort(
    session,
    dataloader,
    warmup_runs: int = 5,
    timed_runs: int = 20,
    interval_ms: int = 10,
) -> float:
    """
    Measure peak RSS memory during ONNX Runtime inference.

    Args:
        session: onnxruntime.InferenceSession
        dataloader: DataLoader with batch_size=1
        warmup_runs: Warmup iterations
        timed_runs: Timed iterations
        interval_ms: Sampling interval

    Returns:
        Peak RSS in MB
    """
    gc.collect()

    tracker = MemoryTracker(interval_ms)
    tracker.start()

    input_name = session.get_inputs()[0].name

    run_count = 0
    for inputs, _ in dataloader:
        if run_count >= warmup_runs + timed_runs:
            break

        input_numpy = inputs.numpy()
        _ = session.run(None, {input_name: input_numpy})

        run_count += 1

    peak_rss = tracker.stop()
    console.log(f"[cyan]Peak RSS (ORT): {peak_rss:.1f} MB[/cyan]")
    return peak_rss


def get_model_size_mb(model: torch.nn.Module) -> float:
    """Calculate PyTorch model size in MB."""
    param_size = 0
    buffer_size = 0

    for param in model.parameters():
        param_size += param.nelement() * param.element_size()

    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()

    size_mb = (param_size + buffer_size) / (1024 * 1024)
    return size_mb


def get_onnx_model_size_mb(onnx_path: str) -> float:
    """Get ONNX model file size in MB."""
    return os.path.getsize(onnx_path) / (1024 * 1024)


def log_system_memory():
    """Log current system memory status."""
    mem = psutil.virtual_memory()
    console.log(f"[dim]System RAM: {mem.available / (1024**3):.2f} GB available / {mem.total / (1024**3):.2f} GB total ({mem.percent}% used)[/dim]")