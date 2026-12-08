"""Latency and accuracy measurement utilities."""
import time
import statistics
from typing import Dict, List, Tuple, Any
import torch
import numpy as np
from tqdm import tqdm
from rich.console import Console

console = Console()

def measure_latency(
    model: torch.nn.Module,
    dataloader,
    warmup_runs: int,
    timed_runs: int,
    device: str = "cpu",
    progress: bool = True,
) -> Dict[str, float]:
    """
    Measure inference latency for a PyTorch model.

    Args:
        model: PyTorch model in eval mode
        dataloader: DataLoader with batch_size=1
        warmup_runs: Number of warmup iterations (discarded)
        timed_runs: Number of timed iterations
        device: Device to run on
        progress: Show progress bar

    Returns:
        Dict with median, mean, p95, p99, min, max latency in ms
    """
    model.eval()
    model.to(device)

    latencies = []
    iterator = dataloader

    if progress:
        iterator = tqdm(dataloader, total=min(warmup_runs + timed_runs, len(dataloader)),
                       desc="Latency", leave=False, ncols=80)

    with torch.no_grad():
        run_count = 0
        for batch_idx, (inputs, _) in enumerate(iterator):
            if run_count >= warmup_runs + timed_runs:
                break

            inputs = inputs.to(device, non_blocking=True)

            # Synchronize for accurate timing
            if device == "cuda":
                torch.cuda.synchronize()

            start = time.perf_counter()
            _ = model(inputs)
            if device == "cuda":
                torch.cuda.synchronize()
            end = time.perf_counter()

            latency_ms = (end - start) * 1000

            if run_count >= warmup_runs:
                latencies.append(latency_ms)

            run_count += 1

    if not latencies:
        console.print("[yellow]Warning: No timed runs completed[/yellow]")
        return {"median": 0, "mean": 0, "p95": 0, "p99": 0, "min": 0, "max": 0, "count": 0}

    latencies.sort()
    n = len(latencies)

    return {
        "median": statistics.median(latencies),
        "mean": statistics.mean(latencies),
        "p95": latencies[int(n * 0.95)] if n > 1 else latencies[0],
        "p99": latencies[int(n * 0.99)] if n > 1 else latencies[0],
        "min": latencies[0],
        "max": latencies[-1],
        "std": statistics.stdev(latencies) if n > 1 else 0,
        "count": n,
    }


def measure_latency_ort(
    session,
    dataloader,
    warmup_runs: int,
    timed_runs: int,
    progress: bool = True,
) -> Dict[str, float]:
    """
    Measure inference latency for ONNX Runtime session.

    Args:
        session: onnxruntime.InferenceSession
        dataloader: DataLoader with batch_size=1
        warmup_runs: Number of warmup iterations
        timed_runs: Number of timed iterations
        progress: Show progress bar

    Returns:
        Dict with latency statistics in ms
    """
    latencies = []
    input_name = session.get_inputs()[0].name

    iterator = dataloader
    if progress:
        iterator = tqdm(dataloader, total=min(warmup_runs + timed_runs, len(dataloader)),
                       desc="Latency (ORT)", leave=False, ncols=80)

    run_count = 0
    for batch_idx, (inputs, _) in enumerate(iterator):
        if run_count >= warmup_runs + timed_runs:
            break

        # Convert to numpy
        input_numpy = inputs.numpy()

        start = time.perf_counter()
        _ = session.run(None, {input_name: input_numpy})
        end = time.perf_counter()

        latency_ms = (end - start) * 1000

        if run_count >= warmup_runs:
            latencies.append(latency_ms)

        run_count += 1

    if not latencies:
        return {"median": 0, "mean": 0, "p95": 0, "p99": 0, "min": 0, "max": 0, "count": 0}

    latencies.sort()
    n = len(latencies)

    return {
        "median": statistics.median(latencies),
        "mean": statistics.mean(latencies),
        "p95": latencies[int(n * 0.95)] if n > 1 else latencies[0],
        "p99": latencies[int(n * 0.99)] if n > 1 else latencies[0],
        "min": latencies[0],
        "max": latencies[-1],
        "std": statistics.stdev(latencies) if n > 1 else 0,
        "count": n,
    }


def evaluate_accuracy(
    model: torch.nn.Module,
    dataloader,
    device: str = "cpu",
    top_k: int = 1,
    progress: bool = True,
) -> float:
    """
    Evaluate top-k accuracy for PyTorch model.

    Args:
        model: PyTorch model in eval mode
        dataloader: DataLoader
        device: Device to run on
        top_k: Top-k accuracy (1 or 5)
        progress: Show progress bar

    Returns:
        Top-k accuracy as percentage (0-100)
    """
    model.eval()
    model.to(device)

    correct = 0
    total = 0

    iterator = dataloader
    if progress:
        iterator = tqdm(dataloader, desc="Accuracy", leave=False, ncols=80)

    with torch.no_grad():
        for inputs, targets in iterator:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            outputs = model(inputs)

            if top_k == 1:
                _, predicted = outputs.max(1)
                correct += (predicted == targets).sum().item()
            else:
                _, predicted = outputs.topk(top_k, 1, True, True)
                correct += predicted.eq(targets.view(-1, 1).expand_as(predicted)).sum().item()

            total += targets.size(0)

    accuracy = 100.0 * correct / total if total > 0 else 0.0
    return accuracy


def evaluate_accuracy_ort(
    session,
    dataloader,
    top_k: int = 1,
    progress: bool = True,
) -> float:
    """
    Evaluate top-k accuracy for ONNX Runtime session.

    Args:
        session: onnxruntime.InferenceSession
        dataloader: DataLoader
        top_k: Top-k accuracy
        progress: Show progress bar

    Returns:
        Top-k accuracy as percentage (0-100)
    """
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    correct = 0
    total = 0

    iterator = dataloader
    if progress:
        iterator = tqdm(dataloader, desc="Accuracy (ORT)", leave=False, ncols=80)

    for inputs, targets in iterator:
        input_numpy = inputs.numpy()
        targets_numpy = targets.numpy()

        outputs = session.run([output_name], {input_name: input_numpy})[0]

        if top_k == 1:
            predicted = np.argmax(outputs, axis=1)
            correct += (predicted == targets_numpy).sum()
        else:
            # Top-k
            topk_indices = np.argsort(outputs, axis=1)[:, -top_k:]
            for i, t in enumerate(targets_numpy):
                if t in topk_indices[i]:
                    correct += 1

        total += len(targets_numpy)

    accuracy = 100.0 * correct / total if total > 0 else 0.0
    return accuracy