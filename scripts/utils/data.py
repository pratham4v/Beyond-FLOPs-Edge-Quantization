"""Data loading utilities for ImageNet validation and calibration sets."""
import os
import random
from pathlib import Path
from typing import Tuple, Optional, List

import torch
from torch.utils.data import DataLoader, Subset, Dataset
from torchvision import datasets, transforms as T
from torchvision.datasets.folder import default_loader
from rich.console import Console

console = Console()

# ImageNet normalization (standard)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

def get_transform(input_size: int = 224, interpolation=T.InterpolationMode.BICUBIC) -> T.Compose:
    """Standard ImageNet validation transform: Resize 256 -> CenterCrop 224 -> Normalize."""
    return T.Compose([
        T.Resize(int(input_size * 256 / 224), interpolation=interpolation),
        T.CenterCrop(input_size),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

def get_dataloaders(
    val_root: str,
    calib_root: str,
    batch_size: int = 1,
    num_workers: int = 0,
    input_size: int = 224,
    val_subset_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader]:
    """
    Create validation and calibration dataloaders.

    Args:
        val_root: Path to ImageNet validation directory (class subfolders)
        calib_root: Path to calibration images directory (class subfolders)
        batch_size: Batch size (must be 1 for edge benchmark)
        num_workers: DataLoader workers (0 for Windows compatibility)
        input_size: Input image size (224)
        val_subset_ratio: Fraction of validation set to use (0.1 = 5k images)
        seed: Random seed for reproducibility

    Returns:
        (val_loader, calib_loader) tuple
    """
    transform = get_transform(input_size)

    # Validation dataset
    val_dataset = datasets.ImageFolder(val_root, transform=transform)

    # Create subset for faster evaluation (deterministic)
    random.seed(seed)
    total_samples = len(val_dataset)
    subset_size = int(total_samples * val_subset_ratio)
    indices = list(range(total_samples))
    random.shuffle(indices)
    val_indices = sorted(indices[:subset_size])

    val_subset = Subset(val_dataset, val_indices)

    console.log(f"[cyan]Validation set: {total_samples} total -> {subset_size} samples (ratio={val_subset_ratio})[/cyan]")

    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
        drop_last=False,
    )

    # Calibration dataset (full set for quantization)
    calib_dataset = datasets.ImageFolder(calib_root, transform=transform)
    calib_loader = DataLoader(
        calib_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,
        drop_last=False,
    )

    console.log(f"[cyan]Calibration set: {len(calib_dataset)} samples[/cyan]")

    return val_loader, calib_loader

def get_calib_dataloader(
    calib_root: str,
    batch_size: int = 1,
    num_workers: int = 0,
    input_size: int = 224,
    max_samples: Optional[int] = None,
    seed: int = 42,
) -> DataLoader:
    """Get calibration dataloader with optional sample limit."""
    transform = get_transform(input_size)
    calib_dataset = datasets.ImageFolder(calib_root, transform=transform)

    if max_samples and max_samples < len(calib_dataset):
        random.seed(seed)
        indices = list(range(len(calib_dataset)))
        random.shuffle(indices)
        calib_dataset = Subset(calib_dataset, sorted(indices[:max_samples]))
        console.log(f"[cyan]Calibration subset: {max_samples} samples[/cyan]")

    return DataLoader(
        calib_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,
        drop_last=False,
    )

class ImageNetValDataset(Dataset):
    """ImageNet validation dataset with explicit class mapping."""

    def __init__(self, root: str, transform=None, class_to_idx: Optional[dict] = None):
        self.root = Path(root)
        self.transform = transform
        self.samples = []
        self.classes = []
        self.class_to_idx = class_to_idx or {}

        if not self.class_to_idx:
            # Auto-discover classes
            self.classes = sorted([d.name for d in self.root.iterdir() if d.is_dir()])
            self.class_to_idx = {cls: i for i, cls in enumerate(self.classes)}

        for class_name in self.classes:
            class_dir = self.root / class_name
            if not class_dir.exists():
                continue
            for img_path in class_dir.glob("*.JPEG"):
                self.samples.append((str(img_path), self.class_to_idx[class_name]))
            for img_path in class_dir.glob("*.jpg"):
                self.samples.append((str(img_path), self.class_to_idx[class_name]))
            for img_path in class_dir.glob("*.png"):
                self.samples.append((str(img_path), self.class_to_idx[class_name]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, target = self.samples[idx]
        img = default_loader(path)
        if self.transform:
            img = self.transform(img)
        return img, target


def verify_data_structure(val_root: str, calib_root: str) -> bool:
    """Verify that data directories have expected structure."""
    val_path = Path(val_root)
    calib_path = Path(calib_root)

    if not val_path.exists():
        console.print(f"[red]Validation directory not found: {val_root}[/red]")
        return False

    if not calib_path.exists():
        console.print(f"[red]Calibration directory not found: {calib_root}[/red]")
        return False

    val_classes = [d for d in val_path.iterdir() if d.is_dir()]
    calib_classes = [d for d in calib_path.iterdir() if d.is_dir()]

    console.log(f"[green]Validation classes: {len(val_classes)}[/green]")
    console.log(f"[green]Calibration classes: {len(calib_classes)}[/green]")

    if len(val_classes) == 0:
        console.print("[red]No class subdirectories found in validation set![/red]")
        return False

    # Check for images
    total_val_images = sum(len(list(c.glob("*.JPEG"))) + len(list(c.glob("*.jpg"))) + len(list(c.glob("*.png"))) for c in val_classes)
    total_calib_images = sum(len(list(c.glob("*.JPEG"))) + len(list(c.glob("*.jpg"))) + len(list(c.glob("*.png"))) for c in calib_classes)

    console.log(f"[green]Validation images: {total_val_images}[/green]")
    console.log(f"[green]Calibration images: {total_calib_images}[/green]")

    return total_val_images > 0 and total_calib_images > 0