"""Datasets, the fixed train/validation split, and augmentation applied on the GPU."""

# AI use: Claude (Anthropic) has been used as sparring partner for code inspiration. See the AI appendix of the report.
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import datasets

SPLIT_SEED = 2026
VALIDATION_SIZE = {"cifar10": 5000, "fashion_mnist": 6000}
IN_CHANNELS = {"cifar10": 3, "fashion_mnist": 1}
# (scale range, shift range) for random intensity augmentation. "narrow" covers mild lighting
# changes; "wide" uses the paper's evaluation ranges, as in its "Aff." augmentation.
INTENSITY_RANGES = {"narrow": ((0.7, 1.3), (-0.3, 0.3)), "wide": ((0.0, 4.0), (-2.0, 2.0))}


def to_tensor(images):
    """uint8 images (N,H,W,C) or (N,H,W) -> float tensor (N,C,H,W) in [0, 1]."""
    x = torch.from_numpy(np.array(images)).float().div_(255)
    return x.unsqueeze(1) if x.ndim == 3 else x.permute(0, 3, 1, 2).contiguous()


def load(name, root):
    """Return train, validation and test sets as (images, labels) tensors."""
    source = {"cifar10": datasets.CIFAR10, "fashion_mnist": datasets.FashionMNIST}[name]
    train = source(root, train=True, download=True)
    test = source(root, train=False, download=True)
    x = to_tensor(train.data)
    y = torch.as_tensor(train.targets)
    # The split has its own seed, so every model in the study uses the same validation images.
    order = torch.randperm(len(x), generator=torch.Generator().manual_seed(SPLIT_SEED))
    val, tr = order[:VALIDATION_SIZE[name]], order[VALIDATION_SIZE[name]:]
    return {
        "train": (x[tr], y[tr]),
        "val": (x[val], y[val]),
        "test": (to_tensor(test.data), torch.as_tensor(test.targets)),
    }


def load_cifar10c(root, corruption, severity):
    """One corruption at one severity (1-5) from the published CIFAR-10-C files."""
    folder = Path(root) / "CIFAR-10-C"
    # Each file stacks the five severities in order, 10 000 test images each.
    rows = slice((severity - 1) * 10000, severity * 10000)
    images = np.load(folder / f"{corruption}.npy", mmap_mode="r")[rows]
    labels = np.load(folder / "labels.npy")[rows]
    return to_tensor(images), torch.as_tensor(labels, dtype=torch.long)


def random_crop_flip(x, pad=4):
    """Standard CIFAR augmentation: random 32x32 crop from a zero-padded image, random horizontal flip."""
    n, c, h, w = x.shape
    padded = F.pad(x, (pad, pad, pad, pad))
    top = torch.randint(0, 2 * pad + 1, (n,), device=x.device)
    left = torch.randint(0, 2 * pad + 1, (n,), device=x.device)
    # Index the whole batch at once on the GPU instead of cropping one image at a time.
    rows = (top[:, None] + torch.arange(h, device=x.device))[:, None, :, None]
    cols = (left[:, None] + torch.arange(w, device=x.device))[:, None, None, :]
    batch = torch.arange(n, device=x.device)[:, None, None, None]
    channel = torch.arange(c, device=x.device)[None, :, None, None]
    out = padded[batch, channel, rows, cols]
    flip = torch.rand(n, device=x.device) < 0.5
    out[flip] = out[flip].flip(3)
    return out


def random_intensity(x, scale, shift):
    """Random global contrast and brightness per image, x -> a*x + b, without clipping."""
    size = (x.shape[0], 1, 1, 1)
    a = torch.empty(size, device=x.device).uniform_(*scale)
    b = torch.empty(size, device=x.device).uniform_(*shift)
    return a * x + b
