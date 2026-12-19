"""Evaluate every trained model on every test condition, and check the invariance numerically.

Writes one row per (model, condition) to results/metrics_<dataset>.csv, and the float64
invariance check to results/invariance_<dataset>.csv.

Example:
    python evaluate.py --dataset cifar10 --data-root ../data
"""

# AI use: Claude (Anthropic) has been used as sparring partner for code inspiration. See the AI appendix of the report.
import argparse
import copy
import csv
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import corruptions
import data
import models
from train import configure_torch, predict

ECE_BINS = 15
# (scale, shift) settings of the paper's invariance check (Table 7)
INVARIANCE_SETTINGS = [(1, -2), (1, 0.5), (1, 2), (1, 10), (0.5, 0), (3, 0), (255, 0),
                       (10, -2), (0.1, 5), (3, 5)]
INVARIANCE_VARIANTS = ("standard", "seqsi", "seqsi_aug", "seqsi_shallow", "scale_only", "shift_only",
                       "seqsi_bn")


def expected_calibration_error(confidence, correct, bins=ECE_BINS):
    """Gap between accuracy and mean confidence in equal-width confidence bins, weighted by bin size."""
    edges = torch.linspace(0, 1, bins + 1)
    error = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        inside = (confidence > low) & (confidence <= high)
        if inside.any():
            gap = correct[inside].mean() - confidence[inside].mean()
            error += inside.float().mean().item() * abs(gap.item())
    return error


def metrics(logits, labels, clean_prediction):
    """Accuracy, agreement with the clean prediction, mean confidence, ECE and NLL for one condition."""
    confidence, prediction = logits.softmax(1).max(1)
    correct = (prediction == labels).float()
    return {
        "accuracy": correct.mean().item(),
        "agreement": (prediction == clean_prediction).float().mean().item(),
        "confidence": confidence.mean().item(),
        "ece": expected_calibration_error(confidence, correct),
        "nll": F.cross_entropy(logits, labels).item(),
    }


def load_models(dataset, runs, device):
    """Load every trained model for one dataset, keyed by (variant, seed)."""
    trained = {}
    for path in sorted(Path(runs, dataset).glob("*/seed*/model.pt")):
        variant, seed = path.parent.parent.name, int(path.parent.name.removeprefix("seed"))
        model = models.build(variant, data.IN_CHANNELS[dataset])
        model.load_state_dict(torch.load(path, map_location="cpu"))
        trained[(variant, seed)] = model.to(device).eval()
    return trained


def all_conditions(dataset, data_root):
    """Corruption conditions as (name, group, family, level, images, labels)."""
    splits = data.load(dataset, data_root)
    x, y = splits["test"]
    for name, group, family, level, transform in corruptions.conditions(dataset):
        yield name, group, family, level, transform(x, corruptions.generator(dataset, name)), y
    if dataset == "cifar10":
        for corruption in corruptions.CIFAR10C:
            for severity in range(1, 6):
                images, labels = data.load_cifar10c(data_root, corruption, severity)
                # CIFAR-10-C keeps the order of the test set, so agreement with clean predictions is defined
                assert torch.equal(labels, y), "CIFAR-10-C labels do not match the test set order"
                yield f"c10c_{corruption}_{severity}", "cifar10c", corruption, severity, images, labels


# AI-assisted (Claude): float64 invariance check.
@torch.no_grad()
def invariance_check(trained, x, batch_size=500):
    """Changed predictions and logit deviation from f(a*x + b) = a*f(x), in float64 on all test images."""
    rows = []
    for (variant, seed), model in trained.items():
        if variant not in INVARIANCE_VARIANTS:
            continue
        # A float64 copy, so rounding alone cannot change a prediction and the float32 model is left as it is.
        model64 = copy.deepcopy(model).double()
        device = next(model64.parameters()).device
        changed = {setting: 0 for setting in INVARIANCE_SETTINGS}
        deviation = {setting: 0.0 for setting in INVARIANCE_SETTINGS}
        for i in range(0, len(x), batch_size):
            batch = x[i:i + batch_size].to(device, torch.float64)
            clean = model64(batch)
            for scale, shift in INVARIANCE_SETTINGS:
                expected = scale * clean
                actual = model64(scale * batch + shift)
                changed[(scale, shift)] += (actual.argmax(1) != clean.argmax(1)).sum().item()
                relative = (actual - expected).abs().amax(1) / expected.abs().amax(1).clamp_min(1e-12)
                deviation[(scale, shift)] = max(deviation[(scale, shift)], relative.max().item())
        for scale, shift in INVARIANCE_SETTINGS:
            rows.append({"variant": variant, "seed": seed, "scale": scale, "shift": shift,
                         "changed_percent": 100 * changed[(scale, shift)] / len(x),
                         "max_relative_deviation": deviation[(scale, shift)]})
    return rows


def write_csv(path, rows):
    """Write a list of dictionaries to a CSV file, with the keys as the header."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    """Evaluate all trained models for one dataset under every test condition.

    Writes the metrics per model and condition, the results of the float64 invariance check,
    and the time each part took.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=data.IN_CHANNELS, required=True)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    configure_torch()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trained = load_models(args.dataset, args.runs, device)
    print(f"{args.dataset}: {len(trained)} trained models")
    start = time.time()

    rows, clean_prediction = [], {}
    for name, group, family, level, images, labels in all_conditions(args.dataset, args.data_root):
        for (variant, seed), model in trained.items():
            logits = predict(model, images)
            # "original" is the first condition, so the clean predictions exist before any corrupted one.
            if name == "original":
                clean_prediction[(variant, seed)] = logits.argmax(1)
            rows.append({"dataset": args.dataset, "variant": variant, "seed": seed, "condition": name,
                         "group": group, "family": family, "level": level,
                         **metrics(logits, labels, clean_prediction[(variant, seed)])})
        print(f"  {name}")
    write_csv(Path(args.out) / f"metrics_{args.dataset}.csv", rows)
    evaluation_seconds = time.time() - start

    x_test = data.load(args.dataset, args.data_root)["test"][0]
    write_csv(Path(args.out) / f"invariance_{args.dataset}.csv", invariance_check(trained, x_test))
    invariance_seconds = time.time() - start - evaluation_seconds

    with open(Path(args.out) / f"evaluation_time_{args.dataset}.json", "w") as f:
        json.dump({"evaluation_seconds": evaluation_seconds, "invariance_seconds": invariance_seconds,
                   "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"}, f, indent=1)
    print(f"done in {evaluation_seconds:.0f} s + {invariance_seconds:.0f} s (float64 check)")


if __name__ == "__main__":
    main()
