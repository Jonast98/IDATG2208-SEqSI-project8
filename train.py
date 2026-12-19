"""Train every (dataset, variant, seed) combination and keep the epoch with the best validation accuracy.

Example:
    python train.py --dataset cifar10 --data-root ../data
"""

# AI use: Claude (Anthropic) has been used as sparring partner for code inspiration. See the AI appendix of the report.
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import data
import models

SEEDS = (5, 7, 42, 137, 181)
EPOCHS = {"cifar10": 30, "fashion_mnist": 15}
BATCH_SIZE = 128
LEARNING_RATE = 0.05
MOMENTUM = 0.9
WEIGHT_DECAY = 5e-4
GRAD_CLIP = 1.0


def set_seed(seed):
    """Seed every random number generator in use, so a run can be repeated exactly."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def configure_torch():
    """Use deterministic kernels, and full float32 instead of TF32 so the invariance checks are exact."""
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


@torch.no_grad()
def predict(model, x, batch_size=1000):
    """Logits for all images in x, computed in batches on the model's device."""
    model.eval()
    device = next(model.parameters()).device
    return torch.cat([model(x[i:i + batch_size].to(device)).float().cpu()
                      for i in range(0, len(x), batch_size)])


# AI-assisted (Claude): training loop and best-epoch selection.
def train_run(dataset, variant, seed, splits, device, epochs):
    """Train one model.

    Returns the weights of the epoch with the best clean validation accuracy, that epoch,
    and the training loss and validation accuracy of every epoch.
    """
    set_seed(seed)
    model = models.build(variant, data.IN_CHANNELS[dataset]).to(device)
    _, augmentation = models.VARIANTS[variant]
    x_train, y_train = (t.to(device) for t in splits["train"])
    x_val, y_val = splits["val"]

    steps_per_epoch = len(x_train) // BATCH_SIZE
    optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=MOMENTUM,
                                weight_decay=WEIGHT_DECAY)
    # Cosine decay to zero over all training steps; the scheduler is stepped once per batch.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * steps_per_epoch)

    history, best_accuracy, best_state = [], -1.0, None
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(x_train), device=device)
        total_loss = 0.0
        for step in range(steps_per_epoch):
            index = order[step * BATCH_SIZE:(step + 1) * BATCH_SIZE]
            x, y = x_train[index], y_train[index]
            if dataset == "cifar10":
                x = data.random_crop_flip(x)
            if augmentation:
                x = data.random_intensity(x, *data.INTENSITY_RANGES[augmentation])
            loss = F.cross_entropy(model(x), y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        val_accuracy = (predict(model, x_val).argmax(1) == y_val).float().mean().item()
        history.append({"epoch": epoch, "train_loss": total_loss / steps_per_epoch,
                        "val_accuracy": val_accuracy})
        if val_accuracy > best_accuracy:  # strict: keeps the first epoch if there is a tie
            best_accuracy = val_accuracy
            # copy to the CPU, since state_dict() only refers to the weights that training keeps changing
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
    return best_state, best_epoch, history


def main():
    """Train every requested variant and seed, and save the weights and training history of each run.

    Runs whose model.pt already exists are skipped, so an interrupted run can be restarted.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=data.IN_CHANNELS, required=True)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--out", default="runs")
    parser.add_argument("--variants", nargs="+", default=list(models.VARIANTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--epochs", type=int, help="override the default number of epochs (for quick tests)")
    args = parser.parse_args()

    configure_torch()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    epochs = args.epochs or EPOCHS[args.dataset]
    splits = data.load(args.dataset, args.data_root)

    for variant in args.variants:
        for seed in args.seeds:
            folder = Path(args.out) / args.dataset / variant / f"seed{seed}"
            if (folder / "model.pt").exists():
                print(f"skip  {args.dataset} {variant} seed {seed} (already trained)")
                continue
            start = time.time()
            state, best_epoch, history = train_run(args.dataset, variant, seed, splits, device, epochs)
            seconds = time.time() - start
            folder.mkdir(parents=True, exist_ok=True)
            with open(folder / "history.json", "w") as f:
                json.dump({"dataset": args.dataset, "variant": variant, "seed": seed, "epochs": epochs,
                           "best_epoch": best_epoch, "seconds": seconds,
                           "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
                           "history": history}, f, indent=1)
            torch.save(state, folder / "model.pt")  # written last, so a crash never leaves a half-finished run
            best = history[best_epoch - 1]["val_accuracy"]
            print(f"done  {args.dataset} {variant} seed {seed}: best epoch {best_epoch}, "
                  f"val acc {best:.4f}, {seconds:.0f} s")


if __name__ == "__main__":
    main()
