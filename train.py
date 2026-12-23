"""Train ONE model and add ONE row to a CSV file.

Example:  python train.py --method finetune --images-per-class 50 --seed 0
"""

import argparse
import csv
import os
import time

import torch
from torch import nn

import config
from data import load_dataset, make_split, prepare_images, training_batches
from methods import TransferModel, make_optimizer


def choose_device():
    """Use an NVIDIA GPU (Colab, Kaggle), a Mac GPU, or the processor.

    To force the processor, run the command with  DEVICE=cpu  in front.
    """
    if os.environ.get("DEVICE"):
        return torch.device(os.environ["DEVICE"])
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()  # no gradients are needed when we only measure
def accuracy(model, images, labels, device):
    """Share of correctly classified images, in percent.

    `images` and `labels` stay in normal memory; each batch is cut there and only
    then sent to the device. (Cutting on the device gives wrong images on an
    AMD Mac GPU because of a PyTorch 2.2 bug, see docs/PROGRESS.md.)
    """
    model.eval()
    correct = 0
    for start in range(0, len(images), 250):
        batch_images = images[start:start + 250].to(device)
        batch_labels = labels[start:start + 250].to(device)
        predictions = model(prepare_images(batch_images)).argmax(dim=1)
        correct += (predictions == batch_labels).sum().item()
    return 100 * correct / len(images)


def train_model(model, images, labels, head_lr, backbone_lr, steps):
    """The usual PyTorch training loop. It is identical for all three methods."""
    optimizer = make_optimizer(model, head_lr, backbone_lr)
    # Both learning rates go smoothly down to zero during training.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    loss_function = nn.CrossEntropyLoss()

    model.train()
    for batch_images, batch_labels in training_batches(images, labels, steps):
        scores = model(batch_images)                # forward pass
        loss = loss_function(scores, batch_labels)  # how wrong are we?
        optimizer.zero_grad()                       # forget the old gradients
        loss.backward()                             # compute the new gradients
        optimizer.step()                            # update the weights
        scheduler.step()                            # make the learning rates a bit smaller


def save_row(path, row):
    """Add one row to a CSV file. Write the column names if the file is new."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    is_new = not os.path.exists(path)
    with open(path, "a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=row.keys())
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def run(method, images_per_class, seed, head_lr=None, backbone_lr=None,
        steps=config.TRAIN_STEPS, use_test=True, output=config.RESULTS_FILE):
    """One complete experiment: data -> model -> training -> accuracy -> CSV row."""
    # If no learning rate is given, take the one from config.py.
    if head_lr is None:
        head_lr = config.LEARNING_RATES[method]["head_lr"]
    if backbone_lr is None:
        backbone_lr = config.LEARNING_RATES[method]["backbone_lr"]

    torch.manual_seed(seed)  # fixes the new head, the batches and the flips
    device = choose_device()

    images, labels, _ = load_dataset()
    train_ids, val_ids, test_ids = make_split(labels, images_per_class, seed)

    start_time = time.time()
    model = TransferModel(method).to(device)
    train_model(model, images[train_ids].to(device), labels[train_ids].to(device),
                head_lr, backbone_lr, steps)

    row = {
        "method": method,
        "images_per_class": images_per_class,
        "seed": seed,
        "head_lr": head_lr,
        "backbone_lr": backbone_lr,
        "steps": steps,
        "train_acc": accuracy(model, images[train_ids], labels[train_ids], device),
        "val_acc": accuracy(model, images[val_ids], labels[val_ids], device),
    }
    # The test set is used only for the final runs, never for choosing settings.
    if use_test:
        row["test_acc"] = accuracy(model, images[test_ids], labels[test_ids], device)
    row["seconds"] = round(time.time() - start_time, 1)
    row["device"] = device.type

    save_row(output, row)
    print(row, flush=True)
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train one model on EuroSAT.")
    parser.add_argument("--method", choices=config.METHODS, required=True)
    parser.add_argument("--images-per-class", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--head-lr", type=float, help="default: value from config.py")
    parser.add_argument("--backbone-lr", type=float, help="default: value from config.py")
    parser.add_argument("--steps", type=int, default=config.TRAIN_STEPS)
    parser.add_argument("--output", default="results/single_runs.csv")
    parser.add_argument("--no-test", action="store_true", help="do not touch the test set")
    args = parser.parse_args()

    run(args.method, args.images_per_class, args.seed, args.head_lr, args.backbone_lr,
        args.steps, use_test=not args.no_test, output=args.output)
