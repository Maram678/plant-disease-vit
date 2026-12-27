"""Train the model: python -m plant_vit.train --config configs/default.yaml"""

import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch import nn

from plant_vit.data import build_dataloaders
from plant_vit.utils import build_model, get_device, load_config, save_checkpoint, set_seed


def lr_factor(step, total_steps, warmup_steps):
    """Learning-rate multiplier: linear warm-up, then cosine decay to zero."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


def build_scheduler(optimizer, settings, steps_per_epoch):
    """Return a per-step scheduler, or None for the original constant learning rate."""
    schedule = settings.get("schedule", "constant")
    if schedule == "constant":
        return None
    if schedule != "cosine":
        raise ValueError("schedule must be 'constant' or 'cosine'")
    total = settings["epochs"] * steps_per_epoch
    warmup = settings.get("warmup_epochs", 0) * steps_per_epoch
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: lr_factor(step, total, warmup)
    )


def run_epoch(
    model,
    loader,
    criterion,
    device,
    optimizer=None,
    scheduler=None,
    grad_clip=None,
    log_every=0,
):
    """Run one pass over a loader; trains when an optimizer is given."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, total = 0.0, 0, 0
    start = time.time()
    with torch.set_grad_enabled(training):
        for batch, (images, labels) in enumerate(loader, start=1):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            if training:
                optimizer.zero_grad()
                loss.backward()
                if grad_clip:
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
            total_loss += loss.item()
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
            if log_every and batch % log_every == 0:
                print(
                    f"  batch {batch}/{len(loader)} | loss {total_loss / batch:.4f}"
                    f" | {time.time() - start:.0f}s",
                    flush=True,
                )
    return total_loss / len(loader), correct / total


def train(config):
    """Train and keep the checkpoint with the best validation accuracy."""
    set_seed(config["seed"])
    device = get_device()
    loaders, classes, class_weights = build_dataloaders(config["data"], config["seed"])
    model = build_model(config, len(classes)).to(device)
    settings = config["training"]
    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device), label_smoothing=settings.get("label_smoothing", 0.0)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"]
    )
    scheduler = build_scheduler(optimizer, settings, len(loaders["train"]))

    output_dir = Path(settings["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    history, best_accuracy = [], -1.0
    for epoch in range(1, settings["epochs"] + 1):
        start = time.time()
        learning_rate = optimizer.param_groups[0]["lr"]
        train_loss, train_acc = run_epoch(
            model,
            loaders["train"],
            criterion,
            device,
            optimizer,
            scheduler,
            settings.get("grad_clip"),
            settings.get("log_every", 0),
        )
        val_loss, val_acc = run_epoch(model, loaders["val"], criterion, device)
        history.append(
            {
                "epoch": epoch,
                "learning_rate": learning_rate,
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
                "seconds": round(time.time() - start, 1),
            }
        )
        print(
            f"Epoch {epoch}/{settings['epochs']} | train loss {train_loss:.4f} acc {train_acc:.4f}"
            f" | val loss {val_loss:.4f} acc {val_acc:.4f} | {time.time() - start:.0f}s",
            flush=True,
        )
        if val_acc > best_accuracy:
            best_accuracy = val_acc
            save_checkpoint(output_dir / "best.pt", model, config, classes)
        # Written every epoch so a run that is cut short still leaves its history.
        (output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    train(load_config(parser.parse_args().config))
