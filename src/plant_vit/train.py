"""Train the model: python -m plant_vit.train --config configs/default.yaml"""

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from plant_vit.data import build_dataloaders
from plant_vit.utils import build_model, get_device, load_config, save_checkpoint, set_seed


def run_epoch(model, loader, criterion, device, optimizer=None):
    """Run one pass over a loader; trains when an optimizer is given."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item()
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
    return total_loss / len(loader), correct / total


def train(config):
    """Train and keep the checkpoint with the best validation accuracy."""
    set_seed(config["seed"])
    device = get_device()
    loaders, classes, class_weights = build_dataloaders(config["data"], config["seed"])
    model = build_model(config, len(classes)).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    settings = config["training"]
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"]
    )

    output_dir = Path(settings["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    history, best_accuracy = [], -1.0
    for epoch in range(1, settings["epochs"] + 1):
        train_loss, train_acc = run_epoch(model, loaders["train"], criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, loaders["val"], criterion, device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
            }
        )
        print(
            f"Epoch {epoch}/{settings['epochs']} | train loss {train_loss:.4f} acc {train_acc:.4f}"
            f" | val loss {val_loss:.4f} acc {val_acc:.4f}"
        )
        if val_acc > best_accuracy:
            best_accuracy = val_acc
            save_checkpoint(output_dir / "best.pt", model, config, classes)

    (output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    train(load_config(parser.parse_args().config))
