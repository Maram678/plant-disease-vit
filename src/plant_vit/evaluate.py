"""Evaluate on the held-out test set: python -m plant_vit.evaluate --checkpoint outputs/best.pt"""

import argparse
import json
from pathlib import Path

import torch
from sklearn.metrics import classification_report, confusion_matrix

from plant_vit.data import build_dataloaders
from plant_vit.utils import get_device, load_checkpoint


def predict_test_split(checkpoint_path, data_root=None):
    """Return (true labels, predicted labels, class names) for the training-time test split."""
    device = get_device()
    model, config, classes = load_checkpoint(checkpoint_path, device)
    if data_root:
        config["data"]["root"] = data_root
    loaders, found_classes, _ = build_dataloaders(config["data"], config["seed"])
    if found_classes != classes:
        raise ValueError("Dataset classes do not match the classes stored in the checkpoint")

    y_true, y_pred = [], []
    with torch.no_grad():
        for images, labels in loaders["test"]:
            y_pred.extend(model(images.to(device)).argmax(dim=1).cpu().tolist())
            y_true.extend(labels.tolist())
    return y_true, y_pred, classes


def build_report(y_true, y_pred, classes):
    """Per-class precision, recall and F1 with macro and weighted averages."""
    return classification_report(
        y_true,
        y_pred,
        labels=list(range(len(classes))),
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )


def evaluate(checkpoint_path, data_root=None):
    """Return a per-class report for the test split used at training time."""
    return build_report(*predict_test_split(checkpoint_path, data_root))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="outputs/best.pt")
    parser.add_argument("--data-root", help="Override the dataset folder stored in the checkpoint")
    parser.add_argument("--output", default="outputs/test_report.json")
    parser.add_argument(
        "--confusion-output", help="Also save the confusion matrix (rows: true, columns: predicted)"
    )
    args = parser.parse_args()
    y_true, y_pred, classes = predict_test_split(args.checkpoint, args.data_root)
    report = build_report(y_true, y_pred, classes)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.confusion_output:
        matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
        Path(args.confusion_output).write_text(
            json.dumps({"classes": classes, "matrix": matrix.tolist()}), encoding="utf-8"
        )
    print(f"Accuracy: {report['accuracy']:.4f}")
    print(f"Macro F1: {report['macro avg']['f1-score']:.4f}")
