"""Draw the README charts from the result files under results/.

Run from the repository root: python scripts/plot_results.py
Needs matplotlib and numpy only (no PyTorch).
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RESULTS = Path("results")
ASSETS = Path("assets")
RUNS = {"baseline": "Default config, 2 epochs", "improved": "Improved recipe"}


def load(run, name):
    path = RESULTS / run / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def short(name):
    crop, _, disease = name.partition("___")
    crop = crop.replace("_", " ").replace(",", "").replace("(including sour)", "").strip()
    disease = disease.replace("_", " ").strip()
    return f"{crop}: {disease}"


def plot_curves():
    runs = [(run, load(run, "history.json")) for run in RUNS]
    runs = [(run, h) for run, h in runs if h]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for run, history in runs:
        epochs = [h["epoch"] for h in history]
        for key, style in (("train", "--"), ("val", "-")):
            axes[0].plot(epochs, [h[f"{key}_loss"] for h in history], style,
                         label=f"{RUNS[run]}, {key}")
            axes[1].plot(epochs, [h[f"{key}_accuracy"] for h in history], style,
                         label=f"{RUNS[run]}, {key}")
    axes[0].set_ylabel("Loss (weighted cross-entropy)")
    axes[1].set_ylabel("Accuracy")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=8, loc="lower right")
    axes[0].set_title("Loss")
    axes[1].set_title("Accuracy")
    fig.text(0.5, -0.02, "The improved recipe uses label smoothing, so its loss values are not "
             "directly comparable with the default run.", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(ASSETS / "training_curves.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def plot_per_class_f1(run, filename):
    report = load(run, "test_report.json")
    classes = [k for k in report if isinstance(report[k], dict) and "support" in report[k]
               and k not in ("macro avg", "weighted avg")]
    f1 = np.array([report[c]["f1-score"] for c in classes])
    order = np.argsort(f1)
    fig, ax = plt.subplots(figsize=(8, 10))
    ax.barh([short(classes[i]) for i in order], f1[order], color="#4c72b0")
    ax.set_xlabel("F1 score on the test split")
    ax.set_xlim(0, 1)
    ax.set_title(f"Per-class F1, {RUNS[run].lower()} (macro F1 {report['macro avg']['f1-score']:.3f})")
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(ASSETS / filename, dpi=100)
    plt.close(fig)


def plot_confused_pairs(run, filename, top=15):
    data = load(run, "confusion_matrix.json")
    classes, matrix = data["classes"], np.array(data["matrix"])
    support = matrix.sum(axis=1)
    pairs = [(matrix[i, j], i, j) for i in range(len(classes)) for j in range(len(classes))
             if i != j and matrix[i, j] > 0]
    pairs.sort(reverse=True)
    pairs = pairs[:top][::-1]
    labels = [f"{short(classes[i])}  ->  {short(classes[j])}" for _, i, j in pairs]
    counts = [c for c, _, _ in pairs]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(labels, counts, color="#c44e52")
    for y, (c, i, _) in enumerate(pairs):
        ax.text(c, y, f" {c} of {support[i]}", va="center", fontsize=8)
    ax.set_xlabel("Test images (true class -> predicted class)")
    ax.set_title(f"Most frequent confusions, {RUNS[run].lower()}")
    ax.tick_params(axis="y", labelsize=8)
    ax.set_xlim(0, max(counts) * 1.25)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(ASSETS / filename, dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    ASSETS.mkdir(exist_ok=True)
    plot_curves()
    for run in RUNS:
        if load(run, "test_report.json"):
            plot_per_class_f1(run, f"per_class_f1_{run}.png")
        if load(run, "confusion_matrix.json"):
            plot_confused_pairs(run, f"confused_pairs_{run}.png")
