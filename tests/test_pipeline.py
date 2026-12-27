"""Tests run on small synthetic images, so no dataset download is needed."""

import io

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from plant_vit.data import build_transforms, compute_class_weights, split_indices
from plant_vit.evaluate import evaluate
from plant_vit.model import PatchEmbedding, VisionTransformer
from plant_vit.predict import Predictor
from plant_vit.train import lr_factor, train


def make_config(root):
    """A tiny configuration for the synthetic images under root / "data"."""
    return {
        "seed": 42,
        "data": {
            "root": str(root / "data"),
            "image_size": 32,
            "batch_size": 8,
            "num_workers": 0,
            "val_size": 0.15,
            "test_size": 0.15,
        },
        "model": {
            "patch_size": 8,
            "in_channels": 3,
            "embedding_dim": 32,
            "num_heads": 4,
            "depth": 2,
            "mlp_dim": 64,
            "dropout": 0.0,
        },
        "training": {
            "epochs": 10,
            "learning_rate": 0.003,
            "weight_decay": 0.0001,
            "output_dir": str(root / "out"),
        },
    }


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """Train a tiny model on three plain-colour classes."""
    root = tmp_path_factory.mktemp("run")
    rng = np.random.default_rng(0)
    for name, channel in (("a_red", 0), ("b_green", 1), ("c_blue", 2)):
        folder = root / "data" / name
        folder.mkdir(parents=True)
        for i in range(20):
            pixels = rng.integers(0, 60, (32, 32, 3), dtype=np.uint8)
            pixels[..., channel] += 180
            Image.fromarray(pixels).save(folder / f"{i}.png")
    config = make_config(root)
    return train(config), root / "out" / "best.pt"


def test_patches_keep_pixel_order():
    layer = PatchEmbedding(image_size=32, patch_size=16, embedding_dim=768)
    layer.projection = torch.nn.Identity()
    images = torch.rand(2, 3, 32, 32)
    patches = layer(images)
    assert patches.shape == (2, 4, 768)
    # The second patch is the top-right corner.
    assert torch.equal(patches[0, 1], images[0, :, :16, 16:].reshape(-1))


def test_default_model_output_shape():
    assert VisionTransformer(num_classes=38)(torch.rand(2, 3, 224, 224)).shape == (2, 38)


def test_invalid_patch_size_is_rejected():
    with pytest.raises(ValueError):
        PatchEmbedding(image_size=224, patch_size=15)


def test_splits_are_disjoint_complete_and_stratified():
    labels = np.repeat([0, 1], [100, 200])
    train_idx, val_idx, test_idx = split_indices(labels, 0.15, 0.15, 42)
    assert sorted(np.concatenate([train_idx, val_idx, test_idx])) == list(range(300))
    assert labels[test_idx].mean() == pytest.approx(2 / 3, abs=0.03)


def test_rare_classes_get_larger_weights():
    weights = compute_class_weights(np.array([0, 0, 0, 1]), 2)
    assert weights[1] == pytest.approx(3 * weights[0].item())


def test_warmup_then_cosine_schedule():
    total, warmup = 100, 10
    assert lr_factor(0, total, warmup) == pytest.approx(0.1)
    assert lr_factor(9, total, warmup) == pytest.approx(1.0)
    assert lr_factor(10, total, warmup) == pytest.approx(1.0)
    assert lr_factor(55, total, warmup) == pytest.approx(0.5)
    assert lr_factor(100, total, warmup) == pytest.approx(0.0, abs=1e-9)


def test_strong_augmentation_keeps_output_size():
    image = Image.new("RGB", (64, 48), (120, 160, 40))
    assert build_transforms(32, train=True, augmentation="strong")(image).shape == (3, 32, 32)
    with pytest.raises(ValueError):
        build_transforms(32, augmentation="unknown")


def test_cosine_schedule_and_strong_augmentation_train(trained, tmp_path):
    config = make_config(trained[1].parent.parent)
    config["training"]["output_dir"] = str(tmp_path / "out")
    config["data"]["augmentation"] = "strong"
    config["training"].update(
        epochs=2, schedule="cosine", warmup_epochs=1, label_smoothing=0.1, grad_clip=1.0
    )
    history = train(config)
    assert len(history) == 2
    assert history[1]["learning_rate"] == pytest.approx(config["training"]["learning_rate"])


def test_training_learns_and_test_report_is_produced(trained):
    history, checkpoint = trained
    assert history[-1]["train_loss"] < history[0]["train_loss"]
    assert evaluate(checkpoint)["accuracy"] > 0.8


def test_predictor_returns_ranked_probabilities(trained):
    results = Predictor(trained[1]).predict(Image.new("RGB", (50, 40), (210, 30, 30)))
    assert len(results) == 3
    assert results[0]["probability"] >= results[1]["probability"]


def test_api(trained, monkeypatch):
    monkeypatch.setenv("CHECKPOINT_PATH", str(trained[1]))
    from plant_vit.api import app

    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), (30, 210, 30)).save(buffer, "PNG")
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}
        good = client.post("/predict", files={"file": ("leaf.png", buffer.getvalue())})
        assert good.status_code == 200 and len(good.json()["predictions"]) == 3
        assert client.post("/predict", files={"file": ("x.png", b"no")}).status_code == 400
