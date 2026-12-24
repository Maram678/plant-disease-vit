"""Configuration, seeding and checkpoint helpers."""

import random

import numpy as np
import torch
import yaml

from plant_vit.model import VisionTransformer


def load_config(path):
    """Read a YAML configuration file."""
    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file)


def set_seed(seed):
    """Seed Python, NumPy and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    """Use a GPU when one is available."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(config, num_classes):
    """Create the model described by a configuration."""
    return VisionTransformer(
        num_classes=num_classes, image_size=config["data"]["image_size"], **config["model"]
    )


def save_checkpoint(path, model, config, classes):
    """Save weights with everything needed to rebuild the model."""
    torch.save({"state_dict": model.state_dict(), "config": config, "classes": classes}, path)


def load_checkpoint(path, device):
    """Rebuild a model from a checkpoint. Returns (model, config, class_names)."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = build_model(checkpoint["config"], len(checkpoint["classes"]))
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), checkpoint["config"], checkpoint["classes"]
