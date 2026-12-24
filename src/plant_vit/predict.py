"""Classify one image: python -m plant_vit.predict leaf.jpg --checkpoint outputs/best.pt"""

import argparse

import torch
from PIL import Image

from plant_vit.data import build_transforms
from plant_vit.utils import get_device, load_checkpoint


class Predictor:
    """Load a checkpoint once and classify images with it."""

    def __init__(self, checkpoint_path):
        self.device = get_device()
        self.model, config, self.classes = load_checkpoint(checkpoint_path, self.device)
        self.transform = build_transforms(config["data"]["image_size"])

    def predict(self, image, top_k=3):
        """Return the top_k classes with their softmax probabilities."""
        tensor = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.no_grad():
            probabilities = self.model(tensor).softmax(dim=1)[0]
        values, indices = probabilities.topk(min(top_k, len(self.classes)))
        return [
            {"class": self.classes[i], "probability": round(p, 4)}
            for p, i in zip(values.tolist(), indices.tolist())
        ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--checkpoint", default="outputs/best.pt")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()
    with Image.open(args.image) as leaf:
        for result in Predictor(args.checkpoint).predict(leaf, args.top_k):
            print(f"{result['probability']:.4f}  {result['class']}")
