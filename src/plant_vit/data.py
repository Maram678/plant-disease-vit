"""Dataset loading, stratified splitting and image transforms."""

from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import ImageFolder

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
AUGMENTATIONS = ("basic", "strong")


def build_transforms(image_size, train=False, augmentation="basic"):
    """Return the transform pipeline; augmentation is applied to training only.

    "basic" is the original recipe (flip and rotation). "strong" adds a random
    resized crop, vertical flips and mild colour jitter.
    """
    if augmentation not in AUGMENTATIONS:
        raise ValueError(f"augmentation must be one of {AUGMENTATIONS}")
    if train and augmentation == "strong":
        steps = [
            transforms.RandomResizedCrop(image_size, scale=(0.6, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        ]
    else:
        steps = [transforms.Resize((image_size, image_size))]
        if train:
            steps += [transforms.RandomHorizontalFlip(), transforms.RandomRotation(15)]
    steps += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return transforms.Compose(steps)


class TransformSubset(Dataset):
    """A subset of a dataset with its own transform."""

    def __init__(self, dataset, indices, transform):
        self.dataset = dataset
        self.indices = indices
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        image, label = self.dataset[self.indices[idx]]
        return self.transform(image), label


def split_indices(labels, val_size, test_size, seed):
    """Split sample indices into stratified train, validation and test sets."""
    labels = np.asarray(labels)
    holdout = val_size + test_size
    train_idx, temp_idx = train_test_split(
        np.arange(len(labels)), test_size=holdout, stratify=labels, random_state=seed
    )
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=test_size / holdout, stratify=labels[temp_idx], random_state=seed
    )
    return train_idx, val_idx, test_idx


def compute_class_weights(labels, num_classes):
    """Return inverse-frequency class weights computed from training labels."""
    counts = np.bincount(labels, minlength=num_classes)
    if (counts == 0).any():
        raise ValueError("Every class needs at least one training image")
    return torch.tensor(len(labels) / (num_classes * counts), dtype=torch.float32)


def build_dataloaders(data_cfg, seed):
    """Create the three loaders. Returns (loaders, class_names, class_weights)."""
    root = Path(data_cfg["root"])
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {root}. See 'Dataset' in README.md.")

    dataset = ImageFolder(root)
    splits = split_indices(dataset.targets, data_cfg["val_size"], data_cfg["test_size"], seed)
    augmentation = data_cfg.get("augmentation", "basic")
    workers = data_cfg["num_workers"]
    loaders = {}
    for name, indices in zip(("train", "val", "test"), splits):
        is_train = name == "train"
        transform = build_transforms(data_cfg["image_size"], is_train, augmentation)
        loaders[name] = DataLoader(
            TransformSubset(dataset, indices, transform),
            batch_size=data_cfg["batch_size"],
            shuffle=is_train,
            num_workers=workers,
            persistent_workers=workers > 0,
            pin_memory=torch.cuda.is_available(),
        )
    train_labels = np.asarray(dataset.targets)[splits[0]]
    weights = compute_class_weights(train_labels, len(dataset.classes))
    return loaders, dataset.classes, weights
