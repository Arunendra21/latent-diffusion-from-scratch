"""Datasets that return (image in [-1, 1], caption)."""
import json
import os
import random

import torch
from PIL import Image
from torch.utils.data import ConcatDataset, Dataset
from torchvision import transforms
from torchvision.datasets import Flowers102

TEMPLATES = [
    "a photo of a {}",
    "a photo of a {}, a type of flower",
    "a close-up photo of a {}",
    "a {} flower",
    "a picture of a {} in bloom",
    "a bright photo of a {}",
    "{}",
]


def image_transform(size: int, train: bool = True):
    ops = [transforms.Resize(size), transforms.CenterCrop(size)]
    if train:
        ops.append(transforms.RandomHorizontalFlip())
    ops += [transforms.ToTensor(), transforms.Normalize([0.5] * 3, [0.5] * 3)]
    return transforms.Compose(ops)


class FlowersCaptioned(Dataset):
    """Oxford Flowers-102 (all 3 splits, ~8.2k images) with captions built from class names."""

    def __init__(self, root: str, size: int = 64, train: bool = True):
        tf = image_transform(size, train)
        parts = [Flowers102(root, split=s, download=True, transform=tf) for s in ("train", "val", "test")]
        self.classes = [c.rstrip("?") for c in parts[0].classes]  # one name ends in "?"
        self.ds = ConcatDataset(parts)
        self.train = train

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        img, label = self.ds[i]
        name = self.classes[label]
        template = random.choice(TEMPLATES) if self.train else TEMPLATES[0]
        return img, template.format(name)


class FolderCaptioned(Dataset):
    """Any folder of images plus a `captions.jsonl` file with lines like
    {"file": "img_001.jpg", "text": "a red car parked on a street"}.
    A line may also hold a list of captions under "text"; one is picked at random.
    """

    def __init__(self, root: str, size: int = 64, train: bool = True):
        self.root = root
        self.tf = image_transform(size, train)
        with open(os.path.join(root, "captions.jsonl")) as f:
            self.items = [json.loads(line) for line in f if line.strip()]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        item = self.items[i]
        img = Image.open(os.path.join(self.root, item["file"])).convert("RGB")
        text = item["text"]
        if isinstance(text, list):
            text = random.choice(text)
        return self.tf(img), text


def build_dataset(name: str, root: str, size: int, train: bool = True) -> Dataset:
    if name == "flowers":
        return FlowersCaptioned(root, size, train)
    if os.path.isdir(name):
        return FolderCaptioned(name, size, train)
    raise ValueError(f"dataset must be 'flowers' or a folder with captions.jsonl, got {name!r}")


def collate(batch):
    imgs, texts = zip(*batch)
    return torch.stack(imgs), list(texts)
