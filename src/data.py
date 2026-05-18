from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

CIFAR100_MEAN = (0.5071, 0.4866, 0.4409)
CIFAR100_STD = (0.2673, 0.2564, 0.2761)

CIFAR100_CLASSES = (
    "apple", "aquarium_fish", "baby", "bear", "beaver", "bed", "bee", "beetle",
    "bicycle", "bottle", "bowl", "boy", "bridge", "bus", "butterfly", "camel",
    "can", "castle", "caterpillar", "cattle", "chair", "chimpanzee", "clock",
    "cloud", "cockroach", "couch", "crab", "crocodile", "cup", "dinosaur",
    "dolphin", "elephant", "flatfish", "forest", "fox", "girl", "hamster",
    "house", "kangaroo", "keyboard", "lamp", "lawn_mower", "leopard", "lion",
    "lizard", "lobster", "man", "maple_tree", "motorcycle", "mountain",
    "mouse", "mushroom", "oak_tree", "orange", "orchid", "otter", "palm_tree",
    "pear", "pickup_truck", "pine_tree", "plain", "plate", "poppy", "porcupine",
    "possum", "rabbit", "raccoon", "ray", "road", "rocket", "rose",
    "sea", "seal", "shark", "shrew", "skunk", "skyscraper", "snail", "snake",
    "spider", "squirrel", "streetcar", "sunflower", "sweet_pepper", "table",
    "tank", "telephone", "television", "tiger", "tractor", "train", "trout",
    "tulip", "turtle", "wardrobe", "whale", "willow_tree", "wolf", "woman",
    "worm",
)


class Cutout:
    """Randomly mask out one square patch from the image."""

    def __init__(self, size: int = 8):
        self.size = size

    def __call__(self, img):
        h, w = img.shape[1], img.shape[2]
        y = int(torch.randint(0, h, (1,)).item())
        x = int(torch.randint(0, w, (1,)).item())
        y1 = max(0, y - self.size // 2)
        y2 = min(h, y + self.size // 2)
        x1 = max(0, x - self.size // 2)
        x2 = min(w, x + self.size // 2)
        img[:, y1:y2, x1:x2] = 0.0
        return img


class TransformSubset(Dataset):
    def __init__(self, subset: Subset, transform=None):
        self.subset = subset
        self.transform = transform

    def __len__(self) -> int:
        return len(self.subset)

    def __getitem__(self, idx: int):
        image, target = self.subset[idx]
        if self.transform is not None:
            image = self.transform(image)
        return image, target


@dataclass
class DataBundle:
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    class_names: tuple[str, ...]


def build_transforms(use_augmentation: bool, use_cutout: bool = False):
    normalize = transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD)
    base = [transforms.ToTensor(), normalize]
    train_transforms = []
    if use_augmentation:
        train_transforms.extend(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
            ]
        )
    train_transforms.extend(base)
    if use_cutout:
        train_transforms.append(Cutout(size=8))
    return transforms.Compose(train_transforms), transforms.Compose(base)


def build_dataloaders(
    data_dir: str | Path,
    batch_size: int,
    num_workers: int,
    seed: int,
    use_augmentation: bool,
    use_cutout: bool = False,
) -> DataBundle:
    data_dir = Path(data_dir)
    train_transform, eval_transform = build_transforms(use_augmentation, use_cutout)

    raw_train = datasets.CIFAR100(root=data_dir, train=True, download=True, transform=None)
    indices = np.random.default_rng(seed).permutation(len(raw_train))
    train_indices = indices[:45000]
    val_indices = indices[45000:]

    train_subset = TransformSubset(Subset(raw_train, train_indices.tolist()), transform=train_transform)
    val_subset = TransformSubset(Subset(raw_train, val_indices.tolist()), transform=eval_transform)
    test_dataset = datasets.CIFAR100(
        root=data_dir,
        train=False,
        download=True,
        transform=eval_transform,
    )

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )

    return DataBundle(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        class_names=CIFAR100_CLASSES,
    )
