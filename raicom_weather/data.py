from __future__ import annotations

import csv
import hashlib
import random
from collections import defaultdict
from pathlib import Path
from typing import Sequence

from PIL import Image, ImageFile
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

ImageFile.LOAD_TRUNCATED_IMAGES = True
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


def image_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Calculate the SHA256 digest of a file."""
    path = Path(path)
    hasher = hashlib.sha256()

    with path.open("rb") as file:
        while True:
            chunk = file.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)

    return hasher.hexdigest()


def group_samples_by_hash(
    samples: Sequence[tuple[Path, int]],
) -> list[list[int]]:
    """
    Group sample indices by exact file content.

    Each returned list contains indices of files with the same SHA256 digest.
    A list of length 1 represents a unique image; a longer list represents
    exact duplicate files.
    """
    hash_to_indices: dict[str, list[int]] = defaultdict(list)

    for index, (path, _) in enumerate(samples):
        digest = image_sha256(path)
        hash_to_indices[digest].append(index)

    return list(hash_to_indices.values())


def remove_conflicting_duplicate_groups(
    samples: Sequence[tuple[Path, int]],
) -> tuple[list[tuple[Path, int]], list[list[int]]]:
    """
    Remove exact duplicate groups that contain more than one label.

    Returns:
        clean_samples:
            Samples excluding all images from conflicting groups.
        conflict_groups:
            Groups of indices referring to the original ``samples`` sequence.
    """
    groups = group_samples_by_hash(samples)
    conflict_groups: list[list[int]] = []
    excluded_indices: set[int] = set()

    for group in groups:
        labels = {int(samples[index][1]) for index in group}
        if len(labels) > 1:
            conflict_groups.append(group)
            excluded_indices.update(group)

    clean_samples = [
        sample
        for index, sample in enumerate(samples)
        if index not in excluded_indices
    ]

    return clean_samples, conflict_groups


def grouped_stratified_split(
    samples: Sequence[tuple[Path, int]],
    val_ratio: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    """
    Make a class-stratified split while keeping exact duplicates together.

    Every SHA256 group is assigned entirely to either the training split or
    the validation split. Therefore, exact duplicate images cannot leak
    across the two splits.
    """
    if not (0.0 < val_ratio < 1.0):
        raise ValueError("val_ratio must be in (0, 1).")

    duplicate_groups = group_samples_by_hash(samples)
    class_groups: dict[int, list[list[int]]] = defaultdict(list)

    for group in duplicate_groups:
        labels = {int(samples[index][1]) for index in group}
        if len(labels) != 1:
            raise ValueError(
                "Found exact duplicate images with different labels. "
                "Call remove_conflicting_duplicate_groups() before splitting."
            )

        label = int(samples[group[0]][1])
        class_groups[label].append(group)

    rng = random.Random(seed)
    train_indices: list[int] = []
    val_indices: list[int] = []

    for label, groups in sorted(class_groups.items()):
        groups = list(groups)
        rng.shuffle(groups)

        if len(groups) == 1:
            # A class with only one unique group cannot appear in both splits.
            train_indices.extend(groups[0])
            continue

        total_images = sum(len(group) for group in groups)
        target_val_images = max(1, int(round(total_images * val_ratio)))

        # Reserve the final group for training so the class never disappears
        # from the training split.
        candidate_groups = groups[:-1]
        selected_val_groups: list[list[int]] = []
        current_val_images = 0

        for group in candidate_groups:
            if current_val_images >= target_val_images:
                break

            new_val_images = current_val_images + len(group)
            current_distance = abs(target_val_images - current_val_images)
            new_distance = abs(target_val_images - new_val_images)

            # Always select the first group. Afterwards only accept a group
            # when it keeps or improves the distance to the target.
            if not selected_val_groups or new_distance <= current_distance:
                selected_val_groups.append(group)
                current_val_images = new_val_images

        if not selected_val_groups:
            selected_val_groups.append(candidate_groups[0])

        selected_group_ids = {id(group) for group in selected_val_groups}

        for group in groups:
            if id(group) in selected_group_ids:
                val_indices.extend(group)
            else:
                train_indices.extend(group)

    rng.shuffle(train_indices)
    rng.shuffle(val_indices)

    return train_indices, val_indices


def discover_folder_dataset(data_dir: str | Path) -> tuple[list[tuple[Path, int]], list[str]]:
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {data_dir}")
    class_dirs = sorted([p for p in data_dir.iterdir() if p.is_dir()])
    if len(class_dirs) < 2:
        raise ValueError(
            f"Expected class subdirectories under {data_dir}, but found {len(class_dirs)}. "
            "Example: train/cloudy, train/rain, train/snow, train/sunny."
        )
    class_names = [p.name for p in class_dirs]
    samples: list[tuple[Path, int]] = []
    for label, class_dir in enumerate(class_dirs):
        for path in sorted(class_dir.rglob("*")):
            if is_image_file(path):
                samples.append((path, label))
    if not samples:
        raise ValueError(f"No supported images found under {data_dir}")
    return samples, class_names


def discover_csv_dataset(
    csv_path: str | Path,
    image_root: str | Path,
    image_col: str = "filename",
    label_col: str = "label",
) -> tuple[list[tuple[Path, int]], list[str]]:
    csv_path, image_root = Path(csv_path), Path(image_root)
    rows = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or image_col not in reader.fieldnames or label_col not in reader.fieldnames:
            raise ValueError(f"CSV must contain columns: {image_col!r}, {label_col!r}")
        for row in reader:
            rows.append((row[image_col], str(row[label_col])))
    if not rows:
        raise ValueError("CSV dataset is empty.")
    class_names = sorted({label for _, label in rows})
    class_to_idx = {name: i for i, name in enumerate(class_names)}
    samples = [(image_root / filename, class_to_idx[label]) for filename, label in rows]
    missing = [str(path) for path, _ in samples if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} image(s); first missing path: {missing[0]}")
    return samples, class_names


def stratified_split(labels: Sequence[int], val_ratio: float, seed: int) -> tuple[list[int], list[int]]:
    """
    Original label-only split retained for backward compatibility.

    New training code should use grouped_stratified_split() so that exact
    duplicate files cannot appear in both training and validation sets.
    """
    if not (0.0 < val_ratio < 1.0):
        raise ValueError("val_ratio must be in (0, 1) for a validation split.")
    groups: dict[int, list[int]] = defaultdict(list)
    for idx, label in enumerate(labels):
        groups[int(label)].append(idx)
    rng = random.Random(seed)
    train_indices, val_indices = [], []
    for _, indices in sorted(groups.items()):
        rng.shuffle(indices)
        n_val = max(1, int(round(len(indices) * val_ratio)))
        if len(indices) > 1:
            n_val = min(n_val, len(indices) - 1)
        val_indices.extend(indices[:n_val])
        train_indices.extend(indices[n_val:])
    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    return train_indices, val_indices


def make_train_transform(image_size: int):
    return transforms.Compose([
        transforms.RandomResizedCrop(
            image_size,
            scale=(0.72, 1.0),
            ratio=(0.80, 1.25),
            interpolation=InterpolationMode.BILINEAR,
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomApply([
            transforms.ColorJitter(brightness=0.18, contrast=0.18, saturation=0.12, hue=0.02)
        ], p=0.65),
        transforms.RandomRotation(degrees=5, interpolation=InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        transforms.RandomErasing(p=0.08, scale=(0.02, 0.10), ratio=(0.5, 2.0)),
    ])


def make_eval_transform(image_size: int):
    resize_size = int(round(image_size * 256 / 224))
    return transforms.Compose([
        transforms.Resize(resize_size, interpolation=InterpolationMode.BILINEAR),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class WeatherDataset(Dataset):
    def __init__(self, samples: Sequence[tuple[Path, int]], transform=None):
        self.samples = list(samples)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        try:
            with Image.open(path) as image:
                image = image.convert("RGB")
        except Exception as exc:
            raise RuntimeError(f"Failed to read image: {path}") from exc
        if self.transform is not None:
            image = self.transform(image)
        return image, int(label), str(path)


class PredictionDataset(Dataset):
    def __init__(self, image_paths: Sequence[Path], transform=None, root: Path | None = None):
        self.image_paths = list(image_paths)
        self.transform = transform
        self.root = root

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int):
        path = self.image_paths[index]
        try:
            with Image.open(path) as image:
                image = image.convert("RGB")
        except Exception as exc:
            raise RuntimeError(f"Failed to read image: {path}") from exc
        if self.transform is not None:
            image = self.transform(image)
        return image, str(path)


def discover_prediction_images(input_dir: str | Path) -> list[Path]:
    input_dir = Path(input_dir)
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")
    paths = sorted(path for path in input_dir.rglob("*") if is_image_file(path))
    if not paths:
        raise ValueError(f"No supported images found under {input_dir}")
    return paths
