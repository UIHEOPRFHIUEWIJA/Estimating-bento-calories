"""Lazy RGB tensors for existing letterboxed 224 x 224 images."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from .metadata import TARGET_NAMES
from .project_paths import ROOT, read_config


def make_transform(config: dict | None = None) -> transforms.Compose:
    config = config or read_config()
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=config["mean"], std=config["std"]),
    ])


class NutritionImageDataset(Dataset):
    def __init__(
        self, manifest: Path, split: str, root: Path = ROOT,
        config: dict | None = None,
    ):
        if split not in {"train", "test"}:
            raise ValueError("Expected split 'train' or 'test'.")
        self.root = root
        self.config = config or read_config(root=root)
        table = pd.read_csv(manifest)
        self.frame = table.loc[table["split"] == split].reset_index(drop=True)
        if self.frame.empty:
            raise ValueError(f"Empty dataset for {split}.")
        if self.frame["dish_id"].duplicated().any():
            raise ValueError("Duplicate dish IDs in image manifest.")
        self.transform = make_transform(self.config)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict:
        row = self.frame.iloc[index]
        with Image.open(self.root / row["image_path"]) as source:
            image = source.convert("RGB")
            if list(reversed(image.size)) != self.config["image_size"]:
                raise ValueError(f"Unexpected image size for {row['dish_id']}")
            tensor = self.transform(image)
        labels = torch.from_numpy(row[list(TARGET_NAMES)].to_numpy(dtype=np.float32))
        return {"image": tensor, "targets": labels, "dish_id": str(row["dish_id"])}
