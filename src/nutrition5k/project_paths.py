"""Resolve paths from this package, independently of the current directory."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ProjectPaths:
    root: Path = ROOT

    @property
    def raw(self) -> Path:
        return self.root / "data" / "raw"

    @property
    def images(self) -> Path:
        return self.raw / "images"

    @property
    def metadata(self) -> Path:
        return self.raw / "metadata"

    @property
    def splits(self) -> Path:
        return self.raw / "dish_ids" / "splits"

    @property
    def processed(self) -> Path:
        return self.root / "data" / "processed"

    @property
    def features(self) -> Path:
        return self.root / "data" / "features"

    @property
    def local(self) -> Path:
        return self.root / ".local"


def read_config(path: Path | None = None, root: Path = ROOT) -> dict:
    source = path or root / "configs" / "preprocessing.json"
    config = json.loads(source.read_text(encoding="utf-8"))
    if config["image_size"] != [224, 224]:
        raise ValueError("This data version expects existing 224 x 224 images.")
    if config["backbone"] != "resnet18" or config["weights"] != "IMAGENET1K_V1":
        raise ValueError("Supported encoder: ResNet-18 / IMAGENET1K_V1.")
    if config["feature_dim"] != 512:
        raise ValueError("The frozen ResNet-18 output must have 512 features.")
    if len(config["mean"]) != 3 or len(config["std"]) != 3:
        raise ValueError("RGB normalization requires three means and standard deviations.")
    if any(s <= 0 for s in config["std"]):
        raise ValueError("Normalization standard deviations must be positive.")
    if config["batch_size"] < 1 or config["num_workers"] < 0:
        raise ValueError("Invalid DataLoader batch size or worker count.")
    return config


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
