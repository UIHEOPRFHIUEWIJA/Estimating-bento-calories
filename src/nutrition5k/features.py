"""Extract one frozen, pooled 512-dimensional vector per image."""
from __future__ import annotations

from datetime import datetime, timezone
import importlib.metadata
import platform
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.models import ResNet18_Weights, resnet18

from .dataset import NutritionImageDataset
from .metadata import TARGET_NAMES, TARGET_UNITS
from .project_paths import ProjectPaths, read_config, sha256_file, write_json


def extract_features(
    paths: ProjectPaths | None = None, config: dict | None = None,
) -> dict:
    paths = paths or ProjectPaths()
    config = config or read_config(root=paths.root)
    manifest = paths.processed / "manifest.csv"
    if not manifest.is_file():
        raise FileNotFoundError("Run scripts/prepare_data.py before feature extraction.")
    torch.manual_seed(config["seed"])
    torch.set_num_threads(config["cpu_threads"])
    requested_device = config["device"]
    device = torch.device(
        "cuda" if requested_device == "auto" and torch.cuda.is_available()
        else "cpu" if requested_device == "auto" else requested_device
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested, but this PyTorch installation cannot use CUDA.")
    cache = paths.local / "torch" / "hub"
    cache.mkdir(parents=True, exist_ok=True)
    torch.hub.set_dir(str(cache))
    weights = ResNet18_Weights.IMAGENET1K_V1
    model = resnet18(weights=weights, progress=False)
    model.fc = torch.nn.Identity()
    model.requires_grad_(False)
    model.eval()
    model.to(device)
    paths.features.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    results = {}
    tensor_example_saved = False
    for split in ("train", "test"):
        dataset = NutritionImageDataset(manifest, split, paths.root, config)
        loader = DataLoader(
            dataset, batch_size=config["batch_size"], shuffle=False,
            num_workers=config["num_workers"], drop_last=False,
            pin_memory=device.type == "cuda",
        )
        features, targets, ids = [], [], []
        first_batch_shape = None
        with torch.inference_mode():
            for batch_index, batch in enumerate(loader):
                image = batch["image"]
                if first_batch_shape is None:
                    first_batch_shape = list(image.shape)
                if not tensor_example_saved:
                    sample = paths.local / "diagnostics" / "normalized_rgb_sample.npy"
                    sample.parent.mkdir(parents=True, exist_ok=True)
                    np.save(sample, image[0].numpy(), allow_pickle=False)
                    tensor_example_saved = True
                vector = model(image.to(device)).cpu().numpy()
                if vector.shape != (len(image), config["feature_dim"]):
                    raise ValueError(f"Unexpected encoder output shape: {vector.shape}")
                features.append(vector.astype(np.float32, copy=False))
                targets.append(batch["targets"].numpy())
                ids.extend(batch["dish_id"])
                if batch_index % 10 == 0:
                    print(f"{split}: {len(ids)}/{len(dataset)} images", flush=True)
        matrix = np.concatenate(features)
        labels = np.concatenate(targets)
        if not np.isfinite(matrix).all():
            raise ValueError("Nonfinite feature values.")
        if ids != dataset.frame["dish_id"].tolist():
            raise ValueError("Feature order no longer matches image manifest.")
        destination = paths.features / f"{split}_resnet18.npz"
        temporary = destination.with_suffix(".npz.tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(
                stream, features=matrix, dish_ids=np.asarray(ids),
                targets=labels, target_names=np.asarray(TARGET_NAMES),
                target_units=np.asarray(TARGET_UNITS),
            )
        temporary.replace(destination)
        results[split] = {
            "feature_shape": list(matrix.shape),
            "target_shape": list(labels.shape),
            "first_batch_tensor_shape": first_batch_shape,
            "feature_dtype": str(matrix.dtype),
            "finite": True,
            "dish_id_order_matches_manifest": True,
            "sha256": sha256_file(destination),
        }
        print(f"Saved {destination.name}: {matrix.shape}", flush=True)
    checkpoints = list((cache / "checkpoints").glob("resnet18-*.pth"))
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "encoder": "torchvision.models.resnet18",
        "weights": "ResNet18_Weights.IMAGENET1K_V1",
        "frozen": True, "training_mode": False, "feature_dim": 512,
        "device": str(device),
        "config": config,
        "manifest_sha256": sha256_file(manifest),
        "checkpoint_sha256": {p.name: sha256_file(p) for p in checkpoints},
        "environment": {
            "python": platform.python_version(),
            **{package: importlib.metadata.version(package)
               for package in ("torch", "torchvision", "numpy", "pandas", "Pillow")},
        },
        "splits": results,
        "runtime_seconds": round(time.perf_counter() - started, 3),
        "normalization": "RGB / 255, then fixed ImageNet channel mean/std; no additional resize, crop or augmentation.",
        "scope": "Frozen feature extraction only; no nutrition regression, chain model, or test-set model selection.",
    }
    write_json(paths.root / "result" / "features" / "summary.json", report)
    return report
