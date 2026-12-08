"""Decode images, join labels and export aligned supervision without fitting models."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import time

import numpy as np
import pandas as pd
from PIL import Image

from .metadata import (
    NUTRIENT_INDICES, TARGET_NAMES, TARGET_UNITS,
    read_dish_metadata, read_ingredient_metadata,
)
from .project_paths import ProjectPaths, read_config, sha256_file, write_json


def inspect_image(path: Path) -> dict:
    with Image.open(path) as image:
        image.load()
        width, height = image.size
        mode = image.mode
    return {
        "width": width, "height": height, "original_mode": mode,
        "image_sha256": sha256_file(path),
    }


def prepare_data(paths: ProjectPaths | None = None, config: dict | None = None) -> dict:
    paths = paths or ProjectPaths()
    config = config or read_config(root=paths.root)
    started = time.perf_counter()
    dishes = read_dish_metadata(paths.metadata / "dish_metadata_cafe1.csv")
    vocabulary = read_ingredient_metadata(paths.metadata / "ingredients_metadata.csv")
    by_id = {item["ingredient_id"]: item for item in vocabulary}
    files_by_split = {}
    official = {}
    for split in ("train", "test"):
        directory = paths.images / split
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        files = sorted(p for p in directory.iterdir()
                       if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"})
        if not files:
            raise ValueError(f"No images found in {directory}")
        ids = [p.stem for p in files]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Multiple images for the same dish ID in {split}.")
        official[split] = set(
            (paths.splits / f"depth_{split}_ids.txt").read_text(encoding="utf-8").split()
        )
        outside = set(ids) - official[split]
        if outside:
            raise ValueError(f"Images outside official {split} split: {sorted(outside)}")
        missing_labels = set(ids) - dishes.keys()
        if missing_labels:
            raise ValueError(f"Images without cafe1 labels: {sorted(missing_labels)}")
        files_by_split[split] = files
    train_ids = {p.stem for p in files_by_split["train"]}
    test_ids = {p.stem for p in files_by_split["test"]}
    if train_ids & test_ids:
        raise ValueError("Dish IDs overlap between training and testing sets.")

    input_files = files_by_split["train"] + files_by_split["test"]
    source_by_id = {p.stem: p for p in input_files}
    exclusions = config.get("excluded_dishes", [])
    excluded_ids = set()
    for item in exclusions:
        identifier = item["dish_id"]
        if identifier in excluded_ids or identifier not in source_by_id:
            raise ValueError(f"Duplicate or unknown exclusion ID: {identifier}")
        if item.get("split") != "train" or source_by_id[identifier].parent.name != "train":
            raise ValueError("This data version permits declared training exclusions only.")
        if not item.get("reason", "").strip():
            raise ValueError("Every excluded dish requires a recorded reason.")
        excluded_ids.add(identifier)
    with ThreadPoolExecutor(max_workers=4) as pool:
        input_inspected = list(pool.map(inspect_image, input_files))
    retained = [
        (path, info) for path, info in zip(input_files, input_inspected, strict=True)
        if path.stem not in excluded_ids
    ]
    if any(not any(p.parent.name == split for p, _ in retained)
           for split in ("train", "test")):
        raise ValueError("Exclusions cannot empty a modeling split.")
    files = [path for path, _ in retained]
    inspected = [info for _, info in retained]
    rows, long_rows, nutrition_flags = [], [], []
    masses = np.zeros((len(files), len(vocabulary)), dtype=np.float32)
    for index, (path, info) in enumerate(zip(files, inspected, strict=True)):
        if [info["height"], info["width"]] != config["image_size"]:
            raise ValueError(f"Unexpected size for {path.name}: {info}")
        split = path.parent.name
        dish = dishes[path.stem]
        if dish.targets[1] <= 0:
            raise ValueError(f"Nonpositive total mass: {dish.dish_id}")
        ingredient_mass = sum(item.grams for item in dish.ingredients)
        mass_difference = ingredient_mass - dish.targets[1]
        nutrient_sum = np.sum([item.nutrition for item in dish.ingredients], axis=0)
        expected_nutrients = np.asarray(dish.targets)[list(NUTRIENT_INDICES)]
        if not np.allclose(nutrient_sum, expected_nutrients, rtol=1e-4, atol=0.01):
            nutrition_flags.append(dish.dish_id)
        row = {
            "dish_id": dish.dish_id, "split": split,
            "image_path": path.relative_to(paths.root).as_posix(),
            **info,
            **dict(zip(TARGET_NAMES, dish.targets, strict=True)),
            "ingredient_count": len(dish.ingredients),
            "ingredient_mass_sum_g": ingredient_mass,
            "mass_difference_g": mass_difference,
            "mass_flag": abs(mass_difference) > max(2, 0.02 * dish.targets[1]),
        }
        rows.append(row)
        for item in dish.ingredients:
            if item.ingredient_id not in by_id:
                raise ValueError(f"Unknown ingredient ID: {item.ingredient_id}")
            masses[index, by_id[item.ingredient_id]["index"]] += item.grams
            long_rows.append({
                "dish_id": dish.dish_id, "split": split,
                "ingredient_id": item.ingredient_id, "ingredient_name": item.name,
                "grams": item.grams,
                **dict(zip(("calories", "fat_g", "carb_g", "protein_g"),
                           item.nutrition, strict=True)),
            })
    frame = pd.DataFrame(rows)
    train_hashes = set(frame.loc[frame["split"] == "train", "image_sha256"])
    test_hashes = set(frame.loc[frame["split"] == "test", "image_sha256"])
    overlapping_hashes = train_hashes & test_hashes
    if overlapping_hashes:
        raise ValueError("Identical image contents occur in both training and testing sets.")

    paths.processed.mkdir(parents=True, exist_ok=True)
    frame.to_csv(paths.processed / "manifest.csv", index=False, encoding="utf-8")
    pd.DataFrame(long_rows).to_csv(
        paths.processed / "ingredients_long.csv", index=False, encoding="utf-8"
    )
    targets = frame[list(TARGET_NAMES)].to_numpy(dtype=np.float32)
    densities = targets[:, list(NUTRIENT_INDICES)] / targets[:, [1]]
    np.savez_compressed(
        paths.processed / "supervision.npz",
        dish_ids=frame["dish_id"].to_numpy(dtype=str),
        splits=frame["split"].to_numpy(dtype=str),
        targets=targets,
        target_names=np.asarray(TARGET_NAMES),
        target_units=np.asarray(TARGET_UNITS),
        nutrition_per_g=densities,
        ingredient_presence=(masses > 0).astype(np.uint8),
        ingredient_mass_g=masses,
        ingredient_ids=np.asarray([item["ingredient_id"] for item in vocabulary]),
    )
    write_json(paths.processed / "ingredient_vocabulary.json", vocabulary)
    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_image_count": len(input_files),
        "image_count": len(frame),
        "excluded_count": len(excluded_ids),
        "excluded_dishes": exclusions,
        "full_decoded_image_count": len(input_files),
        "split_counts": dict(Counter(frame["split"])),
        "image_size": config["image_size"],
        "full_decode_errors": 0,
        "dish_id_overlap": 0,
        "cross_split_identical_image_count": 0,
        "missing_labels": 0,
        "mass_flagged_dish_ids": frame.loc[frame["mass_flag"], "dish_id"].tolist(),
        "nutrition_sum_flagged_dish_ids": nutrition_flags,
        "ingredient_vocabulary_size": len(vocabulary),
        "supervision_shapes": {
            "targets": list(targets.shape),
            "nutrition_per_g": list(densities.shape),
            "ingredient_presence": list(masses.shape),
            "ingredient_mass_g": list(masses.shape),
        },
        "missing_from_official_depth_split": {
            split: sorted(official[split] - {p.stem for p in files_by_split[split]})
            for split in ("train", "test")
        },
        "manifest_sha256": sha256_file(paths.processed / "manifest.csv"),
        "source_sha256": {
            str(p.relative_to(paths.root).as_posix()): sha256_file(p)
            for p in (
                paths.metadata / "dish_metadata_cafe1.csv",
                paths.metadata / "ingredients_metadata.csv",
                paths.splits / "depth_train_ids.txt",
                paths.splits / "depth_test_ids.txt",
            )
        },
        "runtime_seconds": round(time.perf_counter() - started, 3),
        "scope": "Full image decoding and label preparation only; no fitted model or validation split.",
    }
    write_json(paths.root / "result" / "preprocessing" / "summary.json", summary)
    return summary
