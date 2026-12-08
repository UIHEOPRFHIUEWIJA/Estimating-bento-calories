"""Copy a local Nutrition5k snapshot, verify hashes, and preserve source files."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nutrition5k.project_paths import ProjectPaths, sha256_file, write_json


def copy_verified(source: Path, destination: Path) -> dict:
    expected = sha256_file(source)
    if destination.exists():
        if sha256_file(destination) != expected:
            raise FileExistsError(f"Existing file differs; not overwritten: {destination}")
        action = "already_identical"
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        action = "copied"
    if sha256_file(destination) != expected:
        raise IOError(f"Copy verification failed: {destination}")
    return {"source": str(source), "destination": str(destination),
            "sha256": expected, "bytes": source.stat().st_size, "action": action}


def import_local_data(images: Path, metadata: Path, splits: Path) -> dict:
    paths = ProjectPaths()
    pairs = []
    for split in ("train", "test"):
        source = images / split
        files = sorted(source.glob("*.png"))
        if not files:
            raise ValueError(f"No PNG files in {source}")
        pairs.extend((p, paths.images / split / p.name) for p in files)
    for name in ("dish_metadata_cafe1.csv", "dish_metadata_cafe2.csv",
                 "ingredients_metadata.csv"):
        pairs.append((metadata / name, paths.metadata / name))
    for name in ("depth_train_ids.txt", "depth_test_ids.txt",
                 "rgb_train_ids.txt", "rgb_test_ids.txt"):
        pairs.append((splits / name, paths.splits / name))
    if not all(source.is_file() for source, _ in pairs):
        raise FileNotFoundError("Some required source files are missing.")
    with ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(lambda pair: copy_verified(*pair), pairs))
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "file_count": len(records),
        "total_bytes": sum(item["bytes"] for item in records),
        "files": records,
    }
    write_json(paths.local / "import_manifest.json", report)
    print(f"Verified {len(records)} local files.", flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    args = parser.parse_args()
    import_local_data(args.images, args.metadata, args.splits)
