"""Score the three training-only validation predictions with one shared metric."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nutrition5k.evaluation import NUTRIENTS, evaluate_validation


DEFAULT_PREDICTIONS = (
    "result/direct/validation_predictions.csv",
    "result/density_mass/validation_predictions.csv",
    "result/chain/validation_predictions.csv",
)
def load_truth(cohort_path: Path, manifest_path: Path) -> pd.DataFrame:
    """Read labels by dish ID; never use prediction row order as an alignment key."""
    cohort = pd.read_csv(cohort_path, dtype={"dish_id": str, "split": str})
    train = cohort.loc[cohort["split"] == "train", ["dish_id", "validation_fold"]].copy()
    if len(train) != 2753 or train["dish_id"].duplicated().any():
        raise ValueError("Expected 2,753 unique training dishes in the fixed cohort")
    labels = pd.read_csv(manifest_path, dtype={"dish_id": str, "split": str})
    if labels["dish_id"].duplicated().any():
        raise ValueError("Duplicate dish IDs in the processed manifest")
    names = [name for name, _, _ in NUTRIENTS]
    labels = labels.loc[labels["split"] == "train", ["dish_id", *names]]
    truth = train.merge(labels, on="dish_id", how="left", validate="one_to_one")
    if not np.isfinite(truth[names].to_numpy(dtype=float)).all():
        raise ValueError("Training cohort has missing or nonfinite nutrition labels")
    return truth


def compare(prediction_paths: list[Path], truth: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames = [pd.read_csv(path, dtype={"dish_id": str}) for path in prediction_paths]
    metrics = evaluate_validation(pd.concat(frames, ignore_index=True), truth)
    rows = []
    for model, group in metrics.groupby("model", sort=True):
        row = {"model": model, "n_dishes": int(group["n_dishes"].iloc[0])}
        for name, unit, _ in NUTRIENTS:
            match = group.loc[group["target"] == name].iloc[0]
            row[f"{name}_mae_{unit}"] = match["mae"]
            row[f"{name}_rmse_{unit}"] = match["rmse"]
        rows.append(row)
    return metrics, pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, nargs="*", help="Defaults to direct, density_mass, chain")
    parser.add_argument("--cohort", type=Path, default=ROOT / "docs/provenance/week1/cohort.csv")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/processed/manifest.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "result/evaluation")
    args = parser.parse_args()

    paths = args.predictions or [ROOT / name for name in DEFAULT_PREDICTIONS]
    truth = load_truth(args.cohort, args.manifest)
    metrics, comparison = compare(paths, truth)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(args.output_dir / "validation_metrics.csv", index=False, float_format="%.8f")
    comparison.to_csv(args.output_dir / "validation_comparison.csv", index=False, float_format="%.8f")
    print(comparison.to_string(index=False, float_format=lambda value: f"{value:.2f}"))


if __name__ == "__main__":
    main()
