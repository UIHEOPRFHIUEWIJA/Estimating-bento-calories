"""Post-hoc train/held-out error gaps; these are not a formal bias-variance estimate."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from .a_validation import load_cohort_and_training_features
from .evaluation import NUTRIENTS
from .head_comparison import FittedNN, nutrition_from_outputs
from .project_paths import ProjectPaths, sha256_file, write_json


def summarize_error_gaps(rows: pd.DataFrame) -> pd.DataFrame:
    """Weight each fold by sample count; retain train and validation definitions."""
    keys = ["experiment", "model", "target", "unit"]
    required = {*keys, "evaluation_split", "n_dishes", "mae", "rmse"}
    if not required <= set(rows.columns) or rows.empty:
        raise ValueError("Missing nonempty train/validation error rows")
    numeric = rows[["n_dishes", "mae", "rmse"]].to_numpy(dtype=float)
    if (not np.isfinite(numeric).all() or (numeric[:, 0] <= 0).any()
            or (numeric[:, 1:] < 0).any()):
        raise ValueError("Expected positive row counts and finite nonnegative errors")
    output = []
    for labels, group in rows.groupby(keys, sort=True):
        if set(group.evaluation_split) != {"train", "validation"}:
            raise ValueError("Each model/target needs both train and validation errors")
        record = dict(zip(keys, labels))
        for split, part in group.groupby("evaluation_split"):
            weights = part.n_dishes.to_numpy(dtype=float)
            record[f"{split}_mae"] = float(np.average(part.mae, weights=weights))
            record[f"{split}_rmse"] = float(np.sqrt(np.average(part.rmse ** 2, weights=weights)))
            record[f"{split}_prediction_count"] = int(part.n_dishes.sum())
        record["validation_minus_train_mae"] = record["validation_mae"] - record["train_mae"]
        output.append(record)
    return pd.DataFrame(output)


def run_generalization_diagnostics(paths: ProjectPaths | None = None,
                                   experiments=("head_comparison", "head_tuning")):
    """Read already-fitted outer models; never train, retune or open test features."""
    paths = paths or ProjectPaths()
    torch.set_num_threads(2)
    cohort_path = paths.root / "docs/provenance/week1/cohort.csv"
    cohort, x, y, feature_source = load_cohort_and_training_features(paths, cohort_path)
    ids = cohort.dish_id.to_numpy(dtype=str)
    folds = cohort.validation_fold.to_numpy(dtype=int)
    rows, source_hashes = [], {}
    with threadpool_limits(limits=2):
        for experiment in experiments:
            if experiment not in {"head_comparison", "head_tuning"}:
                raise ValueError("Expected one of the two preserved head experiments")
            source = paths.root / "result" / experiment / "summary.json"
            report = json.loads(source.read_text(encoding="utf-8"))
            if (report["input_sha256"]["cohort"] != sha256_file(cohort_path)
                    or report["input_sha256"]["training_features"] != sha256_file(feature_source)):
                raise ValueError("Saved experiment input data differs from current training cohort")
            source_hashes[experiment] = sha256_file(source)
            for audit in report["model_audit"]:
                outer, name = audit["outer_fold"], audit["model"]
                model_path = paths.root / audit["model_path"]
                if sha256_file(model_path) != audit["model_sha256"]:
                    raise ValueError("Saved model hash differs from its experiment report")
                saved = joblib.load(model_path)
                fit, val = np.flatnonzero(folds != outer), np.flatnonzero(folds == outer)
                if saved["fit_dish_ids"].tolist() != ids[fit].tolist():
                    raise ValueError("Saved model training membership mismatch")
                model = saved["model"]
                for split, index in (("train", fit), ("validation", val)):
                    pred = (model.predict(x[index]) if isinstance(model, FittedNN) else
                            nutrition_from_outputs(saved["kind"], model.predict(x[index])))
                    if pred.shape != (len(index), 4) or not np.isfinite(pred).all():
                        raise ValueError("Invalid model predictions in gap diagnostic")
                    for j, (target, unit, target_index) in enumerate(NUTRIENTS):
                        error = pred[:, j] - y[index, target_index]
                        rows.append({"experiment": experiment, "model": name, "target": target,
                                     "unit": unit, "outer_fold": outer, "evaluation_split": split,
                                     "n_dishes": len(index), "mae": float(np.abs(error).mean()),
                                     "rmse": float(np.sqrt(np.mean(error ** 2)))})
    detailed = pd.DataFrame(rows)
    summary = summarize_error_gaps(detailed)
    output = paths.root / "result/generalization_diagnostics"
    output.mkdir(parents=True, exist_ok=True)
    detailed.to_csv(output / "fold_train_validation_errors.csv", index=False, float_format="%.8f")
    summary.to_csv(output / "train_validation_gaps.csv", index=False, float_format="%.8f")
    report = {"scope": "Post-hoc error-gap diagnostics using existing outer models; no training or tuning",
              "cohort_count": len(ids), "official_test_rows_used": False,
              "used_as_original_search_basis": False,
              "train_definition": "Sample-weighted errors on each outer model's own training set; each train dish participates in four fits",
              "validation_definition": "Five-fold OOF error; each dish is held out exactly once",
              "interpretation_limit": "A gap can flag generalization concerns but is not a formal bias/variance decomposition; date distribution shift and label uncertainty also matter",
              "not_performed": ["epoch-wise train/dev learning curves", "training-size learning curves",
                                "same-task achievable/Bayes-error reference", "single-factor architecture ablation"],
              "source_summary_sha256": source_hashes,
              "metrics": summary.to_dict(orient="records")}
    write_json(output / "summary.json", report)
    return report
