"""Prespecified epoch/data-size curves and one-factor capacity/regularization checks."""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import importlib.metadata
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from threadpoolctl import threadpool_limits

from .a_validation import load_cohort_and_training_features
from .head_comparison import (
    FittedNN, NNConfig, make_network, nutrition_from_outputs, regression_targets,
    standardized_nutrient_mae,
)
from .project_paths import ProjectPaths, sha256_file, write_json


STUDY_CONFIGS = {
    "single128": NNConfig(hidden_dim=128, weight_decay=.01),
    "deep128_64": NNConfig(hidden_dim=128, second_hidden_dim=64, weight_decay=.01),
    "deep_dropout": NNConfig(hidden_dim=128, second_hidden_dim=64, dropout=.2, weight_decay=.01),
    "deep_dropout_l2weak": NNConfig(hidden_dim=128, second_hidden_dim=64, dropout=.2, weight_decay=.001),
    "deep_dropout_l2strong": NNConfig(hidden_dim=128, second_hidden_dim=64, dropout=.2, weight_decay=.1),
}
METRIC_COLUMNS = ("calories_mae", "fat_g_mae", "carb_g_mae", "protein_g_mae",
                  "standardized_nutrient_mae", "standardized_mse")


def nested_training_subsets(fit_indices, fractions=(.25, .5, .75, 1.0), *, seed=1729):
    """Use a label-independent permutation and nested prefixes of existing fit rows."""
    fit = np.asarray(fit_indices)
    if (fit.ndim != 1 or not len(fit) or not np.issubdtype(fit.dtype, np.integer)
            or (fit < 0).any() or len(set(fit.tolist())) != len(fit)):
        raise ValueError("Expected nonempty unique integer training indices")
    if (not fractions or tuple(sorted(set(fractions))) != tuple(fractions)
            or any(not np.isfinite(f) or not 0 < f <= 1 for f in fractions)):
        raise ValueError("Expected increasing unique training fractions in (0, 1]")
    permuted = np.random.default_rng(seed).permutation(fit)
    return {fraction: (fit.copy() if fraction == 1 else
                       np.sort(permuted[:max(1, int(np.floor(len(fit)*fraction)))]))
            for fraction in fractions}


def train_curve_model(kind, x_train, y_train, x_validation, y_validation, config, *,
                       seed=42, epochs=100, checkpoints=(20, 100)):
    """Validation labels only enter history; never early stopping or model selection."""
    if epochs < 1 or not checkpoints or any(e < 1 or e > epochs for e in checkpoints):
        raise ValueError("Checkpoint epochs must lie inside the fixed training budget")
    x = np.asarray(x_train, dtype=np.float64)
    x_val = np.asarray(x_validation, dtype=np.float64)
    if (x.ndim != 2 or x_val.ndim != 2 or not len(x) or not len(x_val)
            or x.shape[1] != x_val.shape[1] or len(x) != len(y_train)
            or len(x_val) != len(y_validation) or not np.isfinite(x).all()
            or not np.isfinite(x_val).all()):
        raise ValueError("Expected aligned finite training/validation feature rows")
    targets = regression_targets(kind, y_train)
    validation_targets = regression_targets(kind, y_validation)
    scaler = StandardScaler().fit(x)
    target_scaler = StandardScaler().fit(targets)
    xt = torch.from_numpy(scaler.transform(x).astype(np.float32))
    yt = torch.from_numpy(target_scaler.transform(targets).astype(np.float32))
    xv = torch.from_numpy(scaler.transform(x_val).astype(np.float32))
    normalized_targets = {"train": target_scaler.transform(targets),
                          "validation": target_scaler.transform(validation_targets)}
    torch.manual_seed(seed)
    model = make_network(x.shape[1], targets.shape[1], config.hidden_dim,
                         config.second_hidden_dim, config.dropout)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate,
                                 weight_decay=config.weight_decay)
    order_generator = torch.Generator().manual_seed(seed+1)
    fitted = FittedNN(kind, scaler, target_scaler, config, seed, model, epochs, epochs, None)
    history, checkpoint_states, checkpoint_predictions = [], {}, {}

    def record(epoch):
        # Both sides use eval mode: Dropout is off, and no L2 penalty enters reported errors.
        model.eval()
        current = {}
        with torch.inference_mode():
            for split, features, truth in (("train", xt, y_train),
                                            ("validation", xv, y_validation)):
                standardized = model(features).numpy()
                raw = target_scaler.inverse_transform(standardized.copy()).astype(np.float64)
                pred = nutrition_from_outputs(kind, raw)
                if not np.isfinite(pred).all():
                    raise ValueError("Nonfinite learning-curve predictions")
                error = np.abs(pred - np.asarray(truth)[:, [0, 2, 3, 4]]).mean(axis=0)
                history.append({"epoch": epoch, "evaluation_split": split, "n_dishes": len(truth),
                                **dict(zip(METRIC_COLUMNS[:4], error.tolist())),
                                "standardized_nutrient_mae": standardized_nutrient_mae(pred, truth, y_train),
                                "standardized_mse": float(np.mean((standardized-normalized_targets[split])**2))})
                current[split] = pred
        if epoch in checkpoints:
            checkpoint_states[epoch] = {key: value.detach().clone() for key, value in model.state_dict().items()}
            checkpoint_predictions[epoch] = current

    record(0)
    for epoch in range(1, epochs+1):
        model.train()
        order = torch.randperm(len(xt), generator=order_generator)
        for start in range(0, len(xt), config.batch_size):
            batch = order[start:start+config.batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(xt[batch]), yt[batch])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite learning-curve training loss")
            loss.backward()
            optimizer.step()
        record(epoch)
    model.eval()
    return fitted, history, checkpoint_states, checkpoint_predictions


def summarize_curves(frame):
    keys = ["kind", "variant", "training_fraction", "epoch", "evaluation_split"]
    required = {*keys, "outer_fold", "fit_count", "n_dishes", *METRIC_COLUMNS}
    if not required <= set(frame) or frame.empty:
        raise ValueError("Missing learning-curve columns")
    if frame.duplicated([*keys, "outer_fold"]).any():
        raise ValueError("Duplicate curve point for a fold")
    values = frame[["fit_count", "n_dishes", *METRIC_COLUMNS]].to_numpy(float)
    if (not np.isfinite(values).all() or (values[:, :2] <= 0).any()
            or (values[:, 2:] < 0).any()):
        raise ValueError("Expected finite nonnegative errors and positive sample counts")
    rows = []
    for labels, part in frame.groupby(keys, sort=True):
        row = dict(zip(keys, labels))
        row.update(mean_fit_count=float(part.fit_count.mean()),
                   n_dishes=int(part.n_dishes.sum()), fold_count=int(part.outer_fold.nunique()))
        for metric in METRIC_COLUMNS:
            row[metric] = float(np.average(part[metric], weights=part.n_dishes))
        rows.append(row)
    return pd.DataFrame(rows)


def run_regularization_study(paths=None, *, configs=None, epochs=100,
                              checkpoints=(20, 100), fractions=(.25, .5, .75, 1.0),
                              seed=42, subset_seed=1729, cpu_threads=2):
    paths = paths or ProjectPaths()
    configs = STUDY_CONFIGS if configs is None else configs
    if "deep_dropout" not in configs or 1.0 not in fractions:
        raise ValueError("Study requires deep_dropout reference and full-size training fraction")
    cohort_path = paths.root / "docs/provenance/week1/cohort.csv"
    cohort, x, y, feature_source = load_cohort_and_training_features(paths, cohort_path)
    ids = cohort.dish_id.to_numpy(dtype=str)
    folds = cohort.validation_fold.to_numpy(dtype=int)
    destination = paths.root / "result/regularization_study"
    destination.mkdir(parents=True, exist_ok=True)
    plan = {"created_at_utc": datetime.now(timezone.utc).isoformat(),
            "scope": "Exploratory fixed-setting capacity/regularization diagnostics and learning curves",
            "date_effects_analyzed": False, "fixed_original_folds_retained": True,
            "official_test_rows_used": False, "official_test_features_loaded": False,
            "configs": {key: asdict(config) for key, config in configs.items()},
            "fixed_epochs": epochs, "checkpoints": list(checkpoints), "fractions": list(fractions),
            "base_seed": seed, "subset_seed": subset_seed,
            "validation_use": "Monitoring only; no best-epoch/config selection from outer scores",
            "curve_errors": "Eval mode without dropout or regularization penalty on either split",
            "size_design": "Nested label-independent row subsets inside each original outer training pool; same outer validation rows",
            "input_sha256": {"cohort": sha256_file(cohort_path), "features": sha256_file(feature_source)},
            "stopping_rule": f"Complete fixed {epochs}-epoch/config/fraction plan; no follow-up search based on curves in this run"}
    write_json(destination / "plan.json", plan)
    started = time.perf_counter()
    torch.set_num_threads(cpu_threads)
    torch.use_deterministic_algorithms(True)
    rows, audits = [], []
    with threadpool_limits(limits=cpu_threads):
        for kind in ("direct", "density_mass"):
            for outer in range(5):
                fit, val = np.flatnonzero(folds != outer), np.flatnonzero(folds == outer)
                subsets = nested_training_subsets(fit, fractions, seed=subset_seed+outer)
                jobs = [(name, config, 1.0) for name, config in configs.items()]
                jobs += [("deep_dropout", configs["deep_dropout"], fraction)
                         for fraction in fractions if fraction != 1.0]
                for name, config, fraction in jobs:
                    selected = subsets[fraction]
                    if set(ids[selected]) & set(ids[val]):
                        raise ValueError("Training subset overlaps validation")
                    fitted, history, states, predictions = train_curve_model(
                        kind, x[selected], y[selected], x[val], y[val], config,
                        seed=seed+outer*100+50, epochs=epochs, checkpoints=checkpoints)
                    for row in history:
                        row.update(kind=kind, variant=name, training_fraction=fraction,
                                   outer_fold=outer, fit_count=len(selected))
                        rows.append(row)
                    stem = f"fold_{outer}_fraction_{fraction:g}"
                    model_path = paths.local / "models/regularization_study" / kind / name / (stem+".joblib")
                    model_path.parent.mkdir(parents=True, exist_ok=True)
                    joblib.dump({"model": fitted, "checkpoint_states": states,
                                 "fit_dish_ids": ids[selected], "validation_dish_ids": ids[val],
                                 "outer_fold": outer, "training_fraction": fraction}, model_path)
                    prediction_path = paths.features / "regularization_study" / kind / name / (stem+".npz")
                    prediction_path.parent.mkdir(parents=True, exist_ok=True)
                    arrays = {f"{split}_nutrients_epoch_{epoch}": pred
                              for epoch, splits in predictions.items() for split, pred in splits.items()}
                    np.savez_compressed(prediction_path, fit_dish_ids=ids[selected],
                                        validation_dish_ids=ids[val], checkpoint_epochs=np.asarray(checkpoints),
                                        **arrays)
                    audits.append({"kind": kind, "variant": name, "outer_fold": outer,
                                   "training_fraction": fraction, "fit_count": len(selected),
                                   "validation_count": len(val),
                                   "model_path": str(model_path.relative_to(paths.root).as_posix()),
                                   "model_sha256": sha256_file(model_path),
                                   "prediction_path": str(prediction_path.relative_to(paths.root).as_posix()),
                                   "prediction_sha256": sha256_file(prediction_path)})
                    last = history[-1]
                    print(f"{kind} fold={outer} {name} fraction={fraction:g} n={len(selected)} "
                          f"epoch={epochs} dev_calorie_mae={last['calories_mae']:.2f}", flush=True)
                pd.DataFrame(rows).to_csv(destination / "epoch_metrics.csv", index=False, float_format="%.8f")
                write_json(paths.local / "regularization_study/progress.json", {
                    "completed_fits": len(audits), "last_kind": kind, "last_outer_fold": outer})
    detail = pd.DataFrame(rows)
    summary = summarize_curves(detail)
    summary.to_csv(destination / "curve_summary.csv", index=False, float_format="%.8f")
    checkpoint_rows = summary.loc[summary.epoch.isin(checkpoints)]
    checkpoint_rows.to_csv(destination / "checkpoint_metrics.csv", index=False, float_format="%.8f")
    comparisons = []
    for (kind, fraction, epoch, split), part in checkpoint_rows.groupby(
            ["kind", "training_fraction", "epoch", "evaluation_split"]):
        indexed = part.set_index("variant")
        for left, right, change in (("single128", "deep128_64", "depth"),
                                     ("deep128_64", "deep_dropout", "dropout"),
                                     ("deep_dropout", "deep_dropout_l2weak", "weaker_l2"),
                                     ("deep_dropout", "deep_dropout_l2strong", "stronger_l2")):
            if left not in indexed.index or right not in indexed.index:
                continue
            comparisons.append({"kind": kind, "training_fraction": fraction, "epoch": epoch,
                                 "evaluation_split": split, "change": change,
                                 "from_variant": left, "to_variant": right,
                                 **{metric+"_difference": float(indexed.loc[right, metric]-indexed.loc[left, metric])
                                    for metric in METRIC_COLUMNS}})
    pd.DataFrame(comparisons).to_csv(destination / "single_factor_comparisons.csv", index=False, float_format="%.8f")
    report = {**plan, "completed_fits": len(audits), "cohort_count": len(ids),
              "curve_row_count": len(detail), "cpu_threads": cpu_threads,
              "checkpoints_use_predicted_mass": True,
              "model_audit": audits, "runtime_seconds": round(time.perf_counter()-started, 3),
              "environment": {package: importlib.metadata.version(package)
                              for package in ("torch", "numpy", "pandas", "scikit-learn")}}
    write_json(destination / "summary.json", report)
    return report
