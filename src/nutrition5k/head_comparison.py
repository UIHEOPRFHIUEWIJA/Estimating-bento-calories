"""Compare Ridge and small NN heads on the same frozen features and grouped folds."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import importlib.metadata
from pathlib import Path
import re
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from threadpoolctl import threadpool_limits

from .a_validation import DEFAULT_ALPHAS, _choose_alpha, load_cohort_and_training_features
from .evaluation import NUTRIENTS, evaluate_validation
from .project_paths import ProjectPaths, sha256_file, write_json


@dataclass(frozen=True)
class NNConfig:
    hidden_dim: int = 64
    weight_decay: float = 0.001
    learning_rate: float = 0.001
    batch_size: int = 256
    max_epochs: int = 200
    patience: int = 20
    second_hidden_dim: int | None = None
    dropout: float = 0.0

    def __post_init__(self):
        if (self.hidden_dim < 1 or not np.isfinite(self.weight_decay) or self.weight_decay < 0
                or not np.isfinite(self.learning_rate) or self.learning_rate <= 0
                or min(self.batch_size, self.max_epochs, self.patience) < 1
                or (self.second_hidden_dim is not None and self.second_hidden_dim < 1)
                or not np.isfinite(self.dropout) or not 0 <= self.dropout < 1):
            raise ValueError("Invalid NN configuration")


DEFAULT_NN_GRID = tuple(NNConfig(hidden_dim=width, weight_decay=decay)
                        for width in (64, 128) for decay in (0.001, 0.01))


def regression_targets(kind, targets):
    y = np.asarray(targets, dtype=np.float64)
    if y.ndim != 2 or y.shape[1] != 5 or not len(y) or not np.isfinite(y).all():
        raise ValueError("Expected finite [calories, mass, fat, carb, protein] training labels")
    if (y[:, 1] <= 0).any() or (y < 0).any():
        raise ValueError("Expected positive total masses and nonnegative nutrients")
    if kind == "direct":
        return y[:, [0, 2, 3, 4]]
    if kind == "density_mass":
        return np.column_stack((y[:, 1], y[:, [0, 2, 3, 4]] / y[:, [1]]))
    raise ValueError(f"Unknown prediction kind: {kind}")


def nutrition_from_outputs(kind, outputs):
    values = np.asarray(outputs, dtype=np.float64)
    expected = 4 if kind == "direct" else 5 if kind == "density_mass" else None
    if expected is None or values.ndim != 2 or values.shape[1] != expected or not np.isfinite(values).all():
        raise ValueError("Invalid raw head outputs")
    nonnegative = np.maximum(values, 0)
    return nonnegative if kind == "direct" else nonnegative[:, [0]] * nonnegative[:, 1:]


def standardized_nutrient_mae(prediction, truth, training_targets):
    actual = np.asarray(truth, dtype=np.float64)[:, [0, 2, 3, 4]]
    scale = np.asarray(training_targets, dtype=np.float64)[:, [0, 2, 3, 4]].std(axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    if prediction.shape != actual.shape or not np.isfinite(prediction).all():
        raise ValueError("Invalid nutrition predictions for selection")
    return float(np.mean(np.mean(np.abs(prediction - actual), axis=0) / scale))


def make_network(input_dim, output_dim, hidden_dim, second_hidden_dim=None, dropout=0.0):
    layers = [nn.Linear(input_dim, hidden_dim), nn.ReLU()]
    if dropout:
        layers.append(nn.Dropout(dropout))
    final_width = hidden_dim
    if second_hidden_dim is not None:
        layers.extend([nn.Linear(hidden_dim, second_hidden_dim), nn.ReLU()])
        if dropout:
            layers.append(nn.Dropout(dropout))
        final_width = second_hidden_dim
    layers.append(nn.Linear(final_width, output_dim))
    return nn.Sequential(*layers)


@dataclass
class FittedNN:
    kind: str
    input_scaler: StandardScaler
    target_scaler: StandardScaler
    config: NNConfig
    seed: int
    network: nn.Module
    best_epoch: int
    epochs_run: int
    best_validation_score: float | None

    def predict_raw(self, features):
        transformed = self.input_scaler.transform(features).astype(np.float32)
        if not np.isfinite(transformed).all():
            raise ValueError("Nonfinite standardized NN features")
        self.network.eval()
        with torch.inference_mode():
            standardized = self.network(torch.from_numpy(transformed)).numpy()
        return self.target_scaler.inverse_transform(standardized).astype(np.float64)

    def predict(self, features):
        return nutrition_from_outputs(self.kind, self.predict_raw(features))


def fit_nn(kind, x_train, y_train, config: NNConfig, *, seed=42,
           validation=None, epochs=None):
    """Inner fit may early-stop on its held-out group; outer refit has fixed epochs."""
    if validation is not None and epochs is not None:
        raise ValueError("Choose inner validation or fixed-epoch refit, not both")
    if epochs is not None and epochs < 1:
        raise ValueError("Refit needs at least one epoch")
    x = np.asarray(x_train, dtype=np.float64)
    if x.ndim != 2 or len(x) != len(y_train) or not np.isfinite(x).all():
        raise ValueError("Expected aligned finite NN training features")
    target = regression_targets(kind, y_train)
    input_scaler = StandardScaler().fit(x)
    target_scaler = StandardScaler().fit(target)
    xt = torch.from_numpy(input_scaler.transform(x).astype(np.float32))
    yt = torch.from_numpy(target_scaler.transform(target).astype(np.float32))
    torch.manual_seed(seed)
    network = make_network(x.shape[1], target.shape[1], config.hidden_dim,
                           config.second_hidden_dim, config.dropout)
    optimizer = torch.optim.Adam(network.parameters(), lr=config.learning_rate,
                                 weight_decay=config.weight_decay)
    generator = torch.Generator().manual_seed(seed + 1)
    limit = epochs if epochs is not None else config.max_epochs
    fitted = FittedNN(kind, input_scaler, target_scaler, config, seed, network, 0, 0, None)
    best_state, best_score, best_epoch = None, float("inf"), 0
    for epoch in range(1, limit + 1):
        network.train()
        order = torch.randperm(len(xt), generator=generator)
        for start in range(0, len(xt), config.batch_size):
            indices = order[start:start + config.batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(network(xt[indices]), yt[indices])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite NN training loss")
            loss.backward()
            optimizer.step()
        if validation is not None:
            x_val, y_val = validation
            score = standardized_nutrient_mae(fitted.predict(x_val), y_val, y_train)
            if score < best_score - 1e-7:
                best_score, best_epoch = score, epoch
                best_state = {key: tensor.detach().clone() for key, tensor in network.state_dict().items()}
            if epoch - best_epoch >= config.patience:
                break
    fitted.epochs_run = epoch
    if validation is not None:
        network.load_state_dict(best_state)
        fitted.best_epoch = best_epoch
        fitted.best_validation_score = best_score
    else:
        fitted.best_epoch = epoch
    network.eval()
    return fitted


def choose_nn(kind, features, targets, groups, configs, *, seed, inner_folds=4):
    """Only outer-training rows enter this function; select config and refit length."""
    if not configs or len(set(groups)) < inner_folds:
        raise ValueError("Need configurations and enough training groups")
    splits = list(GroupKFold(inner_folds).split(features, groups=groups))
    rows, candidate_scores = [], []
    for candidate, config in enumerate(configs):
        scores, epochs = [], []
        for inner, (fit, val) in enumerate(splits):
            if set(groups[fit]) & set(groups[val]):
                raise ValueError("Inner date group leakage")
            started = time.perf_counter()
            fitted = fit_nn(kind, features[fit], targets[fit], config,
                            seed=seed + inner,
                            validation=(features[val], targets[val]))
            score = fitted.best_validation_score
            scores.append(score)
            epochs.append(fitted.best_epoch)
            rows.append({"candidate": candidate, "inner_fold": inner,
                         **asdict(config), "fit_count": len(fit), "validation_count": len(val),
                         "seed": seed + inner, "best_epoch": fitted.best_epoch,
                         "epochs_run": fitted.epochs_run, "standardized_mae": score,
                         "runtime_seconds": time.perf_counter()-started})
        average = float(np.mean(scores))
        final_epochs = max(1, int(np.floor(np.median(epochs) + .5)))
        candidate_scores.append((average, candidate, final_epochs))
        architecture = str(config.hidden_dim) + (f"-{config.second_hidden_dim}" if config.second_hidden_dim else "")
        print(f"  {kind} candidate={candidate} hidden={architecture} dropout={config.dropout:g} "
              f"decay={config.weight_decay:g} lr={config.learning_rate:g} inner_score={average:.4f} "
              f"refit_epochs={final_epochs}", flush=True)
    score, winner, refit_epochs = min(candidate_scores)
    return configs[winner], refit_epochs, score, rows


def run_head_comparison(paths: ProjectPaths | None = None,
                         cohort_path: Path | None = None, *,
                         nn_configs=DEFAULT_NN_GRID, alphas=DEFAULT_ALPHAS,
                         seed=42, cpu_threads=2, repeat_seeds=(43, 44),
                         experiment_name="head_comparison"):
    if not isinstance(experiment_name, str) or not re.fullmatch(r"[A-Za-z0-9_]+", experiment_name):
        raise ValueError("Experiment name must be a plain alphanumeric/underscore directory name")
    paths = paths or ProjectPaths()
    cohort_path = cohort_path or paths.root / "docs/provenance/week1/cohort.csv"
    started = time.perf_counter()
    torch.set_num_threads(cpu_threads)
    torch.use_deterministic_algorithms(True)
    cohort, x, y, feature_source = load_cohort_and_training_features(paths, cohort_path)
    if cohort["group_id"].isna().any() or cohort["group_id"].str.strip().eq("").any():
        raise ValueError("Missing group IDs")
    ids = cohort["dish_id"].to_numpy(dtype=str)
    folds = cohort["validation_fold"].to_numpy(dtype=int)
    groups = cohort["group_id"].to_numpy(dtype=str)
    result_dir = paths.root / "result" / experiment_name
    result_dir.mkdir(parents=True, exist_ok=True)
    raw_predictions, predictions, choices, search_rows, audits = {}, {}, [], [], []
    repeated = {f"nn_{kind}_seed_{rep}": np.full((len(ids), 4), np.nan)
                for kind in ("direct", "density_mass") for rep in repeat_seeds}
    repeated_raw = {f"nn_{kind}_seed_{rep}": np.full((len(ids), 4 if kind == "direct" else 5), np.nan)
                    for kind in ("direct", "density_mass") for rep in repeat_seeds}
    with threadpool_limits(limits=cpu_threads):
        # Warm up framework initialization outside measured head-training times.
        warm = make_network(1, 1, 1)
        opt = torch.optim.Adam(warm.parameters())
        opt.zero_grad(); warm(torch.ones(1, 1)).sum().backward(); opt.step()
        for kind in ("direct", "density_mass"):
            for family in ("ridge", "nn"):
                name = f"{family}_{kind}"
                predictions[name] = np.full((len(ids), 4), np.nan)
                raw_predictions[name] = np.full((len(ids), 4 if kind == "direct" else 5), np.nan)
                for outer in range(5):
                    fit, val = np.flatnonzero(folds != outer), np.flatnonzero(folds == outer)
                    if set(groups[fit]) & set(groups[val]):
                        raise ValueError("Outer date group leakage")
                    print(f"{name} outer={outer}: fit={len(fit)}, held_out={len(val)}", flush=True)
                    selection_started = time.perf_counter()
                    if family == "ridge":
                        alpha, score = _choose_alpha(kind, x[fit], y[fit], groups[fit], alphas)
                        selection_seconds = time.perf_counter()-selection_started
                        refit_started = time.perf_counter()
                        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
                        model.fit(x[fit], regression_targets(kind, y[fit]))
                        refit_seconds = time.perf_counter()-refit_started
                        predict_started = time.perf_counter()
                        raw_predictions[name][val] = model.predict(x[val])
                        inference_seconds = time.perf_counter()-predict_started
                        selected = {"alpha": alpha}
                        bundle = {"kind": kind, "model": model}
                    else:
                        config, epochs, score, search = choose_nn(
                            kind, x[fit], y[fit], groups[fit], nn_configs, seed=seed+outer*100)
                        selection_seconds = time.perf_counter()-selection_started
                        for row in search:
                            row.update(model=name, validation_fold=outer)
                            search_rows.append(row)
                        refit_started = time.perf_counter()
                        model = fit_nn(kind, x[fit], y[fit], config,
                                       seed=seed+outer*100+50, epochs=epochs)
                        refit_seconds = time.perf_counter()-refit_started
                        predict_started = time.perf_counter()
                        raw_predictions[name][val] = model.predict_raw(x[val])
                        inference_seconds = time.perf_counter()-predict_started
                        selected = {**asdict(config), "refit_epochs": epochs,
                                    "refit_seed": seed+outer*100+50}
                        bundle = {"kind": kind, "model": model, "repeated_models": {}}
                        for rep in repeat_seeds:
                            alternative = fit_nn(kind, x[fit], y[fit], config,
                                                 seed=rep+outer*100+50, epochs=epochs)
                            key = f"{name}_seed_{rep}"
                            repeated_raw[key][val] = alternative.predict_raw(x[val])
                            repeated[key][val] = nutrition_from_outputs(kind, repeated_raw[key][val])
                            bundle["repeated_models"][rep] = alternative
                    predictions[name][val] = nutrition_from_outputs(kind, raw_predictions[name][val])
                    choice = {"model": name, "validation_fold": outer, "fit_count": len(fit),
                              "validation_count": len(val), "inner_standardized_mae": score,
                              "selection_seconds": selection_seconds, "refit_seconds": refit_seconds,
                              "inference_seconds": inference_seconds, **selected}
                    choices.append(choice)
                    bundle.update(fit_dish_ids=ids[fit], validation_fold=outer, choice=choice)
                    model_path = paths.local / "models" / experiment_name / name / f"fold_{outer}.joblib"
                    model_path.parent.mkdir(parents=True, exist_ok=True)
                    joblib.dump(bundle, model_path)
                    audits.append({"model": name, "outer_fold": outer, "group_overlap_count": 0,
                                   "model_path": str(model_path.relative_to(paths.root).as_posix()),
                                   "model_sha256": sha256_file(model_path)})
                    write_json(paths.local / experiment_name / "progress.json", {
                        "completed_model_folds": len(choices), "total_model_folds": 20,
                        "last_completed": choice, "official_test_rows_used": False})
    truth = pd.DataFrame({"dish_id": ids, "validation_fold": folds})
    for target, _, index in NUTRIENTS:
        truth[target] = y[:, index]
    all_frames = []
    for name, pred in {**predictions, **repeated}.items():
        if pred.shape != (len(ids), 4) or not np.isfinite(pred).all() or (pred < 0).any():
            raise ValueError(f"Incomplete or invalid predictions for {name}")
        frame = pd.DataFrame({"dish_id": ids, "validation_fold": folds, "model": name})
        for j, (target, _, _) in enumerate(NUTRIENTS):
            frame[f"pred_{target}"] = pred[:, j]
        destination = result_dir / name / "validation_predictions.csv"
        destination.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(destination, index=False, float_format="%.8f")
        all_frames.append(frame)
    all_predictions = pd.concat(all_frames, ignore_index=True)
    metrics = evaluate_validation(all_predictions, truth)
    metrics.to_csv(result_dir / "validation_metrics.csv", index=False, float_format="%.8f")
    fold_metrics = []
    for outer in range(5):
        measured = evaluate_validation(all_predictions.loc[all_predictions.validation_fold == outer],
                                       truth.loc[truth.validation_fold == outer])
        measured["validation_fold"] = outer
        fold_metrics.append(measured)
    pd.concat(fold_metrics, ignore_index=True).to_csv(result_dir / "fold_metrics.csv", index=False,
                                                    float_format="%.8f")
    choice_table = pd.DataFrame(choices)
    choice_table.to_csv(result_dir / "selection_and_timing.csv", index=False, float_format="%.8f")
    pd.DataFrame(search_rows).to_csv(result_dir / "nn_inner_search.csv", index=False, float_format="%.8f")
    timing = choice_table.groupby("model")[["selection_seconds", "refit_seconds", "inference_seconds"]].sum()
    timing["selection_plus_refit_seconds"] = timing.selection_seconds + timing.refit_seconds
    timing.to_csv(result_dir / "timing_summary.csv", float_format="%.8f")
    output = paths.features / experiment_name / "oof.npz"
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, dish_ids=ids, validation_fold=folds,
                        **{name + "_raw": raw for name, raw in {**raw_predictions, **repeated_raw}.items()},
                        **{name + "_nutrients": pred for name, pred in {**predictions, **repeated}.items()})
    report = {"created_at_utc": datetime.now(timezone.utc).isoformat(),
              "scope": "Grouped nested OOF comparison of Ridge and NN heads on frozen ResNet-18 features",
              "experiment_name": experiment_name,
              "cohort_count": len(ids), "feature_dim": x.shape[1], "group_count": len(set(groups)),
              "outer_folds": 5, "inner_folds": 4, "base_seed": seed,
              "repeat_seeds_without_retuning": list(repeat_seeds),
              "cpu_threads": cpu_threads, "device": "cpu",
              "official_test_rows_used": False, "official_test_features_loaded": False,
              "backbone_frozen": True, "strict_original_paper_reproduction": False,
              "nn_architecture": "Linear(512, hidden) -> ReLU -> optional Dropout -> optional second hidden Linear/ReLU/Dropout -> Linear(output: 4 direct or 5 density-mass)",
              "nn_training_loss": "Mean squared error on train-only standardized regression targets; Adam with L2 weight decay",
              "nn_target_scaling": "Fit only within current training rows; inverse-transform before nutrition calculation",
              "nn_epoch_selection": "Inner group early stopping on standardized nutrient MAE; outer refit uses rounded median best inner epoch of winning configuration",
              "selection_criterion": "Four nutrient MAEs divided by inner-training nutrient standard deviations; average over nutrients and then four group folds",
              "nn_grid": [asdict(config) for config in nn_configs], "ridge_alpha_grid": list(alphas),
              "inference_rule": "Direct outputs clipped nonnegative; density-mass outputs clipped then predicted mass multiplied by four predicted densities",
              "timing_scope": "CPU fit and inference after feature loading; NN framework warmup and repeat-seed fits excluded from primary per-model timing; no shared encoder cost",
              "choices": choices, "metrics": metrics.to_dict(orient="records"),
              "timing": timing.reset_index().to_dict(orient="records"), "model_audit": audits,
              "input_sha256": {"cohort": sha256_file(cohort_path), "training_features": sha256_file(feature_source)},
              "prediction_sha256": sha256_file(output),
              "environment": {package: importlib.metadata.version(package)
                              for package in ("numpy", "pandas", "scikit-learn", "torch")},
              "runtime_seconds": round(time.perf_counter()-started, 3)}
    write_json(result_dir / "summary.json", report)
    return report
