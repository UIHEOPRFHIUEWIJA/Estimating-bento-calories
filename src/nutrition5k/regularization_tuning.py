"""Five prespecified regularization settings with train-only nested validation."""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import importlib.metadata
import re
import time

import joblib
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from .a_validation import load_cohort_and_training_features
from .evaluation import NUTRIENTS
from .head_comparison import NNConfig, choose_nn, fit_nn, nutrition_from_outputs
from .project_paths import ProjectPaths, sha256_file, write_json


REGULARIZATION_CONFIGS = {
    "baseline": NNConfig(hidden_dim=256, second_hidden_dim=64, dropout=.2, weight_decay=.01),
    "dropout_01": NNConfig(hidden_dim=256, second_hidden_dim=64, dropout=.1, weight_decay=.01),
    "dropout_03": NNConfig(hidden_dim=256, second_hidden_dim=64, dropout=.3, weight_decay=.01),
    "l2_0003": NNConfig(hidden_dim=256, second_hidden_dim=64, dropout=.2, weight_decay=.003),
    "l2_003": NNConfig(hidden_dim=256, second_hidden_dim=64, dropout=.2, weight_decay=.03),
}
SELECTED = "inner_selected"


def validate_configs(configs):
    if "baseline" not in configs or SELECTED in configs or len(set(configs.values())) != len(configs):
        raise ValueError("Need a unique baseline and no duplicated or reserved candidates")
    base = asdict(configs["baseline"])
    fixed = set(base)-{"dropout", "weight_decay"}
    for name, config in configs.items():
        if not re.fullmatch(r"[A-Za-z0-9_]+", name):
            raise ValueError("Candidate names must be plain directory names")
        current = asdict(config)
        if any(current[key] != base[key] for key in fixed):
            raise ValueError("Only dropout or weight_decay may change")
        changed = sum(current[key] != base[key] for key in ("dropout", "weight_decay"))
        if changed != (0 if name == "baseline" else 1):
            raise ValueError("Each nonbaseline candidate must change exactly one factor")


def candidate_stopping_rules(search_rows, candidate_count):
    """Use inner scores and epochs only; external labels cannot enter this helper."""
    frame = pd.DataFrame(search_rows)
    if frame.empty or set(frame.candidate) != set(range(candidate_count)):
        raise ValueError("Missing candidate search rows")
    rules = []
    for candidate in range(candidate_count):
        part = frame.loc[frame.candidate.eq(candidate)]
        if len(part) != 4 or set(part.inner_fold) != set(range(4)):
            raise ValueError("Expected each candidate's four unique inner folds")
        values = part[["standardized_mae", "best_epoch"]].to_numpy(float)
        if not np.isfinite(values).all() or (values[:, 0] < 0).any() or (values[:, 1] < 1).any():
            raise ValueError("Invalid inner selection score or epoch")
        rules.append({"candidate": candidate, "inner_standardized_mae": float(values[:, 0].mean()),
                      "refit_epochs": max(1, int(np.floor(np.median(values[:, 1])+.5)))})
    winner = min(rules, key=lambda row: (row["inner_standardized_mae"], row["candidate"]))["candidate"]
    return rules, winner


def error_rows(kind, candidate, seed, fold, split, truth, raw):
    pred = nutrition_from_outputs(kind, raw)
    rows = []
    values = [(name, unit, truth[:, index], pred[:, j])
              for j, (name, unit, index) in enumerate(NUTRIENTS)]
    if kind == "density_mass":
        values.append(("mass_g", "g", truth[:, 1], np.maximum(raw[:, 0], 0)))
    for target, unit, actual, prediction in values:
        error = prediction-actual
        rows.append({"kind": kind, "candidate": candidate, "seed": seed, "outer_fold": fold,
                     "evaluation_split": split, "target": target, "unit": unit, "n_dishes": len(actual),
                     "mae": float(np.abs(error).mean()), "rmse": float(np.sqrt(np.mean(error**2))),
                     "mean_error": float(error.mean())})
    return rows


def summarize_errors(frame):
    keys = ["kind", "candidate", "seed", "evaluation_split", "target", "unit"]
    required = {*keys, "outer_fold", "n_dishes", "mae", "rmse", "mean_error"}
    if frame.empty or not required <= set(frame) or frame.duplicated([*keys, "outer_fold"]).any():
        raise ValueError("Need unique nonempty fold metrics")
    numeric = frame[["n_dishes", "mae", "rmse", "mean_error"]].to_numpy(float)
    if (not np.isfinite(numeric).all() or (numeric[:, 0] <= 0).any()
            or (numeric[:, 1:3] < 0).any()):
        raise ValueError("Invalid fold error values")
    rows = []
    for labels, part in frame.groupby(keys, sort=True):
        if len(part) != 5 or set(part.outer_fold) != set(range(5)):
            raise ValueError("Expected all five outer folds")
        weights = part.n_dishes.to_numpy(float)
        rows.append({**dict(zip(keys, labels)), "n_dishes": int(weights.sum()),
                     "mae": float(np.average(part.mae, weights=weights)),
                     "rmse": float(np.sqrt(np.average(part.rmse**2, weights=weights))),
                     "mean_error": float(np.average(part.mean_error, weights=weights))})
    return pd.DataFrame(rows)


def run_regularization_tuning(paths=None, *, configs=None, base_seed=42, repeat_seeds=(43, 44),
                               cpu_threads=2, experiment_name="regularization_tuning"):
    if not isinstance(experiment_name, str) or not re.fullmatch(r"[A-Za-z0-9_]+", experiment_name):
        raise ValueError("Experiment name must be a plain directory name")
    configs = REGULARIZATION_CONFIGS if configs is None else configs
    validate_configs(configs)
    seeds = (base_seed, *repeat_seeds)
    if len(set(seeds)) != len(seeds):
        raise ValueError("Initialization seeds must be unique")
    paths = paths or ProjectPaths()
    destination = paths.root / "result" / experiment_name
    if (destination / "summary.json").exists():
        raise FileExistsError("Preserve completed experiment; use a fresh experiment name")
    cohort_path = paths.root / "docs/provenance/week1/cohort.csv"
    cohort, x, y, feature_source = load_cohort_and_training_features(paths, cohort_path)
    if cohort.group_id.isna().any() or cohort.group_id.str.strip().eq("").any():
        raise ValueError("Missing training group membership")
    ids = cohort.dish_id.to_numpy(str)
    folds = cohort.validation_fold.to_numpy(int)
    groups = cohort.group_id.to_numpy(str)
    names, settings = list(configs), list(configs.values())
    plan = {"created_at_utc": datetime.now(timezone.utc).isoformat(),
            "scope": "Exploratory five-setting regularization study after the preserved first test evaluation",
            "experiment_name": experiment_name, "configs": {name: asdict(c) for name, c in configs.items()},
            "hypotheses": ["Moderate dropout or L2 may improve held-out performance; stronger is not necessarily better",
                           "A smaller training/validation gap is insufficient unless validation error improves"],
            "design": "Shared baseline; each nonbaseline candidate changes exactly one regularizer",
            "outer_folds": 5, "inner_folds": 4, "base_seed": base_seed, "refit_base_seeds": list(seeds),
            "seed_rule": "Inner: base_seed+100*outer+inner; refit: initialization_seed+100*outer+50",
            "selection_criterion": "Mean of four inner-fold standardized four-nutrient MAEs; mass not included",
            "refit_epoch_rule": "Each candidate's rounded median of its four best inner epochs",
            "early_stopping": "Shared max_epochs/patience; actual candidate refit epochs may differ",
            "selection_procedure": "Select each outer fold's candidate only from its own inner scores",
            "repeat_seed_rule": "Repeat all candidates with fixed inner choices/epochs; no retuning or best-seed selection",
            "stopping_rule": "Complete the five declared settings; no post-OOF grid additions in this run",
            "date_effects_analyzed": False, "official_test_features_loaded": False,
            "official_test_used_for_selection_or_evaluation": False,
            "previous_test_already_observed": True, "new_independent_test_claim": False,
            "train_metric_scope": "Each outer model's own training rows; each dish reused in four fits",
            "validation_metric_scope": "Five-fold OOF; every dish held out once per candidate/seed",
            "input_sha256": {"cohort": sha256_file(cohort_path), "training_features": sha256_file(feature_source)}}
    write_json(destination / "plan.json", plan)
    torch.set_num_threads(cpu_threads)
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    search_all, choices, audit, fold_rows = [], [], [], []
    raw_predictions = {(kind, name, seed): np.full((len(ids), 4 if kind == "direct" else 5), np.nan)
                       for kind in ("direct", "density_mass") for name in [*names, SELECTED] for seed in seeds}
    with threadpool_limits(limits=cpu_threads):
        for kind in ("direct", "density_mass"):
            for outer in range(5):
                fit, val = np.flatnonzero(folds != outer), np.flatnonzero(folds == outer)
                if set(groups[fit]) & set(groups[val]):
                    raise ValueError("Outer training/validation groups overlap")
                print(f"{kind} outer={outer}: inner selection of {len(settings)} settings", flush=True)
                chosen_config, chosen_epochs, _, search = choose_nn(
                    kind, x[fit], y[fit], groups[fit], settings, seed=base_seed+100*outer)
                rules, winner = candidate_stopping_rules(search, len(names))
                if settings[winner] != chosen_config or rules[winner]["refit_epochs"] != chosen_epochs:
                    raise ValueError("Inner candidate or stopping rule mismatch")
                for row in search:
                    search_all.append({**row, "kind": kind, "outer_fold": outer,
                                       "candidate_name": names[row["candidate"]]})
                for rule in rules:
                    candidate, epochs = rule["candidate"], rule["refit_epochs"]
                    name, config = names[candidate], settings[candidate]
                    choices.append({"kind": kind, "outer_fold": outer, "candidate_name": name,
                                    **rule, "selected": candidate == winner, **asdict(config)})
                    for seed in seeds:
                        model = fit_nn(kind, x[fit], y[fit], config,
                                       seed=seed+100*outer+50, epochs=epochs)
                        raw_train, raw_val = model.predict_raw(x[fit]), model.predict_raw(x[val])
                        raw_predictions[kind, name, seed][val] = raw_val
                        for split, truth, raw in (("train", y[fit], raw_train), ("validation", y[val], raw_val)):
                            measured = error_rows(kind, name, seed, outer, split, truth, raw)
                            fold_rows.extend(measured)
                            if candidate == winner:
                                fold_rows.extend({**row, "candidate": SELECTED} for row in measured)
                        if candidate == winner:
                            raw_predictions[kind, SELECTED, seed][val] = raw_val
                        model_path = paths.local / "models" / experiment_name / kind / name / f"fold_{outer}_seed_{seed}.joblib"
                        model_path.parent.mkdir(parents=True, exist_ok=True)
                        joblib.dump({"model": model, "fit_dish_ids": ids[fit], "validation_dish_ids": ids[val],
                                     "outer_fold": outer, "kind": kind, "candidate": name,
                                     "initialization_seed": seed, "refit_epochs": epochs}, model_path)
                        audit.append({"kind": kind, "candidate": name, "outer_fold": outer, "seed": seed,
                                      "model_path": model_path.relative_to(paths.root).as_posix(),
                                      "model_sha256": sha256_file(model_path)})
                write_json(paths.local / experiment_name / "progress.json", {"saved_models": len(audit),
                           "last_kind": kind, "last_outer_fold": outer, "test_loaded": False})
    fold_table = pd.DataFrame(fold_rows)
    metrics = summarize_errors(fold_table)
    fold_table.to_csv(destination / "fold_metrics.csv", index=False, float_format="%.8f")
    metrics.to_csv(destination / "metrics.csv", index=False, float_format="%.8f")
    pd.DataFrame(search_all).to_csv(destination / "inner_search.csv", index=False, float_format="%.8f")
    choice_table = pd.DataFrame(choices)
    choice_table.to_csv(destination / "candidate_choices.csv", index=False, float_format="%.8f")
    stability = metrics.groupby(["kind", "candidate", "evaluation_split", "target", "unit"]).mae.agg(
        mae_mean="mean", mae_sd="std", initialization_runs="count").reset_index()
    stability["mae_sd"] = stability.mae_sd.fillna(0)
    stability.to_csv(destination / "seed_stability.csv", index=False, float_format="%.8f")
    baseline = metrics.loc[metrics.candidate.eq("baseline")].drop(columns="candidate")
    changes = metrics.merge(baseline, on=["kind", "seed", "evaluation_split", "target", "unit", "n_dishes"],
                            suffixes=("", "_baseline"), validate="many_to_one")
    changes["mae_change"] = changes.mae-changes.mae_baseline
    changes.to_csv(destination / "baseline_comparisons.csv", index=False, float_format="%.8f")
    output = paths.features / experiment_name / "oof.npz"
    output.parent.mkdir(parents=True, exist_ok=True)
    arrays, public_frames = {}, []
    for (kind, name, seed), raw in raw_predictions.items():
        pred = nutrition_from_outputs(kind, raw)
        key = f"{kind}__{name}__seed_{seed}"
        arrays[key+"__raw"], arrays[key+"__nutrients"] = raw, pred
        if seed == base_seed:
            frame = pd.DataFrame({"dish_id": ids, "validation_fold": folds, "kind": kind, "candidate": name})
            for j, (target, _, _) in enumerate(NUTRIENTS):
                frame[f"pred_{target}"] = pred[:, j]
            public_frames.append(frame)
    np.savez_compressed(output, dish_ids=ids, validation_fold=folds, **arrays)
    pd.concat(public_frames, ignore_index=True).to_csv(destination / "primary_oof_predictions.csv", index=False, float_format="%.8f")
    report = {**plan, "cohort_count": len(ids), "feature_dim": x.shape[1], "cpu_threads": cpu_threads,
              "inner_fit_count": len(search_all), "refit_count": len(audit), "metric_row_count": len(metrics),
              "choices": choices, "model_audit": audit, "metrics": metrics.to_dict(orient="records"),
              "oof_sha256": sha256_file(output), "runtime_seconds": round(time.perf_counter()-started, 3),
              "environment": {p: importlib.metadata.version(p) for p in ("numpy", "pandas", "torch", "scikit-learn")}}
    write_json(destination / "summary.json", report)
    return report
