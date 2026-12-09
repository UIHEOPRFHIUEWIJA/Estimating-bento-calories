"""Freeze train-only selections before the first held-out test evaluation."""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import json
import re
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
from threadpoolctl import threadpool_limits

from .a_validation import load_cohort_and_training_features
from .evaluation import NUTRIENTS
from .head_comparison import (
    NNConfig, fit_nn, nutrition_from_outputs, regression_targets, standardized_nutrient_mae,
)
from .project_paths import ProjectPaths, sha256_file, write_json


MODEL_NAMES = ("ridge_direct", "nn_direct", "ridge_density_mass", "nn_density_mass")
TARGET_NAMES = ("calories", "mass_g", "fat_g", "carb_g", "protein_g")


def load_test_features(paths, cohort_path, train_ids):
    """Call only after final choices and training-only fitted models are saved."""
    cohort = pd.read_csv(cohort_path, dtype={"dish_id": str, "split": str})
    if cohort.dish_id.isna().any() or cohort.dish_id.duplicated().any():
        raise ValueError("Invalid trusted cohort IDs")
    test = cohort.loc[cohort.split.eq("test")].copy()
    if len(test) != 506 or set(test.dish_id) & set(train_ids):
        raise ValueError("Unexpected test cohort size or train/test overlap")
    source = paths.features / "test_resnet18.npz"
    with np.load(source, allow_pickle=False) as data:
        ids = data["dish_ids"].astype(str)
        x, y = data["features"], data["targets"]
        names = tuple(data["target_names"].astype(str))
    if (ids.ndim != 1 or len(ids) != 506 or len(set(ids)) != len(ids)
            or set(ids) != set(test.dish_id) or x.shape != (506, 512)
            or y.shape != (506, 5) or names != TARGET_NAMES):
        raise ValueError("Test feature IDs, shape or target order do not match trusted cohort")
    if not np.isfinite(x).all() or not np.isfinite(y).all() or (y < 0).any() or (y[:, 1] <= 0).any():
        raise ValueError("Nonfinite test features/targets or invalid nutrition/mass labels")
    lookup = {dish: i for i, dish in enumerate(ids)}
    index = np.asarray([lookup[dish] for dish in test.dish_id])
    return test, x[index].astype(float), y[index].astype(float), source


def select_on_fixed_folds(x, y, folds, configs, alphas, *, seed=42):
    """Choose each family's settings on existing train folds; never accepts test data."""
    x, y, folds = np.asarray(x), np.asarray(y), np.asarray(folds)
    if (folds.shape != (len(x),) or set(folds.tolist()) != set(range(5))
            or len(y) != len(x) or not configs or not alphas):
        raise ValueError("Expected aligned training rows, fixed folds 0..4 and candidates")
    choices, rows = {}, []
    for kind in ("direct", "density_mass"):
        for family, candidates in (("ridge", alphas), ("nn", configs)):
            name = f"{family}_{kind}"
            rankings = []
            for candidate, setting in enumerate(candidates):
                scores, best_epochs = [], []
                for fold in range(5):
                    fit, val = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
                    if family == "ridge":
                        model = make_pipeline(StandardScaler(), Ridge(alpha=setting))
                        model.fit(x[fit], regression_targets(kind, y[fit]))
                        prediction = nutrition_from_outputs(kind, model.predict(x[val]))
                        score = standardized_nutrient_mae(prediction, y[val], y[fit])
                        extra = {"alpha": float(setting)}
                    else:
                        model = fit_nn(kind, x[fit], y[fit], setting, seed=seed+fold,
                                       validation=(x[val], y[val]))
                        score = model.best_validation_score
                        best_epochs.append(model.best_epoch)
                        extra = {**asdict(setting), "best_epoch": model.best_epoch,
                                 "epochs_run": model.epochs_run, "seed": seed+fold}
                    scores.append(float(score))
                    rows.append({"model": name, "candidate": candidate, "validation_fold": fold,
                                 "fit_count": len(fit), "validation_count": len(val),
                                 "standardized_mae": float(score), **extra})
                epochs = max(1, int(np.floor(np.median(best_epochs)+.5))) if best_epochs else None
                rankings.append((float(np.mean(scores)), candidate, epochs))
                print(f"select {name} candidate={candidate} CV={np.mean(scores):.5f}", flush=True)
            score, winner, epochs = min(rankings)
            choice = {"kind": kind, "family": family, "candidate": winner,
                      "cv_standardized_mae": score}
            if family == "ridge":
                choice["alpha"] = float(alphas[winner])
            else:
                choice.update(config=asdict(configs[winner]), refit_epochs=epochs, refit_seed=seed+50)
            choices[name] = choice
    return choices, rows


def metric_rows(model, split, truth, prediction):
    truth, prediction = np.asarray(truth), np.asarray(prediction)
    if (truth.ndim != 2 or truth.shape[1] != 5 or not len(truth)
            or prediction.shape != (len(truth), 4) or not np.isfinite(truth).all()
            or not np.isfinite(prediction).all()):
        raise ValueError("Expected finite aligned nutrient truth and predictions")
    rows = []
    for j, (target, unit, index) in enumerate(NUTRIENTS):
        actual, pred = truth[:, index], prediction[:, j]
        error = pred-actual
        denom = float(np.sum((actual-actual.mean())**2))
        rows.append({"model": model, "split": split, "target": target, "unit": unit,
                     "n": len(truth), "mae": float(np.abs(error).mean()),
                     "rmse": float(np.sqrt(np.mean(error**2))), "mean_error": float(error.mean()),
                     "median_absolute_error": float(np.median(np.abs(error))),
                     "p90_absolute_error": float(np.quantile(np.abs(error), .9)),
                     "r2": float(1-np.sum(error**2)/denom) if denom > 0 else None})
    return rows


def density_error_tables(model, truth, raw_outputs):
    """Algebraic attribution and truth-substitution diagnostics, never model scores."""
    y = np.asarray(truth, dtype=float)
    raw = np.asarray(raw_outputs, dtype=float)
    # Reuse prediction contract checks before computing diagnostic-only oracle outputs.
    deployed = nutrition_from_outputs("density_mass", raw)
    regression_targets("density_mass", y)
    if len(raw) != len(y):
        raise ValueError("Unaligned density diagnostic rows")
    raw = np.maximum(raw, 0)
    mass, pred_mass = y[:, 1], raw[:, 0]
    summary, detail = [], []
    for j, (target, _, index) in enumerate(NUTRIENTS):
        density, pred_density = y[:, index]/mass, raw[:, j+1]
        mass_term = density*(pred_mass-mass)
        density_term = mass*(pred_density-density)
        interaction = (pred_mass-mass)*(pred_density-density)
        error = deployed[:, j]-y[:, index]
        if not np.allclose(mass_term+density_term+interaction, error, rtol=1e-10, atol=1e-8):
            raise ValueError("Density error decomposition failed")
        summary.append({"model": model, "target": target, "n": len(y),
                        "deployed_mae": float(np.abs(error).mean()),
                        "oracle_true_mass_mae": float(np.abs(mass*pred_density-y[:, index]).mean()),
                        "oracle_true_density_mae": float(np.abs(pred_mass*density-y[:, index]).mean()),
                        "mass_term_mean": float(mass_term.mean()),
                        "density_term_mean": float(density_term.mean()),
                        "interaction_term_mean": float(interaction.mean()),
                        "mass_term_mean_absolute": float(np.abs(mass_term).mean()),
                        "density_term_mean_absolute": float(np.abs(density_term).mean()),
                        "interaction_term_mean_absolute": float(np.abs(interaction).mean()),
                        "mass_mae_g": float(np.abs(pred_mass-mass).mean()),
                        "density_mae_per_g": float(np.abs(pred_density-density).mean())})
        detail.extend({"model": model, "row_index": i, "target": target,
                       "mass_term": float(mass_term[i]), "density_term": float(density_term[i]),
                       "interaction_term": float(interaction[i]), "error": float(error[i]),
                       "true_mass_g": float(mass[i]), "pred_mass_g": float(pred_mass[i]),
                       "true_density": float(density[i]), "pred_density": float(pred_density[i])}
                      for i in range(len(y)))
    return summary, detail


def run_final_test(paths=None, *, experiment_name="final_test"):
    if not isinstance(experiment_name, str) or not re.fullmatch(r"[A-Za-z0-9_]+", experiment_name):
        raise ValueError("Experiment name must be a plain alphanumeric/underscore directory name")
    paths = paths or ProjectPaths()
    destination = paths.root / "result" / experiment_name
    # Preserve the first evaluation and its pre-test decisions on accidental reruns.
    if (destination / "frozen_choices.json").exists() or (destination / "summary.json").exists():
        raise FileExistsError("Final-test choices already frozen; preserve this evaluation")
    started = time.perf_counter()
    cohort_path = paths.root / "docs/provenance/week1/cohort.csv"
    grid_path = paths.root / "result/head_tuning/search_plan.json"
    grid = json.loads(grid_path.read_text(encoding="utf-8"))
    configs = tuple(NNConfig(**row) for row in grid["nn_grid"])
    alphas = tuple(grid["ridge_alpha_grid"])
    train, x, y, train_source = load_cohort_and_training_features(paths, cohort_path)
    train_ids, folds = train.dish_id.to_numpy(str), train.validation_fold.to_numpy(int)
    boundaries = {"calories": np.quantile(y[:, 0], [.25, .5, .75]).tolist(),
                  "mass_g": np.quantile(y[:, 1], [.25, .5, .75]).tolist()}
    plan = {"created_at_utc": datetime.now(timezone.utc).isoformat(),
            "scope": "First held-out test evaluation of four prespecified training-only fitted heads",
            "experiment_name": experiment_name,
            "models": list(MODEL_NAMES), "nn_grid": [asdict(c) for c in configs],
            "ridge_alpha_grid": list(alphas), "seed": 42, "cpu_threads": 2,
            "training_count": len(train), "fixed_training_folds": list(range(5)),
            "date_effects_analyzed": False, "backbone_frozen": True,
            "selection_criterion": "Mean of five fold-specific four-nutrient standardized MAEs",
            "nn_epoch_rule": "Rounded median of winning candidate's five best training-CV epochs",
            "test_access_rule": "Load test features/labels only after all four final models and frozen choices saved",
            "stopping_rule": "Report all four prespecified models; no test-based tuning or winner selection",
            "subgroup_boundaries_from_training_only": boundaries,
            "input_sha256": {"training_features": sha256_file(train_source),
                             "cohort": sha256_file(cohort_path), "existing_grid": sha256_file(grid_path)}}
    write_json(destination / "plan.json", plan)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    bundles, audits, train_raw = {}, [], {}
    with threadpool_limits(limits=2):
        choices, search = select_on_fixed_folds(x, y, folds, configs, alphas)
        pd.DataFrame(search).to_csv(destination / "train_cv_search.csv", index=False, float_format="%.8f")
        for name in MODEL_NAMES:
            choice = choices[name]
            if choice["family"] == "ridge":
                model = make_pipeline(StandardScaler(), Ridge(alpha=choice["alpha"]))
                model.fit(x, regression_targets(choice["kind"], y))
                train_raw[name] = model.predict(x)
            else:
                model = fit_nn(choice["kind"], x, y, NNConfig(**choice["config"]),
                               seed=choice["refit_seed"], epochs=choice["refit_epochs"])
                train_raw[name] = model.predict_raw(x)
            bundle = {"model": model, "choice": choice, "fit_dish_ids": train_ids}
            model_path = paths.local / "models" / experiment_name / f"{name}.joblib"
            model_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(bundle, model_path)
            audits.append({"model": name, "path": model_path.relative_to(paths.root).as_posix(),
                           "sha256": sha256_file(model_path)})
            bundles[name] = bundle
        frozen = {"frozen_at_utc": datetime.now(timezone.utc).isoformat(),
                  "choices": choices, "model_audit": audits,
                  "all_four_models_fitted_before_test_access": True,
                  "official_test_features_loaded": False, "official_test_labels_loaded": False}
        write_json(destination / "frozen_choices.json", frozen)
        # This is the first test access in the runner. Nothing below fits or selects a model.
        test, xt, yt, test_source = load_test_features(paths, cohort_path, train_ids)
        metrics, frames, diagnostic_rows, component_rows = [], [], [], []
        for name in MODEL_NAMES:
            choice, model = choices[name], bundles[name]["model"]
            test_raw = model.predict(xt) if choice["family"] == "ridge" else model.predict_raw(xt)
            for split, ids, actual, raw in (("train", train_ids, y, train_raw[name]),
                                            ("test", test.dish_id.to_numpy(str), yt, test_raw)):
                prediction = nutrition_from_outputs(choice["kind"], raw)
                metrics.extend(metric_rows(name, split, actual, prediction))
                frame = pd.DataFrame({"dish_id": ids, "split": split, "model": name,
                                      "true_mass_g": actual[:, 1]})
                for j, (target, _, index) in enumerate(NUTRIENTS):
                    frame[f"true_{target}"] = actual[:, index]
                    frame[f"pred_{target}"] = prediction[:, j]
                if choice["kind"] == "density_mass":
                    nonnegative = np.maximum(raw, 0)
                    frame["pred_mass_g"] = nonnegative[:, 0]
                    for j, (target, _, index) in enumerate(NUTRIENTS):
                        frame[f"true_{target}_per_g"] = actual[:, index]/actual[:, 1]
                        frame[f"pred_{target}_per_g"] = nonnegative[:, j+1]
                    if split == "test":
                        summaries, details = density_error_tables(name, actual, raw)
                        diagnostic_rows.extend(summaries)
                        component_rows.extend({**row, "dish_id": ids[row["row_index"]]} for row in details)
                frames.append(frame)
    metrics = pd.DataFrame(metrics)
    predictions = pd.concat(frames, ignore_index=True)
    metrics.to_csv(destination / "metrics.csv", index=False, float_format="%.8f")
    predictions.to_csv(destination / "predictions.csv", index=False, float_format="%.8f")
    pd.DataFrame(diagnostic_rows).to_csv(destination / "density_diagnostics.csv", index=False, float_format="%.8f")
    pd.DataFrame(component_rows).to_csv(destination / "density_components.csv", index=False, float_format="%.8f")
    previous = pd.read_csv(paths.root / "result/head_tuning/validation_metrics.csv")
    previous.loc[previous.model.isin(MODEL_NAMES)].to_csv(destination / "prior_oof_metrics.csv", index=False)
    subgroups, worst = [], []
    test_rows = predictions.loc[predictions.split.eq("test")].copy()
    test_rows["calorie_error"] = test_rows.pred_calories-test_rows.true_calories
    test_rows["absolute_calorie_error"] = test_rows.calorie_error.abs()
    for name, part in test_rows.groupby("model", sort=True):
        for variable, edges in boundaries.items():
            labels = pd.cut(part[f"true_{variable}"], [-np.inf, *edges, np.inf],
                            labels=["Q1_low", "Q2", "Q3", "Q4_high"])
            for label, group in part.groupby(labels, observed=True):
                subgroups.append({"model": name, "grouping_variable": variable, "group": str(label),
                                  "n": len(group), "calories_mae": float(group.absolute_calorie_error.mean()),
                                  "calories_mean_error": float(group.calorie_error.mean()),
                                  "mean_true_calories": float(group.true_calories.mean())})
        worst.append(part.sort_values("absolute_calorie_error", ascending=False, kind="stable").head(10))
    pd.DataFrame(subgroups).to_csv(destination / "subgroup_metrics.csv", index=False, float_format="%.8f")
    pd.concat(worst, ignore_index=True).to_csv(destination / "top_errors.csv", index=False, float_format="%.8f")
    report = {**plan, "completed_at_utc": datetime.now(timezone.utc).isoformat(),
              "official_test_features_loaded": True, "official_test_rows_evaluated": len(test),
              "official_test_used_for_selection_or_fit": False, "post_test_tuning_performed": False,
              "choices": choices, "metrics": metrics.to_dict(orient="records"), "model_audit": audits,
              "test_features_sha256": sha256_file(test_source), "frozen_choices_sha256": sha256_file(destination / "frozen_choices.json"),
              "test_id_alignment": "Exactly matched to trusted cohort and reordered by dish_id",
              "signed_error_definition": "prediction minus truth; positive overestimation",
              "diagnostic_truth_substitution": "Oracle only; not deployable model performance or causal attribution",
              "prior_oof_scope": "Earlier nested CV fits; different fitted models and training sizes from final train/test fits",
              "generalization_scope": "Held-out subset under current Nutrition5k image conditions; not an external phone-photo validation",
              "runtime_seconds": round(time.perf_counter()-started, 3)}
    write_json(destination / "summary.json", report)
    return report
