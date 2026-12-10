"""Nested group-CV search selected by pooled calorie RMSE.

The official test split is never loaded. Inner probability features for fitting
the share head are cross-fitted within each inner training split.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nutrition5k.a_validation import load_cohort_and_training_features
from nutrition5k.ingredient_mass import cross_fit_presence, load_training_mass
from nutrition5k.ingredient_presence import IngredientPresenceModel
from nutrition5k.ingredient_proportion import IngredientProportionModel
from nutrition5k.project_paths import ProjectPaths, write_json

CS = (0.1, 1.0, 10.0)
ALPHAS = (100.0, 1000.0, 10000.0)


def mass_model(x, y, alpha):
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    model.fit(x, y)
    return model


def main():
    started = time.perf_counter()
    paths = ProjectPaths()
    cohort, x, targets, _ = load_cohort_and_training_features(
        paths, paths.root / "docs/provenance/week1/cohort.csv")
    ids = cohort.dish_id.to_numpy(dtype=str)
    folds = cohort.validation_fold.to_numpy(dtype=int)
    groups = cohort.group_id.to_numpy(dtype=str)
    masses, presence, ingredients = load_training_mass(paths.processed / "supervision.npz", ids)
    vocab = json.loads((paths.processed / "ingredient_vocabulary.json").read_text(encoding="utf-8"))
    assert [item["ingredient_id"] for item in vocab] == ingredients.tolist()
    nutrient_table = np.asarray([item["nutrition_per_g"] for item in vocab], dtype=float)
    truth = targets[:, [0, 2, 3, 4]]
    oof = np.full_like(truth, np.nan)
    choices, search_rows = [], []
    with threadpool_limits(limits=4):
        for outer in range(5):
            outer_fit = np.flatnonzero(folds != outer)
            outer_val = np.flatnonzero(folds == outer)
            assert not (set(groups[outer_fit]) & set(groups[outer_val]))
            candidates = {(c, ma, sa): [0.0, 0] for c in CS for ma in ALPHAS for sa in ALPHAS}
            for inner, (a, b) in enumerate(GroupKFold(n_splits=4).split(
                    x[outer_fit], groups=groups[outer_fit])):
                fit, val = outer_fit[a], outer_fit[b]
                assert not (set(groups[fit]) & set(groups[val]))
                mass_predictions = {}
                for alpha in ALPHAS:
                    mass_predictions[alpha] = np.maximum(
                        mass_model(x[fit], targets[fit, 1], alpha).predict(x[val]), 0)
                for c in CS:
                    train_p, _, _ = cross_fit_presence(
                        x[fit], presence[fit], groups[fit], n_splits=3, c=c)
                    classifier = IngredientPresenceModel(c, 2000, verbose=False).fit(
                        x[fit], presence[fit])
                    val_p = classifier.predict_proba(x[val])
                    for alpha in ALPHAS:
                        model = IngredientProportionModel(alpha, True, False).fit(
                            x[fit], masses[fit], train_p)
                        composition = model.predict(x[val], val_p) @ nutrient_table
                        for ma in ALPHAS:
                            prediction = mass_predictions[ma][:, None] * composition
                            calorie_error = prediction[:, 0] - truth[val, 0]
                            candidates[c, ma, alpha][0] += float(np.sum(calorie_error ** 2))
                            candidates[c, ma, alpha][1] += len(val)
                print(f"outer={outer} inner={inner} finished", flush=True)
            scores = {key: float(np.sqrt(squared_error / count))
                      for key, (squared_error, count) in candidates.items()}
            selected = min(scores, key=lambda key: (scores[key], key))
            for (c, ma, sa), score in sorted(scores.items()):
                search_rows.append({"outer_fold": outer, "classifier_c": c,
                                    "mass_alpha": ma, "share_alpha": sa,
                                    "inner_calories_rmse_kcal": score})
            c, ma, sa = selected
            train_p, _, _ = cross_fit_presence(
                x[outer_fit], presence[outer_fit], groups[outer_fit], n_splits=4, c=c)
            classifier = IngredientPresenceModel(c, 2000, verbose=False).fit(
                x[outer_fit], presence[outer_fit])
            val_p = classifier.predict_proba(x[outer_val])
            mass = np.maximum(mass_model(x[outer_fit], targets[outer_fit, 1], ma)
                              .predict(x[outer_val]), 0)
            share = IngredientProportionModel(sa, True, False).fit(
                x[outer_fit], masses[outer_fit], train_p).predict(x[outer_val], val_p)
            oof[outer_val] = mass[:, None] * (share @ nutrient_table)
            choices.append({"outer_fold": outer, "classifier_c": c,
                            "mass_alpha": ma, "share_alpha": sa,
                            "inner_calories_rmse_kcal": scores[selected]})
            print(f"outer={outer} selected C={c} mass={ma} share={sa}", flush=True)
    assert np.isfinite(oof).all()
    result_dir = paths.root / "result/ingredient_rmse_tuning"
    result_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(search_rows).to_csv(result_dir / "inner_search.csv", index=False)
    pd.DataFrame(choices).to_csv(result_dir / "outer_choices.csv", index=False)
    frame = pd.DataFrame({"dish_id": ids, "validation_fold": folds})
    names = ("calories", "fat_g", "carb_g", "protein_g")
    metrics = {}
    for j, name in enumerate(names):
        frame[f"actual_{name}"] = truth[:, j]
        frame[f"pred_{name}"] = oof[:, j]
        err = oof[:, j] - truth[:, j]
        metrics[name] = {"mae": float(np.mean(np.abs(err))),
                         "rmse": float(np.sqrt(np.mean(err ** 2)))}
    frame.to_csv(result_dir / "validation_predictions.csv", index=False, float_format="%.8f")
    write_json(result_dir / "summary.json", {
        "scope": "Local exploratory nested group CV on train only; no official test read",
        "post_test_development": True,
        "n_dishes": len(ids), "n_outer_folds": 5, "n_inner_folds": 4,
        "classifier_c_grid": CS, "mass_and_share_alpha_grid": ALPHAS,
        "selection_metric": "pooled calories RMSE (kcal) across inner validation predictions",
        "metrics": metrics, "outer_choices": choices,
        "runtime_seconds": time.perf_counter() - started})
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
