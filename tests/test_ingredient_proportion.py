"""Physical allocation constraints and train-only proportion modeling."""
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from nutrition5k.ingredient_proportion import (
    IngredientProportionModel, allocate_mass, normalize_share_scores, shares_from_mass,
)
from nutrition5k.project_paths import ProjectPaths


def test_shares_use_ingredient_sum_and_allocate_only_predicted_total():
    shares = shares_from_mass([[200, 100], [50, 50]])
    np.testing.assert_allclose(shares, [[2/3, 1/3], [.5, .5]])
    allocated = allocate_mass(shares, [300, 80])
    np.testing.assert_allclose(allocated, [[200, 100], [40, 40]])
    np.testing.assert_allclose(allocated.sum(axis=1), [300, 80])


def test_negative_scores_unseen_classes_and_empty_rows_have_train_only_fallbacks():
    prior = [.25, .75, 0]
    shares = normalize_share_scores([[1, 3, 100], [-2, -3, 8]], prior)
    np.testing.assert_allclose(shares, [[.25, .75, 0], [.25, .75, 0]])
    weighted = normalize_share_scores([[1, 1, 2], [-1, -1, 4], [2, 1, 0]], prior,
                                       [[.9, .1, 1], [.5, 0, 1], [0, 0, 0]])
    np.testing.assert_allclose(weighted, [[.9, .1, 0], [1, 0, 0], [.25, .75, 0]])
    np.testing.assert_allclose(weighted.sum(axis=1), 1)


@pytest.mark.parametrize("mass", [[[0, 0]], [[-1, 2]], [[np.nan, 1]]])
def test_invalid_proportion_training_mass_is_rejected(mass):
    with pytest.raises(ValueError):
        shares_from_mass(mass)


def test_probability_weighting_changes_allocation_without_changing_total():
    features = np.zeros((4, 1))
    masses = np.tile([10, 10, 0], (4, 1))
    probabilities = np.tile([.5, .5, 0], (4, 1))
    model = IngredientProportionModel(probability_weighting=True).fit(features, masses, probabilities)
    prior_before = model.training_share_prior_.copy()
    pred = model.predict([[1000]], [[.9, .1, 1]])
    np.testing.assert_allclose(pred, [[.9, .1, 0]])
    np.testing.assert_allclose(allocate_mass(pred, [300]), [[270, 30, 0]])
    np.testing.assert_array_equal(model.training_share_prior_, prior_before)
    assert model.model_.named_steps["standardscaler"].n_samples_seen_ == 4


@pytest.mark.parametrize("shares,total", [([[.2, .3]], [100]), ([[.5, .5]], [-1]),
                                           ([[np.nan, .5]], [1])])
def test_invalid_weight_allocation_is_rejected(shares, total):
    with pytest.raises(ValueError):
        allocate_mass(shares, total)


def test_full_proportion_runner_shares_mass_and_isolates_validation_rows(tmp_path, monkeypatch):
    import nutrition5k.ingredient_proportion as module
    paths = ProjectPaths(tmp_path)
    paths.processed.mkdir(parents=True)
    paths.features.mkdir(parents=True)
    ids = np.asarray([f"dish_{i}" for i in range(10)])
    folds = np.arange(10) % 5
    cohort = pd.DataFrame({"dish_id": ids, "validation_fold": folds,
                           "group_id": [f"day_{i}" for i in range(10)]})
    cohort_path = tmp_path / "cohort.csv"
    cohort.to_csv(cohort_path, index=False)
    x = np.arange(10, dtype=float).reshape(-1, 1)
    presence = np.column_stack((np.arange(10) % 2 == 0, np.arange(10) % 2 == 1)).astype(int)
    masses = presence * [10, 20]
    ingredients = np.asarray(["one", "two"])
    nutrient_table = np.asarray([[1, .1, .2, .3], [2, .2, .3, .4]])
    nutrition = masses @ nutrient_table
    targets = np.column_stack((nutrition[:, 0], masses.sum(axis=1), nutrition[:, 1:]))
    targets[0, 1] += 2  # Ingredient sums can differ from the original total-mass annotation.
    np.savez(paths.processed / "supervision.npz", dish_ids=ids, splits=["train"] * 10,
             ingredient_ids=ingredients, ingredient_presence=presence, ingredient_mass_g=masses)
    (paths.processed / "ingredient_vocabulary.json").write_text(json.dumps([
        {"ingredient_id": key, "nutrition_per_g": value.tolist()}
        for key, value in zip(ingredients, nutrient_table)]), encoding="utf-8")
    feature_source = paths.features / "train_resnet18.npz"
    feature_source.write_bytes(b"train-only feature loader stub")
    monkeypatch.setattr(module, "load_cohort_and_training_features",
                        lambda *args: (cohort, x, targets, feature_source))
    for outer in range(5):
        summary = tmp_path / f"result/ingredient_presence/fold_{outer}/summary.json"
        summary.parent.mkdir(parents=True)
        summary.write_text("{}", encoding="utf-8")

    def fake_outer_fold(paths, cohort, ingredients, outer, **kwargs):
        return np.full(((folds == outer).sum(), 2), .5), {"sha256": {"probabilities": "stub"}}

    monkeypatch.setattr(module, "load_presence_fold", fake_outer_fold)
    actual_cross_fit = module.cross_fit_presence
    visited = []

    def guarded_cross_fit(features, labels, groups, **kwargs):
        outer = len(visited)
        np.testing.assert_array_equal(features[:, 0], x[folds != outer, 0])
        np.testing.assert_array_equal(labels, presence[folds != outer])
        visited.append(outer)
        return actual_cross_fit(features, labels, groups, **kwargs)

    monkeypatch.setattr(module, "cross_fit_presence", guarded_cross_fit)
    report = module.run_proportion_validation(paths, cohort_path, inner_folds=2)
    assert visited == list(range(5))
    assert report["official_test_rows_used"] is False
    assert report["mass_head_shared_across_all_new_methods"] is True
    assert report["max_ingredient_vs_total_label_difference_g"] == 2
    with np.load(paths.features / "ingredient_proportion/oof.npz", allow_pickle=False) as saved:
        assert saved["dish_ids"].tolist() == ids.tolist()
        assert saved["validation_fold"].tolist() == folds.tolist()
        for name, _, _ in module.PROPORTION_VARIANTS:
            np.testing.assert_allclose(saved[name + "_shares"].sum(axis=1), 1)
            np.testing.assert_allclose(saved[name + "_mass_g"].sum(axis=1), saved["predicted_total_mass_g"])
        for outer in range(5):
            bundle = joblib.load(paths.local / f"models/ingredient_proportion/fold_{outer}.joblib")
            assert bundle["fit_dish_ids"].tolist() == ids[folds != outer].tolist()
            mass_pred = np.maximum(bundle["total_model"].predict(x[folds == outer]), 0)
            np.testing.assert_allclose(mass_pred, saved["predicted_total_mass_g"][folds == outer])
            expected_prior = shares_from_mass(masses[folds != outer]).mean(axis=0)
            for model in bundle["proportion_models"].values():
                np.testing.assert_allclose(model.training_share_prior_, expected_prior)
    for name in ("density_shared_mass", *(name for name, _, _ in module.PROPORTION_VARIANTS)):
        output = pd.read_csv(tmp_path / f"result/ingredient_proportion/{name}/validation_predictions.csv")
        assert output.dish_id.tolist() == ids.tolist()
        assert output.validation_fold.tolist() == folds.tolist()
        assert (output.filter(like="pred_").to_numpy() >= 0).all()
