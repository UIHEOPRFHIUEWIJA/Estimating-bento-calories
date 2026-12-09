"""Held-out evaluation must preserve the cohort and separate diagnostic oracles."""
from dataclasses import asdict
import json
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest

from nutrition5k.head_comparison import NNConfig
from nutrition5k.project_paths import ProjectPaths


TARGET_NAMES = np.asarray(["calories", "mass_g", "fat_g", "carb_g", "protein_g"])


def toy_targets(n):
    index = np.arange(n, dtype=float)
    return np.column_stack((100+index*10, 50+index*5, 5+index, 10+index, 8+index))


@pytest.fixture
def held_out_files(tmp_path):
    """Synthetic cohort only; never access actual project test features."""
    paths = ProjectPaths(tmp_path)
    paths.features.mkdir(parents=True)
    ids = np.asarray([f"test_dish_{i:04d}" for i in range(506)])
    cohort = pd.DataFrame({"dish_id": ["training_dish", *ids],
                           "split": ["train", *(["test"]*506)],
                           "group_id": ["train_group", *(["test_group"]*506)],
                           "validation_fold": [0, *([np.nan]*506)]})
    source = tmp_path / "cohort.csv"
    cohort.to_csv(source, index=False)
    x = np.broadcast_to(np.arange(506)[:, None], (506, 512)).astype(float).copy()
    y = toy_targets(506)
    payload = {"dish_ids": ids[::-1].copy(), "features": x[::-1].copy(),
               "targets": y[::-1].copy(), "target_names": TARGET_NAMES.copy()}
    np.savez_compressed(paths.features / "test_resnet18.npz", **payload)
    return paths, source, cohort, ids, x, y, payload


def test_test_loader_aligns_shuffled_rows_to_trusted_ids(held_out_files):
    from nutrition5k.final_test import load_test_features

    paths, source, _, ids, x, y, _ = held_out_files
    cohort, actual_x, actual_y, feature_source = load_test_features(
        paths, source, np.asarray(["training_dish"]))
    np.testing.assert_array_equal(cohort.dish_id.to_numpy(), ids)
    np.testing.assert_array_equal(actual_x, x)
    np.testing.assert_array_equal(actual_y, y)
    assert feature_source == paths.features / "test_resnet18.npz"


@pytest.mark.parametrize("defect", ["duplicate_id", "unexpected_id", "feature_width",
                                    "target_shape", "wrong_target_order", "nonfinite_feature",
                                    "nonfinite_target", "nonpositive_mass", "negative_nutrient"])
def test_test_loader_rejects_corrupt_or_mismatched_snapshot(held_out_files, defect):
    from nutrition5k.final_test import load_test_features

    paths, source, _, _, _, _, payload = held_out_files
    if defect == "duplicate_id":
        payload["dish_ids"][0] = payload["dish_ids"][1]
    elif defect == "unexpected_id":
        payload["dish_ids"][0] = "not_in_cohort"
    elif defect == "feature_width":
        payload["features"] = payload["features"][:, :-1]
    elif defect == "target_shape":
        payload["targets"] = payload["targets"][:-1]
    elif defect == "wrong_target_order":
        payload["target_names"] = TARGET_NAMES[[1, 0, 2, 3, 4]]
    elif defect == "nonfinite_feature":
        payload["features"][0, 0] = np.inf
    elif defect == "nonfinite_target":
        payload["targets"][0, 0] = np.nan
    elif defect == "nonpositive_mass":
        payload["targets"][0, 1] = 0
    else:
        payload["targets"][0, 2] = -1
    np.savez_compressed(paths.features / "test_resnet18.npz", **payload)
    with pytest.raises(ValueError):
        load_test_features(paths, source, np.asarray(["training_dish"]))


def test_test_loader_rejects_training_overlap_and_wrong_cohort_size(held_out_files):
    from nutrition5k.final_test import load_test_features

    paths, source, cohort, ids, _, _, _ = held_out_files
    with pytest.raises(ValueError):
        load_test_features(paths, source, np.asarray(["training_dish", ids[0]]))
    cohort.iloc[:-1].to_csv(source, index=False)
    with pytest.raises(ValueError):
        load_test_features(paths, source, np.asarray(["training_dish"]))


def test_reported_error_sign_is_prediction_minus_truth():
    from nutrition5k.final_test import metric_rows

    truth = toy_targets(3)
    prediction = truth[:, [0, 2, 3, 4]].copy()
    prediction[:, 0] += np.asarray([10., -4., 0.])
    rows = {row["target"]: row for row in metric_rows("example", "test", truth, prediction)}
    calories = rows["calories"]
    assert calories["mae"] == pytest.approx(14/3)
    assert calories["mean_error"] == pytest.approx(2)
    assert calories["rmse"] == pytest.approx(np.sqrt(116/3))
    assert calories["median_absolute_error"] == pytest.approx(4)
    assert calories["unit"] == "kcal"
    assert all(rows[name]["mae"] == 0 for name in ("fat_g", "carb_g", "protein_g"))


def test_density_error_identity_and_oracles_do_not_replace_deployed_prediction():
    from nutrition5k.final_test import density_error_tables

    truth = np.asarray([[200., 100., 10., 20., 15.],
                        [450., 150., 12., 30., 18.]])
    raw = np.asarray([[120., 1.5, .15, .25, .12],
                      [100., 4., .1, .15, .2]])
    summaries, detail = density_error_tables("density_example", truth, raw)
    detail = pd.DataFrame(detail)
    for index, nutrient_index in enumerate((0, 2, 3, 4)):
        target = ("calories", "fat_g", "carb_g", "protein_g")[index]
        portion = detail.loc[detail.target.eq(target)].sort_values("row_index")
        expected = raw[:, 0]*raw[:, index+1]-truth[:, nutrient_index]
        np.testing.assert_allclose(portion.error.to_numpy(), expected)
        np.testing.assert_allclose(
            (portion.mass_term+portion.density_term+portion.interaction_term).to_numpy(), expected)
    calories = next(row for row in summaries if row["target"] == "calories")
    assert calories["deployed_mae"] == pytest.approx(35)
    assert calories["oracle_true_mass_mae"] == pytest.approx(100)
    assert calories["oracle_true_density_mae"] == pytest.approx(95)


def test_density_diagnostics_match_nonnegative_inference_rule():
    from nutrition5k.final_test import density_error_tables

    truth = np.asarray([[200., 100., 10., 20., 15.]])
    raw = np.asarray([[-4., -2., .1, .2, .3]])
    summaries, detail = density_error_tables("density_example", truth, raw)
    assert all(row["pred_mass_g"] == 0 for row in detail)
    calories = next(row for row in summaries if row["target"] == "calories")
    assert calories["deployed_mae"] == 200
    calorie_detail = next(row for row in detail if row["target"] == "calories")
    assert calorie_detail["pred_density"] == 0
    assert calorie_detail["error"] == -200


def test_selection_uses_exact_frozen_fold_membership(monkeypatch):
    import nutrition5k.final_test as module

    x = np.column_stack((np.arange(20), np.arange(20)**2)).astype(float)
    y = toy_targets(20)
    folds = np.asarray([3, 1, 4, 0, 2]*4)
    calls = []

    def spy(kind, features, targets, config, *, seed, validation):
        validation_x, validation_y = validation
        train_ids = features[:, 0].astype(int)
        val_ids = validation_x[:, 0].astype(int)
        heldout = np.unique(folds[val_ids])
        assert len(heldout) == 1
        np.testing.assert_array_equal(np.sort(val_ids), np.flatnonzero(folds == heldout[0]))
        np.testing.assert_array_equal(np.sort(train_ids), np.flatnonzero(folds != heldout[0]))
        np.testing.assert_array_equal(targets, y[train_ids])
        np.testing.assert_array_equal(validation_y, y[val_ids])
        calls.append((kind, config.hidden_dim, int(heldout[0])))
        delta = 1.0/config.hidden_dim
        return SimpleNamespace(
            best_validation_score=delta, best_epoch=[2, 4, 7, 8, 9][heldout[0]], epochs_run=10,
            predict=lambda features: y[features[:, 0].astype(int)][:, [0, 2, 3, 4]]+delta)

    monkeypatch.setattr(module, "fit_nn", spy)
    choices, rows = module.select_on_fixed_folds(
        x, y, folds, [NNConfig(hidden_dim=4), NNConfig(hidden_dim=8)], [1., 10.], seed=42)
    assert set(choices) == {"ridge_direct", "nn_direct", "ridge_density_mass", "nn_density_mass"}
    assert len(calls) == 20
    for kind in ("direct", "density_mass"):
        assert choices[f"nn_{kind}"]["config"]["hidden_dim"] == 8
        assert choices[f"nn_{kind}"]["refit_epochs"] == 7
        assert choices[f"nn_{kind}"]["refit_seed"] == 92
        for width in (4, 8):
            assert {fold for call_kind, hidden, fold in calls if call_kind == kind and hidden == width} == set(range(5))
    assert len(rows) == 40


def test_runner_freezes_all_models_before_test_access_and_preserves_first_evaluation(tmp_path, monkeypatch):
    import nutrition5k.final_test as module

    train_ids = np.asarray([f"train_{i}" for i in range(10)])
    test_ids = np.asarray([f"test_{i}" for i in range(3)])
    folds = np.arange(10) % 5
    train = pd.DataFrame({"dish_id": train_ids, "validation_fold": folds})
    test = pd.DataFrame({"dish_id": test_ids})
    x = np.column_stack((np.arange(10), np.arange(10)**2)).astype(float)
    y = toy_targets(10)
    xt = np.column_stack((np.arange(3)+20, (np.arange(3)+20)**2)).astype(float)
    yt = toy_targets(3)
    config = NNConfig(hidden_dim=2, max_epochs=1, patience=1, batch_size=4)

    def selected(*args, **kwargs):
        choices = {}
        for kind in ("direct", "density_mass"):
            choices[f"ridge_{kind}"] = {"kind": kind, "family": "ridge", "candidate": 0,
                                         "cv_standardized_mae": .5, "alpha": 1.}
            choices[f"nn_{kind}"] = {"kind": kind, "family": "nn", "candidate": 0,
                                      "cv_standardized_mae": .5, "config": asdict(config),
                                      "refit_epochs": 1, "refit_seed": 92}
        return choices, [{"model": "synthetic", "validation_fold": 0, "standardized_mae": .5}]

    monkeypatch.setattr(module, "select_on_fixed_folds", selected)
    accesses = []

    def access_only_after_freeze(actual_paths, actual_cohort, fit_ids):
        frozen_path = actual_paths.root / "result/final_test/frozen_choices.json"
        assert frozen_path.is_file()
        frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
        assert frozen["official_test_features_loaded"] is False
        assert frozen["official_test_labels_loaded"] is False
        assert len(frozen["model_audit"]) == 4
        np.testing.assert_array_equal(fit_ids, train_ids)
        for audit in frozen["model_audit"]:
            bundle = joblib.load(actual_paths.root / audit["path"])
            np.testing.assert_array_equal(bundle["fit_dish_ids"], train_ids)
            model = bundle["model"]
            scaler = model.named_steps["standardscaler"] if bundle["choice"]["family"] == "ridge" else model.input_scaler
            assert scaler.n_samples_seen_ == 10
            np.testing.assert_allclose(scaler.mean_, x.mean(axis=0))
        accesses.append(True)
        return test, xt, current_test_truth, actual_paths.features / "test_resnet18.npz"

    monkeypatch.setattr(module, "load_test_features", access_only_after_freeze)
    results = []
    for case in range(2):
        current_test_truth = yt.copy()
        if case:
            current_test_truth[:, 0] += 10000
        paths = ProjectPaths(tmp_path / str(case))
        paths.features.mkdir(parents=True)
        cohort_source = paths.root / "docs/provenance/week1/cohort.csv"
        cohort_source.parent.mkdir(parents=True)
        train.to_csv(cohort_source, index=False)
        train_source = paths.features / "train_resnet18.npz"
        train_source.write_bytes(b"synthetic training source")
        (paths.features / "test_resnet18.npz").write_bytes(b"synthetic test source")
        prior = paths.root / "result/head_tuning"
        prior.mkdir(parents=True)
        (prior / "search_plan.json").write_text(
            json.dumps({"nn_grid": [asdict(config)], "ridge_alpha_grid": [1.]}), encoding="utf-8")
        pd.DataFrame([row for name in module.MODEL_NAMES
                      for row in module.metric_rows(name, "validation", y, y[:, [0, 2, 3, 4]])]).to_csv(
                          prior / "validation_metrics.csv", index=False)
        monkeypatch.setattr(module, "load_cohort_and_training_features",
                            lambda *args: (train, x, y, train_source))
        report = module.run_final_test(paths)
        assert report["official_test_rows_evaluated"] == 3
        assert report["official_test_used_for_selection_or_fit"] is False
        assert report["post_test_tuning_performed"] is False
        assert len(report["metrics"]) == 32
        predictions = pd.read_csv(paths.root / "result/final_test/predictions.csv")
        assert len(predictions) == 4*(10+3)
        assert set(predictions.loc[predictions.split.eq("test"), "dish_id"]) == set(test_ids)
        models = {audit["model"]: joblib.load(paths.root / audit["path"])["model"]
                  for audit in report["model_audit"]}
        results.append((report, predictions, models))
        with pytest.raises(FileExistsError):
            module.run_final_test(paths)
        assert len(accesses) == case+1

    first, second = results
    assert first[0]["choices"] == second[0]["choices"]
    prediction_columns = [column for column in first[1] if column.startswith("pred_")]
    pd.testing.assert_frame_equal(first[1][prediction_columns], second[1][prediction_columns])
    assert first[0]["metrics"] != second[0]["metrics"]
    for name in module.MODEL_NAMES:
        before, after = first[2][name], second[2][name]
        if name.startswith("ridge"):
            np.testing.assert_array_equal(before.named_steps["ridge"].coef_, after.named_steps["ridge"].coef_)
            np.testing.assert_array_equal(before.named_steps["standardscaler"].mean_, after.named_steps["standardscaler"].mean_)
        else:
            np.testing.assert_array_equal(before.input_scaler.mean_, after.input_scaler.mean_)
            np.testing.assert_array_equal(before.target_scaler.mean_, after.target_scaler.mean_)
            for key, value in before.network.state_dict().items():
                np.testing.assert_array_equal(value.numpy(), after.network.state_dict()[key].numpy())
