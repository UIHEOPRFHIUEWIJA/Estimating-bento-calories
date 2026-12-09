"""Fixed-budget diagnostics must not select models from outer validation labels."""
from copy import deepcopy

import joblib
import numpy as np
import pandas as pd
import pytest
import torch

from nutrition5k.head_comparison import NNConfig, regression_targets
from nutrition5k.project_paths import ProjectPaths
from nutrition5k.regularization_study import (
    METRIC_COLUMNS, nested_training_subsets, summarize_curves, train_curve_model,
)


def toy_targets(n):
    index = np.arange(n, dtype=float)
    return np.column_stack((100+index*10, 50+index*5, 5+index, 10+index, 8+index))


def test_training_subsets_are_deterministic_nested_and_contain_only_fit_rows():
    fit = np.asarray([90, 2, 40, 7, 31, 5, 65, 11, 101, 19, 67, 13])
    original = fit.copy()
    fractions = (.25, .5, .75, 1.0)
    first = nested_training_subsets(fit, fractions, seed=123)
    second = nested_training_subsets(fit, fractions, seed=123)
    assert list(first) == list(fractions)
    previous = set()
    for fraction in fractions:
        np.testing.assert_array_equal(first[fraction], second[fraction])
        assert len(first[fraction]) == max(1, int(np.floor(len(fit)*fraction)))
        assert len(set(first[fraction])) == len(first[fraction])
        assert previous <= set(first[fraction]) <= set(fit)
        previous = set(first[fraction])
    np.testing.assert_array_equal(first[1.0], fit)
    np.testing.assert_array_equal(fit, original)
    first[1.0][0] = -999
    np.testing.assert_array_equal(fit, original)


@pytest.mark.parametrize("fit,fractions", [([1, 1], (.5, 1.0)),
                                           ([1, 2], (.5, .5, 1.0)),
                                           ([1, 2], (1.0, .5)),
                                           ([1, 2], (0, 1.0)),
                                           ([1, 2], (.5, 1.1))])
def test_invalid_training_subset_specifications_are_rejected(fit, fractions):
    with pytest.raises(ValueError):
        nested_training_subsets(fit, fractions)


@pytest.mark.parametrize("kind", ["direct", "density_mass"])
def test_fixed_training_is_invariant_to_changed_validation_labels(kind):
    torch.set_num_threads(1)
    x = np.arange(24, dtype=float).reshape(8, 3)
    y = toy_targets(8)
    x_val = np.arange(9, dtype=float).reshape(3, 3)+1000
    y_val = toy_targets(3)
    config = NNConfig(hidden_dim=8, second_hidden_dim=4, dropout=.3, batch_size=4)
    first, history, states, predictions = train_curve_model(
        kind, x, y, x_val, y_val, config, seed=17, epochs=3, checkpoints=(1, 3))
    changed, changed_history, changed_states, changed_predictions = train_curve_model(
        kind, x, y, x_val, y_val*10, config, seed=17, epochs=3, checkpoints=(1, 3))

    assert first.epochs_run == changed.epochs_run == first.best_epoch == 3
    assert first.best_validation_score is None and changed.best_validation_score is None
    for key, value in first.network.state_dict().items():
        torch.testing.assert_close(value, changed.network.state_dict()[key], rtol=0, atol=0)
    for epoch in (1, 3):
        for key, value in states[epoch].items():
            torch.testing.assert_close(value, changed_states[epoch][key], rtol=0, atol=0)
        for split in ("train", "validation"):
            np.testing.assert_array_equal(predictions[epoch][split], changed_predictions[epoch][split])

    np.testing.assert_allclose(first.input_scaler.mean_, x.mean(axis=0))
    np.testing.assert_allclose(first.target_scaler.mean_, regression_targets(kind, y).mean(axis=0))
    assert first.input_scaler.n_samples_seen_ == first.target_scaler.n_samples_seen_ == 8
    before = first.input_scaler.mean_.copy()
    np.testing.assert_array_equal(first.predict(x_val), first.predict(x_val))
    np.testing.assert_array_equal(first.input_scaler.mean_, before)
    assert not first.network.training
    assert all(not layer.training for layer in first.network if isinstance(layer, torch.nn.Dropout))

    assert len(history) == 2*(3+1)
    assert [(row["epoch"], row["evaluation_split"]) for row in history] == [
        (epoch, split) for epoch in range(4) for split in ("train", "validation")]
    train_rows = [row for row in history if row["evaluation_split"] == "train"]
    changed_train_rows = [row for row in changed_history if row["evaluation_split"] == "train"]
    assert train_rows == changed_train_rows
    assert any(left["calories_mae"] != right["calories_mae"]
               for left, right in zip(history, changed_history)
               if left["evaluation_split"] == "validation")
    assert all(row["n_dishes"] == (8 if row["evaluation_split"] == "train" else 3)
               for row in history)
    assert all(np.isfinite(row[metric]) and row[metric] >= 0
               for row in history for metric in METRIC_COLUMNS)


def test_checkpoint_states_are_independent_and_reproduce_recorded_eval_predictions():
    torch.set_num_threads(1)
    x, y = np.arange(24, dtype=float).reshape(8, 3), toy_targets(8)
    config = NNConfig(hidden_dim=8, second_hidden_dim=4, dropout=.2, batch_size=4)
    fitted, history, states, predictions = train_curve_model(
        "direct", x[:6], y[:6], x[6:], y[6:], config, seed=42, epochs=3, checkpoints=(1, 3))
    assert set(states) == set(predictions) == {1, 3}
    for epoch in (1, 3):
        restored = deepcopy(fitted)
        restored.network.load_state_dict(states[epoch])
        np.testing.assert_array_equal(restored.predict(x[:6]), predictions[epoch]["train"])
        np.testing.assert_array_equal(restored.predict(x[6:]), predictions[epoch]["validation"])
    for key, final_tensor in fitted.network.state_dict().items():
        torch.testing.assert_close(states[3][key], final_tensor, rtol=0, atol=0)
        assert states[1][key].data_ptr() != states[3][key].data_ptr()
        assert states[3][key].data_ptr() != final_tensor.data_ptr()
    final_history = next(row for row in history
                         if row["epoch"] == 3 and row["evaluation_split"] == "validation")
    expected = np.abs(predictions[3]["validation"]-y[6:][:, [0, 2, 3, 4]]).mean(axis=0)
    np.testing.assert_allclose([final_history[name] for name in METRIC_COLUMNS[:4]], expected)


def curve_frame():
    base = {"kind": "direct", "variant": "reference", "training_fraction": 1.0,
            "epoch": 3, "evaluation_split": "validation"}
    rows = []
    for fold, fit_count, n_dishes, errors in [
            (0, 10, 2, [1, 2, 3, 4, .5, .6]),
            (1, 20, 6, [5, 6, 7, 8, 1.5, 1.6])]:
        rows.append({**base, "outer_fold": fold, "fit_count": fit_count,
                     "n_dishes": n_dishes, **dict(zip(METRIC_COLUMNS, errors))})
    return pd.DataFrame(rows)


def test_curve_summary_weights_by_scored_dishes_not_training_sizes():
    frame = curve_frame()
    result = summarize_curves(frame)
    assert len(result) == 1
    row = result.iloc[0]
    assert row.n_dishes == 8 and row.fold_count == 2 and row.mean_fit_count == 15
    np.testing.assert_allclose(row[list(METRIC_COLUMNS)].to_numpy(float), [4, 5, 6, 7, 1.25, 1.35])
    np.testing.assert_array_equal(frame.n_dishes, [2, 6])


def test_curve_summary_rejects_duplicate_fold_points():
    frame = curve_frame()
    with pytest.raises(ValueError, match="Duplicate curve point"):
        summarize_curves(pd.concat((frame, frame.iloc[:1]), ignore_index=True))


@pytest.mark.parametrize("column,value", [("n_dishes", 0), ("fit_count", np.nan),
                                         ("calories_mae", -1)])
def test_curve_summary_rejects_invalid_counts_or_errors(column, value):
    frame = curve_frame()
    frame.loc[0, column] = value
    with pytest.raises(ValueError):
        summarize_curves(frame)


def test_small_runner_keeps_validation_rows_out_of_all_training_subsets(tmp_path, monkeypatch):
    import nutrition5k.regularization_study as module
    paths = ProjectPaths(tmp_path)
    paths.features.mkdir(parents=True)
    ids = np.asarray([f"dish_{i}" for i in range(10)])
    folds = np.arange(10) % 5
    cohort = pd.DataFrame({"dish_id": ids, "split": "train", "validation_fold": folds})
    cohort_path = tmp_path / "docs/provenance/week1/cohort.csv"
    cohort_path.parent.mkdir(parents=True)
    cohort.to_csv(cohort_path, index=False)
    x, y = np.arange(30, dtype=float).reshape(10, 3), toy_targets(10)
    feature_source = paths.features / "train_resnet18.npz"
    feature_source.write_bytes(b"training-only loader stub; no official test features")
    monkeypatch.setattr(module, "load_cohort_and_training_features",
                        lambda *args: (cohort, x, y, feature_source))
    configs = {
        "single128": NNConfig(hidden_dim=4, batch_size=4),
        "deep_dropout": NNConfig(hidden_dim=4, second_hidden_dim=2, dropout=.2, batch_size=4),
    }
    report = module.run_regularization_study(paths, configs=configs, epochs=2,
                                              checkpoints=(1, 2), fractions=(.5, 1.0), cpu_threads=1)
    assert report["completed_fits"] == 2*5*3
    assert report["curve_row_count"] == report["completed_fits"]*2*3
    assert report["fixed_epochs"] == 2 and report["cohort_count"] == 10
    assert report["official_test_rows_used"] is False
    assert report["date_effects_analyzed"] is False
    for audit in report["model_audit"]:
        bundle = joblib.load(tmp_path / audit["model_path"])
        fit_ids, validation_ids = bundle["fit_dish_ids"], bundle["validation_dish_ids"]
        outer = audit["outer_fold"]
        assert validation_ids.tolist() == ids[folds == outer].tolist()
        assert set(fit_ids) <= set(ids[folds != outer])
        assert not set(fit_ids) & set(validation_ids)
        assert len(fit_ids) == (4 if audit["training_fraction"] == .5 else 8)
        indices = np.asarray([int(identifier.removeprefix("dish_")) for identifier in fit_ids])
        model = bundle["model"]
        np.testing.assert_allclose(model.input_scaler.mean_, x[indices].mean(axis=0))
        assert model.input_scaler.n_samples_seen_ == len(fit_ids)
        assert model.best_validation_score is None and model.epochs_run == 2
        with np.load(tmp_path / audit["prediction_path"], allow_pickle=False) as saved:
            assert saved["fit_dish_ids"].tolist() == fit_ids.tolist()
            assert saved["checkpoint_epochs"].tolist() == [1, 2]
            np.testing.assert_array_equal(model.predict(x[folds == outer]),
                                           saved["validation_nutrients_epoch_2"])
    detail = pd.read_csv(tmp_path / "result/regularization_study/epoch_metrics.csv")
    assert not detail.duplicated(["kind", "variant", "training_fraction", "outer_fold",
                                   "epoch", "evaluation_split"]).any()
    assert set(detail.epoch) == {0, 1, 2}
