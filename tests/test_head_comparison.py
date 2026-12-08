"""Group isolation, target transformations, NN epoch selection and result contracts."""
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest
import torch

from nutrition5k.head_comparison import (
    FittedNN, NNConfig, choose_nn, fit_nn, nutrition_from_outputs, regression_targets,
    standardized_nutrient_mae,
)
from nutrition5k.project_paths import ProjectPaths


def toy_targets(n):
    index = np.arange(n, dtype=float)
    return np.column_stack((100+index*10, 50+index*5, 5+index, 10+index, 8+index))


def test_density_mass_uses_predicted_mass_and_converts_target_order():
    targets = toy_targets(2)
    encoded = regression_targets("density_mass", targets)
    np.testing.assert_allclose(encoded[:, 0], targets[:, 1])
    np.testing.assert_allclose(encoded[:, 1:], targets[:, [0, 2, 3, 4]] / targets[:, [1]])
    np.testing.assert_allclose(nutrition_from_outputs("density_mass", encoded), targets[:, [0, 2, 3, 4]])
    np.testing.assert_allclose(nutrition_from_outputs("density_mass", [[10, 2, .1, .2, .3]]),
                               [[20, 1, 2, 3]])
    np.testing.assert_allclose(nutrition_from_outputs("density_mass", [[-1, 2, .1, .2, .3]]),
                               np.zeros((1, 4)))


@pytest.mark.parametrize("kind", ["direct", "density_mass"])
def test_nn_scalers_fit_only_training_rows_and_model_reloads(tmp_path, kind):
    torch.set_num_threads(1)
    x = np.arange(24, dtype=float).reshape(8, 3)
    y = toy_targets(8)
    config = NNConfig(hidden_dim=4, max_epochs=4, patience=2, batch_size=4)
    model = fit_nn(kind, x, y, config, seed=5, epochs=3)
    np.testing.assert_allclose(model.input_scaler.mean_, x.mean(axis=0))
    np.testing.assert_allclose(model.target_scaler.mean_, regression_targets(kind, y).mean(axis=0))
    assert model.input_scaler.n_samples_seen_ == 8
    assert model.target_scaler.n_samples_seen_ == 8
    assert model.epochs_run == 3 and model.best_validation_score is None
    before = model.input_scaler.mean_.copy()
    prediction = model.predict([[10000, 10001, 10002]])
    np.testing.assert_array_equal(model.input_scaler.mean_, before)
    assert prediction.shape == (1, 4) and np.isfinite(prediction).all() and (prediction >= 0).all()
    source = tmp_path / "model.joblib"
    joblib.dump(model, source)
    restored = joblib.load(source)
    np.testing.assert_array_equal(restored.predict(x), model.predict(x))


def test_nn_training_reproduces_same_seed():
    torch.set_num_threads(1)
    x, y = np.arange(24, dtype=float).reshape(8, 3), toy_targets(8)
    config = NNConfig(hidden_dim=4, max_epochs=3, batch_size=4)
    first = fit_nn("direct", x, y, config, seed=42, epochs=3)
    second = fit_nn("direct", x, y, config, seed=42, epochs=3)
    np.testing.assert_array_equal(first.predict(x), second.predict(x))


def test_epoch_selection_does_not_refit_scalers_on_inner_validation():
    torch.set_num_threads(1)
    x, y = np.arange(24, dtype=float).reshape(8, 3), toy_targets(8)
    model = fit_nn("direct", x[:6], y[:6], NNConfig(hidden_dim=4, max_epochs=5, patience=2),
                   seed=7, validation=(x[6:]+1000, y[6:]))
    assert model.input_scaler.n_samples_seen_ == 6
    np.testing.assert_allclose(model.input_scaler.mean_, x[:6].mean(axis=0))
    assert 1 <= model.best_epoch <= model.epochs_run <= 5
    score = standardized_nutrient_mae(model.predict(x[6:]+1000), y[6:], y[:6])
    assert score == pytest.approx(model.best_validation_score)
    with pytest.raises(ValueError, match="not both"):
        fit_nn("direct", x, y, NNConfig(), validation=(x, y), epochs=3)


def test_choose_nn_keeps_groups_separate_and_refits_for_inner_selected_epochs(monkeypatch):
    import nutrition5k.head_comparison as module
    x = np.arange(16, dtype=float).reshape(16, 1)
    groups = np.repeat(np.arange(8), 2)
    y = toy_targets(16)
    calls = []

    def spy(kind, features, targets, config, *, seed, validation):
        val_x, _ = validation
        fit_ids, val_ids = features[:, 0].astype(int), val_x[:, 0].astype(int)
        assert not set(fit_ids) & set(val_ids)
        assert not set(groups[fit_ids]) & set(groups[val_ids])
        calls.append((fit_ids, val_ids))
        return SimpleNamespace(best_validation_score=1/config.hidden_dim,
                               best_epoch=3, epochs_run=5)

    monkeypatch.setattr(module, "fit_nn", spy)
    selected, epochs, score, rows = choose_nn(
        "direct", x, y, groups, [NNConfig(hidden_dim=4), NNConfig(hidden_dim=8)], seed=42)
    assert selected.hidden_dim == 8 and epochs == 3 and score == .125
    assert len(calls) == len(rows) == 8


@pytest.mark.parametrize("experiment_name", ["head_comparison", "head_tuning"])
def test_full_runner_saves_same_cohort_four_methods_and_train_only_models(
        tmp_path, monkeypatch, experiment_name):
    import nutrition5k.head_comparison as module
    paths = ProjectPaths(tmp_path)
    paths.features.mkdir(parents=True)
    ids = np.asarray([f"dish_{i}" for i in range(10)])
    folds = np.arange(10) % 5
    groups = np.asarray([f"day_{i}" for i in range(10)])
    cohort = pd.DataFrame({"dish_id": ids, "split": "train", "validation_fold": folds,
                           "group_id": groups})
    cohort_path = tmp_path / "cohort.csv"
    cohort.to_csv(cohort_path, index=False)
    x = np.arange(30, dtype=float).reshape(10, 3)
    y = toy_targets(10)
    feature_source = paths.features / "train_resnet18.npz"
    feature_source.write_bytes(b"training-only feature loader stub")
    monkeypatch.setattr(module, "load_cohort_and_training_features",
                        lambda *args: (cohort, x, y, feature_source))
    actual_choose = module.choose_nn
    visits = []

    def guarded_choose(kind, features, targets, inner_groups, configs, **kwargs):
        outer = len(visits) % 5
        np.testing.assert_array_equal(features, x[folds != outer])
        np.testing.assert_array_equal(targets, y[folds != outer])
        np.testing.assert_array_equal(inner_groups, groups[folds != outer])
        visits.append((kind, outer))
        return actual_choose(kind, features, targets, inner_groups, configs, **kwargs)

    monkeypatch.setattr(module, "choose_nn", guarded_choose)
    preserved = tmp_path / "result/head_comparison/user_note.txt"
    preserved.parent.mkdir(parents=True)
    preserved.write_text("preserve round-one results", encoding="utf-8")
    report = module.run_head_comparison(
        paths, cohort_path, nn_configs=(NNConfig(hidden_dim=4, max_epochs=2, patience=1),),
        alphas=(1000,), cpu_threads=1, repeat_seeds=(), experiment_name=experiment_name)
    assert len(visits) == 10 and len(report["choices"]) == 20
    assert report["official_test_rows_used"] is False
    assert report["strict_original_paper_reproduction"] is False
    for kind in ("direct", "density_mass"):
        for family in ("ridge", "nn"):
            name = f"{family}_{kind}"
            saved = pd.read_csv(tmp_path / f"result/{experiment_name}/{name}/validation_predictions.csv")
            assert saved.dish_id.tolist() == ids.tolist()
            assert saved.validation_fold.tolist() == folds.tolist()
            for outer in range(5):
                bundle = joblib.load(paths.local / f"models/{experiment_name}/{name}/fold_{outer}.joblib")
                assert bundle["fit_dish_ids"].tolist() == ids[folds != outer].tolist()
                model = bundle["model"]
                scaler = model.input_scaler if isinstance(model, FittedNN) else model.named_steps["standardscaler"]
                np.testing.assert_allclose(scaler.mean_, x[folds != outer].mean(axis=0))
                assert scaler.n_samples_seen_ == 8
                if family == "nn":
                    assert model.best_validation_score is None
                    assert model.epochs_run == bundle["choice"]["refit_epochs"]
    assert report["experiment_name"] == experiment_name
    assert preserved.read_text(encoding="utf-8") == "preserve round-one results"


def test_two_hidden_layers_and_dropout_train_but_prediction_is_deterministic():
    torch.set_num_threads(1)
    x, y = np.arange(24, dtype=float).reshape(8, 3), toy_targets(8)
    config = NNConfig(hidden_dim=8, second_hidden_dim=4, dropout=.2, max_epochs=3)
    model = fit_nn("direct", x, y, config, epochs=3)
    linear = [layer for layer in model.network if isinstance(layer, torch.nn.Linear)]
    assert [(layer.in_features, layer.out_features) for layer in linear] == [(3, 8), (8, 4), (4, 4)]
    assert sum(isinstance(layer, torch.nn.Dropout) for layer in model.network) == 2
    np.testing.assert_array_equal(model.predict(x), model.predict(x))
    assert not model.network.training


@pytest.mark.parametrize("kwargs", [{"dropout": 1}, {"dropout": -.1},
                                     {"second_hidden_dim": 0}, {"second_hidden_dim": -4}])
def test_invalid_architecture_options_are_rejected(kwargs):
    with pytest.raises(ValueError):
        NNConfig(**kwargs)


@pytest.mark.parametrize("name", ["../escape", "nested/name", ""])
def test_experiment_name_cannot_escape_output_directory(name):
    from nutrition5k.head_comparison import run_head_comparison
    with pytest.raises(ValueError, match="Experiment name"):
        run_head_comparison(experiment_name=name)


def test_tuning_grid_retains_all_incumbents_and_adds_architecture_candidates():
    import runpy
    from pathlib import Path
    from nutrition5k.head_comparison import DEFAULT_NN_GRID
    from nutrition5k.a_validation import DEFAULT_ALPHAS
    definitions = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/run_head_tuning.py"))
    configs = definitions["NN_TUNING_GRID"]
    assert len(configs) == len(set(configs)) == 16
    assert set(DEFAULT_NN_GRID) <= set(configs)
    assert set(DEFAULT_ALPHAS) <= set(definitions["RIDGE_TUNING_ALPHAS"])
    assert any(config.second_hidden_dim is not None and config.dropout > 0 for config in configs)
    assert any(config.learning_rate < .001 for config in configs)
    assert any(config.weight_decay > .01 for config in configs)
