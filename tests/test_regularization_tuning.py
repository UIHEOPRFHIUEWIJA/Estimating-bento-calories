"""Controlled factors, inner-only stopping and no held-out-test access."""
from dataclasses import replace

import joblib
import numpy as np
import pandas as pd
import pytest

from nutrition5k.head_comparison import NNConfig
from nutrition5k.project_paths import ProjectPaths
from nutrition5k.regularization_tuning import (
    REGULARIZATION_CONFIGS, candidate_stopping_rules, run_regularization_tuning,
    summarize_errors, validate_configs,
)


def test_five_settings_share_architecture_and_change_one_regularizer():
    validate_configs(REGULARIZATION_CONFIGS)
    assert len(REGULARIZATION_CONFIGS) == 5
    assert {(c.dropout, c.weight_decay) for c in REGULARIZATION_CONFIGS.values()} == {
        (.1, .01), (.2, .01), (.3, .01), (.2, .003), (.2, .03)}
    assert all((c.hidden_dim, c.second_hidden_dim, c.learning_rate) == (256, 64, .001)
               for c in REGULARIZATION_CONFIGS.values())


@pytest.mark.parametrize("change", [{"hidden_dim": 8}, {"dropout": .3, "weight_decay": .03}])
def test_uncontrolled_changes_are_rejected(change):
    base = REGULARIZATION_CONFIGS["baseline"]
    with pytest.raises(ValueError):
        validate_configs({"baseline": base, "invalid": replace(base, **change)})


def test_stopping_rules_use_four_inner_folds_with_deterministic_ties():
    rows = [{"candidate": candidate, "inner_fold": fold, "standardized_mae": score,
             "best_epoch": epoch} for candidate, score in [(0, .5), (1, .4), (2, .4)]
            for fold, epoch in enumerate([1, 2, 3, 8])]
    rules, winner = candidate_stopping_rules(rows, 3)
    assert winner == 1 and rules[1]["refit_epochs"] == 3
    with pytest.raises(ValueError, match="four unique"):
        candidate_stopping_rules(rows[:-1], 3)


def test_pooled_rmse_uses_squared_error_weights_not_average_rmse():
    rows = [{"kind": "direct", "candidate": "baseline", "seed": 42,
             "evaluation_split": "validation", "target": "calories", "unit": "kcal",
             "outer_fold": fold, "n_dishes": fold+1, "mae": fold+1,
             "rmse": (fold+1)*2, "mean_error": -(fold+1)} for fold in range(5)]
    frame = pd.DataFrame(rows)
    actual = summarize_errors(frame).iloc[0]
    assert actual.n_dishes == 15
    assert actual.mae == pytest.approx(np.average(frame.mae, weights=frame.n_dishes))
    assert actual.rmse == pytest.approx(np.sqrt(np.average(frame.rmse**2, weights=frame.n_dishes)))
    with pytest.raises(ValueError):
        summarize_errors(frame.iloc[:-1])


def test_runner_never_loads_test_and_outer_labels_do_not_choose_their_own_models(tmp_path, monkeypatch):
    import nutrition5k.regularization_tuning as module
    from nutrition5k.head_comparison import regression_targets

    rng = np.random.default_rng(11)
    x = rng.normal(size=(10, 3))
    index = np.arange(10)
    y = np.column_stack((100+index*15, 50+index*7, 5+index, 10+index, 8+index)).astype(float)
    folds = index % 5
    ids = np.asarray([f"dish_{i}" for i in index])
    cohort = pd.DataFrame({"dish_id": ids, "split": "train", "validation_fold": folds,
                           "group_id": [f"group_{i}" for i in index]})
    base = NNConfig(hidden_dim=4, dropout=.2, max_epochs=2, patience=1, batch_size=8)
    configs = {"baseline": base, "dropout_03": replace(base, dropout=.3)}
    original_load = np.load

    def guarded_load(path, *args, **kwargs):
        if "test_resnet18" in str(path):
            raise AssertionError("The regularization study must not read test features")
        return original_load(path, *args, **kwargs)

    monkeypatch.setattr(np, "load", guarded_load)
    results = []
    for iteration in range(2):
        paths = ProjectPaths(tmp_path / f"run_{iteration}")
        paths.features.mkdir(parents=True)
        source = paths.features / "train_resnet18.npz"
        source.write_bytes(b"training-only loader fixture")
        (paths.features / "test_resnet18.npz").write_bytes(b"poisoned held-out input")
        cohort_path = paths.root / "docs/provenance/week1/cohort.csv"
        cohort_path.parent.mkdir(parents=True)
        cohort.to_csv(cohort_path, index=False)
        current_y = y.copy()
        if iteration:
            current_y[folds == 0, 0] += 10000
        monkeypatch.setattr(module, "load_cohort_and_training_features",
                            lambda *args: (cohort, x, current_y, source))
        report = run_regularization_tuning(paths, configs=configs, repeat_seeds=(), cpu_threads=1)
        assert report["official_test_features_loaded"] is False
        assert report["inner_fit_count"] == 80 and report["refit_count"] == 20
        assert (paths.features / "test_resnet18.npz").read_bytes() == b"poisoned held-out input"
        choices = pd.read_csv(paths.root / "result/regularization_tuning/candidate_choices.csv")
        with original_load(paths.features / "regularization_tuning/oof.npz", allow_pickle=False) as data:
            for kind in ("direct", "density_mass"):
                for fold in range(5):
                    selected = choices.loc[choices.kind.eq(kind) & choices.outer_fold.eq(fold)
                                           & choices.selected].iloc[0].candidate_name
                    selected_raw = data[f"{kind}__inner_selected__seed_42__raw"]
                    candidate_raw = data[f"{kind}__{selected}__seed_42__raw"]
                    np.testing.assert_array_equal(selected_raw[folds == fold], candidate_raw[folds == fold])
        bundles = {}
        for kind in ("direct", "density_mass"):
            for name in configs:
                bundle = joblib.load(paths.local / f"models/regularization_tuning/{kind}/{name}/fold_0_seed_42.joblib")
                model = bundle["model"]
                np.testing.assert_array_equal(bundle["fit_dish_ids"], ids[folds != 0])
                assert not set(bundle["fit_dish_ids"]) & set(ids[folds == 0])
                np.testing.assert_allclose(model.input_scaler.mean_, x[folds != 0].mean(axis=0))
                np.testing.assert_allclose(model.target_scaler.mean_,
                                           regression_targets(kind, y[folds != 0]).mean(axis=0))
                assert model.best_validation_score is None
                bundles[kind, name] = bundle
        results.append((choices.loc[choices.outer_fold.eq(0)].reset_index(drop=True), bundles))
        with pytest.raises(FileExistsError):
            run_regularization_tuning(paths, configs=configs, repeat_seeds=(), cpu_threads=1)
    pd.testing.assert_frame_equal(results[0][0], results[1][0])
    for key, first in results[0][1].items():
        second = results[1][1][key]
        assert first["refit_epochs"] == second["refit_epochs"]
        for name, weight in first["model"].network.state_dict().items():
            np.testing.assert_array_equal(weight.numpy(), second["model"].network.state_dict()[name].numpy())


@pytest.mark.parametrize("name", ["../escape", "nested/name", ""])
def test_experiment_output_name_is_checked_before_file_access(name):
    with pytest.raises(ValueError, match="directory name"):
        run_regularization_tuning(experiment_name=name)
