"""Sample-weighted gap summaries must not confuse refit training errors with OOF."""
import numpy as np
import pandas as pd
import pytest

from nutrition5k.generalization import summarize_error_gaps


def error_rows():
    return pd.DataFrame({"experiment": ["one"]*4, "model": ["nn"]*4,
                         "target": ["calories"]*4, "unit": ["kcal"]*4,
                         "evaluation_split": ["train", "train", "validation", "validation"],
                         "n_dishes": [3, 1, 1, 3], "mae": [10, 30, 20, 40],
                         "rmse": [10, 30, 20, 40]})


def test_error_gap_weights_fold_sizes_and_combines_squared_errors():
    row = summarize_error_gaps(error_rows()).iloc[0]
    assert row.train_mae == 15
    assert row.validation_mae == 35
    assert row.validation_minus_train_mae == 20
    assert row.train_rmse == pytest.approx(np.sqrt(300))
    assert row.validation_rmse == pytest.approx(np.sqrt(1300))
    assert row.train_prediction_count == row.validation_prediction_count == 4


def test_train_errors_alone_are_not_presented_as_a_validation_gap():
    with pytest.raises(ValueError, match="both train and validation"):
        summarize_error_gaps(error_rows().iloc[:2])


def test_nonfinite_error_does_not_enter_diagnostic_report():
    rows = error_rows()
    rows.loc[0, "mae"] = np.nan
    with pytest.raises(ValueError, match="finite"):
        summarize_error_gaps(rows)
