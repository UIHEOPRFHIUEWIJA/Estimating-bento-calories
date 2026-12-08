"""Inspect existing models' train/validation gaps without consuming official test."""
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nutrition5k.generalization import run_generalization_diagnostics


if __name__ == "__main__":
    report = run_generalization_diagnostics()
    table = pd.DataFrame(report["metrics"])
    print(table.loc[table.target.eq("calories"),
                    ["experiment", "model", "train_mae", "validation_mae",
                     "validation_minus_train_mae"]].round(3).to_string(index=False))
