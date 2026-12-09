"""Run fixed epoch/data-size learning curves and one-factor regularization diagnostics."""
from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nutrition5k.regularization_study import run_regularization_study


if __name__ == "__main__":
    report = run_regularization_study()
    print(json.dumps({key: report[key] for key in ("completed_fits", "curve_row_count",
                                                  "fixed_epochs", "runtime_seconds")}, indent=2))
