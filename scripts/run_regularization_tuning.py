"""Run the five prespecified Dropout/L2 settings without accessing test features."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nutrition5k.regularization_tuning import run_regularization_tuning


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-name", default="regularization_tuning")
    args = parser.parse_args()
    report = run_regularization_tuning(experiment_name=args.experiment_name)
    print(json.dumps({key: report[key] for key in ("inner_fit_count", "refit_count", "runtime_seconds")}, indent=2))
