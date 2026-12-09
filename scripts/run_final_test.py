"""Run the prespecified first held-out evaluation after train-only final selection."""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nutrition5k.final_test import run_final_test


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-name", default="final_test",
                        help="Use a fresh name for exact reproduction; preserve the first test report")
    args = parser.parse_args()
    result = run_final_test(experiment_name=args.experiment_name)
    print(json.dumps({"test_count": result["official_test_rows_evaluated"],
                      "metrics": [row for row in result["metrics"] if row["split"] == "test"],
                      "runtime_seconds": result["runtime_seconds"]}, ensure_ascii=False, indent=2))
