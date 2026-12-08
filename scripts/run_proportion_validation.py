"""Compare shared predicted total mass with ingredient proportion models."""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nutrition5k.ingredient_proportion import run_proportion_validation


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alpha", type=float, default=1000.0)
    args = parser.parse_args()
    report = run_proportion_validation(alpha=args.alpha)
    print(json.dumps({key: report[key] for key in ("cohort_count", "total_mass_metrics",
                                                  "weight_metrics", "nutrition_metrics", "runtime_seconds")},
                     ensure_ascii=False, indent=2))
