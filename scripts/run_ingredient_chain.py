"""Complete classifier folds, then cross-fit ingredient mass and nutrition sums."""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nutrition5k.ingredient_mass import run_ingredient_chain


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alpha", type=float, default=1000.0)
    parser.add_argument("--inner-folds", type=int, default=4)
    args = parser.parse_args()
    report = run_ingredient_chain(alpha=args.alpha, inner_folds=args.inner_folds)
    print(json.dumps({key: report[key] for key in ("cohort_count", "weight_metrics",
                                                  "nutrition_metrics", "runtime_seconds")},
                     ensure_ascii=False, indent=2))
