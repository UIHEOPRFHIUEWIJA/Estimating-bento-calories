"""Run one ingredient-presence outer fold using cached ResNet-18 features."""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nutrition5k.ingredient_presence import run_ingredient_presence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, choices=range(5), default=0)
    parser.add_argument("--C", type=float, default=1.0, dest="c")
    parser.add_argument("--max-iter", type=int, default=2000)
    args = parser.parse_args()
    print(json.dumps(run_ingredient_presence(fold=args.fold, c=args.c,
                                            max_iter=args.max_iter),
                     ensure_ascii=False, indent=2))
