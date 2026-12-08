"""Run A's three training-only validation baselines."""

from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nutrition5k.a_validation import run_a_validation


if __name__ == "__main__":
    print(json.dumps(run_a_validation(), ensure_ascii=False, indent=2))
