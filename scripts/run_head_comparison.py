"""Run the training-only grouped Ridge versus NN comparison."""
from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nutrition5k.head_comparison import run_head_comparison


if __name__ == "__main__":
    report = run_head_comparison()
    print(json.dumps({key: report[key] for key in ("cohort_count", "metrics", "timing", "runtime_seconds")},
                     ensure_ascii=False, indent=2))
