"""Usage: python scripts/prepare_data.py"""
from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nutrition5k.prepare import prepare_data

if __name__ == "__main__":
    print(json.dumps(prepare_data(), ensure_ascii=False, indent=2))
