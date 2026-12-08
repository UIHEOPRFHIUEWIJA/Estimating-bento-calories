"""Usage: python scripts/extract_features.py"""
from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nutrition5k.features import extract_features

if __name__ == "__main__":
    print(json.dumps(extract_features(), ensure_ascii=False, indent=2))
