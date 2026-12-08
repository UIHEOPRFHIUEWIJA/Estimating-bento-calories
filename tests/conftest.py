"""Keep pytest scratch files inside the project on Windows and CI."""
import os
from pathlib import Path

scratch = Path(__file__).resolve().parents[1] / ".local" / "pytest"
scratch.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("PYTEST_DEBUG_TEMPROOT", str(scratch))
