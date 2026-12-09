"""Run declared loss-alignment study and exploratory corrected paired inference."""
from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from nutrition5k.loss_alignment import run_loss_alignment

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-name",default="loss_alignment")
    report=run_loss_alignment(experiment_name=parser.parse_args().experiment_name)
    print(json.dumps({key:report[key] for key in ("inner_fit_count","refit_count","runtime_seconds")},indent=2))
