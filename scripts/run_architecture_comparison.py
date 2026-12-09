"""Complete the equal-budget direct-NN comparison against cached decomposition."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from nutrition5k.architecture_comparison import run_architecture_comparison
if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-name",default="architecture_comparison")
    r=run_architecture_comparison(experiment_name=parser.parse_args().experiment_name)
    print(json.dumps({k:r[k] for k in ["inner_fit_count","direct_refit_count","runtime_seconds"]},indent=2))
