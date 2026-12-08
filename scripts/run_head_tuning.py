"""Second-round head architecture and regularization search; preserve round one."""
from dataclasses import asdict
from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nutrition5k.a_validation import DEFAULT_ALPHAS
from nutrition5k.head_comparison import DEFAULT_NN_GRID, NNConfig, run_head_comparison
from nutrition5k.project_paths import ROOT, sha256_file, write_json


NN_TUNING_GRID = (
    *DEFAULT_NN_GRID,
    *(NNConfig(hidden_dim=width, weight_decay=decay)
      for width in (64, 128) for decay in (0.03, 0.1)),
    *(NNConfig(hidden_dim=width, weight_decay=decay, learning_rate=0.0003)
      for width in (64, 128) for decay in (0.01, 0.1)),
    *(NNConfig(hidden_dim=width, second_hidden_dim=64, dropout=dropout, weight_decay=0.01)
      for width in (128, 256) for dropout in (0.0, 0.2)),
)
RIDGE_TUNING_ALPHAS = tuple(sorted(set(DEFAULT_ALPHAS) |
                                  {300.0, 600.0, 2000.0, 3000.0, 6000.0, 20000.0, 30000.0}))


if __name__ == "__main__":
    result_dir = ROOT / "result/head_tuning"
    plan = {"scope": "Second-round exploratory architecture and tuning; not official test evaluation",
            "prior_experiment": "result/head_comparison",
            "prior_summary_sha256": sha256_file(ROOT / "result/head_comparison/summary.json"),
            "nn_grid": [asdict(config) for config in NN_TUNING_GRID],
            "ridge_alpha_grid": list(RIDGE_TUNING_ALPHAS),
            "nn_candidate_count": len(NN_TUNING_GRID),
            "nn_inner_fits": len(NN_TUNING_GRID)*4*5*2,
            "selection_criterion": "unchanged inner grouped standardized four-nutrient MAE",
            "backbone_frozen": True, "outer_and_inner_splits_unchanged": True,
            "primary_base_seed": 42, "repeat_seeds": [43, 44],
            "official_test_rows_used": False,
            "grid_decision_basis": "Previous inner selections all chose upper-bound NN weight_decay; extend regularization, reduce learning rate, and compare two-hidden-layer heads with/without dropout",
            "stopping_rule": "Finish this predeclared grid, report all results and comparisons; do not extend based on outer scores in this run"}
    write_json(result_dir / "search_plan.json", plan)
    report = run_head_comparison(nn_configs=NN_TUNING_GRID, alphas=RIDGE_TUNING_ALPHAS,
                                 experiment_name="head_tuning")
    print(json.dumps({"metrics": [row for row in report["metrics"] if row["model"] in
                                   ("ridge_direct", "nn_direct", "ridge_density_mass", "nn_density_mass")],
                      "runtime_seconds": report["runtime_seconds"]}, ensure_ascii=False, indent=2))
