"""Compare the preserved first search and the expanded architecture search."""
from dataclasses import asdict
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nutrition5k.head_comparison import NNConfig
from nutrition5k.project_paths import ROOT, write_json


PRIMARY = ("ridge_direct", "nn_direct", "ridge_density_mass", "nn_density_mass")


def main(root=ROOT):
    old_dir, new_dir = root / "result/head_comparison", root / "result/head_tuning"
    old = json.loads((old_dir / "summary.json").read_text(encoding="utf-8"))
    new = json.loads((new_dir / "summary.json").read_text(encoding="utf-8"))
    if old["input_sha256"] != new["input_sha256"] or old["base_seed"] != new["base_seed"]:
        raise ValueError("Cannot compare changed input data or primary seed schemes")
    if old["official_test_rows_used"] or new["official_test_rows_used"]:
        raise ValueError("Tuning comparison must remain training-only")
    before = pd.DataFrame(old["metrics"])
    after = pd.DataFrame(new["metrics"])
    before = before.loc[before.model.isin(PRIMARY)]
    after = after.loc[after.model.isin(PRIMARY)]
    comparison = before.merge(after, on=["model", "target", "unit", "n_dishes"],
                              suffixes=("_before", "_after"), validate="one_to_one")
    if len(comparison) != 16:
        raise ValueError("Expected four methods and four nutrients in both experiments")
    comparison["mae_change"] = comparison.mae_after - comparison.mae_before
    comparison["mae_improvement_percent"] = 100 * (1 - comparison.mae_after / comparison.mae_before)
    comparison.to_csv(new_dir / "before_after_metrics.csv", index=False, float_format="%.8f")
    search = pd.read_csv(new_dir / "nn_inner_search.csv")
    old_configs = set(NNConfig(**config) for config in old["nn_grid"])
    configs = [NNConfig(**config) for config in new["nn_grid"]]
    incumbent_candidates = [i for i, config in enumerate(configs) if config in old_configs]
    if len(incumbent_candidates) != len(old_configs):
        raise ValueError("Expanded search must retain all original NN candidates")
    selections, diagnostics = [], []
    for choice in new["choices"]:
        if not choice["model"].startswith("nn_"):
            continue
        frame = search.loc[(search.model == choice["model"]) &
                           (search.validation_fold == choice["validation_fold"])]
        means = frame.groupby("candidate").standardized_mae.mean()
        winner = int(means.idxmin())
        config = configs[winner]
        epochs = max(1, int(np.floor(frame.loc[frame.candidate == winner, "best_epoch"].median()+.5)))
        if epochs != choice["refit_epochs"]:
            raise ValueError("Saved refit epochs differ from inner selection")
        old_best = float(means.loc[incumbent_candidates].min())
        new_best = float(means.min())
        if new_best > old_best + 1e-7:
            raise ValueError("Expanded inner selection unexpectedly worse than its own incumbents")
        second = config.second_hidden_dim
        architecture = str(config.hidden_dim) + (f"-{second}" if second else "")
        output_dim = 5 if "density_mass" in choice["model"] else 4
        widths = [new["feature_dim"], config.hidden_dim] + ([second] if second else []) + [output_dim]
        parameter_count = sum((left+1)*right for left, right in zip(widths[:-1], widths[1:]))
        selections.append({"model": choice["model"], "validation_fold": choice["validation_fold"],
                           "candidate": winner, "architecture": architecture,
                           "parameter_count": parameter_count, "refit_epochs": epochs, **asdict(config)})
        diagnostics.append({"model": choice["model"], "validation_fold": choice["validation_fold"],
                            "original_candidate_best_inner_score": old_best,
                            "expanded_best_inner_score": new_best,
                            "inner_score_improvement": old_best-new_best})
    pd.DataFrame(selections).to_csv(new_dir / "selected_nn_architectures.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(new_dir / "inner_selection_diagnostics.csv", index=False,
                                    float_format="%.8f")
    candidate_rows = []
    for (model, candidate), frame in search.groupby(["model", "candidate"]):
        config = configs[int(candidate)]
        candidate_rows.append({"model": model, "candidate": int(candidate), **asdict(config),
                               "inner_validation_runs": len(frame),
                               "mean_inner_standardized_mae": float(frame.standardized_mae.mean()),
                               "median_best_epoch": float(frame.best_epoch.median())})
    pd.DataFrame(candidate_rows).to_csv(new_dir / "candidate_diagnostics.csv", index=False,
                                      float_format="%.8f")
    stability_rows = []
    full_metrics = pd.DataFrame(new["metrics"])
    for model in ("nn_direct", "nn_density_mass"):
        runs = [model] + [f"{model}_seed_{seed}" for seed in new["repeat_seeds_without_retuning"]]
        for target in ("calories", "protein_g", "fat_g", "carb_g"):
            measured = full_metrics.loc[full_metrics.model.isin(runs) & full_metrics.target.eq(target), "mae"]
            stability_rows.append({"model": model, "target": target, "initialization_runs": len(measured),
                                   "mae_mean": float(measured.mean()),
                                   "mae_sd_across_initializations": float(measured.std(ddof=1)),
                                   "mae_min": float(measured.min()), "mae_max": float(measured.max())})
    pd.DataFrame(stability_rows).to_csv(new_dir / "seed_stability.csv", index=False, float_format="%.8f")
    timing_before, timing_after = pd.DataFrame(old["timing"]), pd.DataFrame(new["timing"])
    timing = timing_before.merge(timing_after, on="model", suffixes=("_before", "_after"), validate="one_to_one")
    timing.to_csv(new_dir / "before_after_timing.csv", index=False, float_format="%.8f")
    report = {"scope": "Exploratory before/after tuning comparison; original results preserved",
              "official_test_rows_used": False, "primary_metrics": comparison.to_dict(orient="records"),
              "selected_nn_architectures": selections, "inner_selection_diagnostics": diagnostics,
              "seed_stability": stability_rows,
              "candidate_diagnostics_scope": "Inner tuning diagnostics, not outer OOF performance or independent test scores",
              "stopping_rule": "Completed predeclared 16-NN / 15-Ridge candidate search; no post-OOF grid extensions"}
    write_json(new_dir / "comparison_summary.json", report)
    print(comparison.loc[comparison.target == "calories", ["model", "mae_before", "mae_after", "mae_improvement_percent"]].round(4).to_string(index=False))
    print(pd.DataFrame(selections)[["model", "validation_fold", "architecture", "dropout", "weight_decay", "learning_rate", "refit_epochs"]].to_string(index=False))
    return report


if __name__ == "__main__":
    main()
