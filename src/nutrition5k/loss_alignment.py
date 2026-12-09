"""Intermediate MSE plus differentiable final-nutrition MAE; exploratory nested CV."""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import json
import re
import time

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from threadpoolctl import threadpool_limits

from .a_validation import load_cohort_and_training_features
from .head_comparison import FittedNN, NNConfig, fit_nn, make_network, regression_targets
from .project_paths import ProjectPaths, sha256_file, write_json


CONFIG = NNConfig(hidden_dim=256, second_hidden_dim=64, dropout=.2, weight_decay=.01)
LAMBDAS = (0., .1, .3, 1.)
NAMES = ("calories", "fat_g", "carb_g", "protein_g", "mass_g")
INDICES = (0, 2, 3, 4, 1)


def differentiable_nutrients(standardized, mean, scale, kind="density_mass"):
    raw = torch.clamp(standardized*scale+mean, min=0)
    if kind == "direct":
        return raw
    if kind == "density_mass":
        return raw[:, :1]*raw[:, 1:]
    raise ValueError("Unknown prediction kind")


def alignment_loss(standardized, intermediate_truth, nutrient_truth, target_mean,
                   target_scale, nutrient_scale, weight, kind="density_mass"):
    if not np.isfinite(weight) or weight < 0:
        raise ValueError("Loss weight must be finite and nonnegative")
    intermediate = nn.functional.mse_loss(standardized, intermediate_truth)
    if weight == 0:
        return intermediate
    predicted = differentiable_nutrients(standardized, target_mean, target_scale, kind)
    final = torch.mean(torch.abs(predicted-nutrient_truth)/nutrient_scale)
    return intermediate+weight*final


def fit_aligned(x_train, y_train, weight, config=CONFIG, *, seed=42, validation=None, epochs=None,
                kind="density_mass"):
    if not np.isfinite(weight) or weight < 0:
        raise ValueError("Loss weight must be finite and nonnegative")
    # Preserve exactly the incumbent's optimizer, randomness and stopping behavior at lambda=0.
    if weight == 0:
        return fit_nn(kind, x_train, y_train, config, seed=seed, validation=validation, epochs=epochs)
    if (validation is None) == (epochs is None) or (epochs is not None and epochs < 1):
        raise ValueError("Choose either inner validation or positive fixed refit epochs")
    x, y = np.asarray(x_train, float), np.asarray(y_train, float)
    target = regression_targets(kind, y)
    if x.ndim != 2 or len(x) != len(y) or not np.isfinite(x).all():
        raise ValueError("Invalid training features")
    scaler, target_scaler = StandardScaler().fit(x), StandardScaler().fit(target)
    xt = torch.tensor(scaler.transform(x), dtype=torch.float32)
    yt = torch.tensor(target_scaler.transform(target), dtype=torch.float32)
    nutrient_truth = torch.tensor(y[:, [0, 2, 3, 4]], dtype=torch.float32)
    means = torch.tensor(target_scaler.mean_, dtype=torch.float32)
    scales = torch.tensor(target_scaler.scale_, dtype=torch.float32)
    nutrient_scale = torch.tensor(np.where(y[:, [0, 2, 3, 4]].std(axis=0)>0,
                                           y[:, [0, 2, 3, 4]].std(axis=0), 1), dtype=torch.float32)
    torch.manual_seed(seed)
    network = make_network(x.shape[1], target.shape[1], config.hidden_dim, config.second_hidden_dim, config.dropout)
    optimizer = torch.optim.Adam(network.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    generator = torch.Generator().manual_seed(seed+1)
    fitted = FittedNN(kind, scaler, target_scaler, config, seed, network, 0, 0, None)
    best_score, best_epoch, best_state = float("inf"), 0, None
    for epoch in range(1, (epochs if epochs is not None else config.max_epochs)+1):
        network.train()
        order = torch.randperm(len(x), generator=generator)
        for start in range(0, len(x), config.batch_size):
            index = order[start:start+config.batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = alignment_loss(network(xt[index]), yt[index], nutrient_truth[index],
                                  means, scales, nutrient_scale, weight, kind)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite aligned loss")
            loss.backward()
            optimizer.step()
        if validation is not None:
            xv, yv = validation
            score = float(np.mean(np.abs(fitted.predict(xv)-yv[:, [0, 2, 3, 4]])/
                                  nutrient_scale.numpy()))
            if score < best_score-1e-7:
                best_score, best_epoch = score, epoch
                best_state = {key: value.detach().clone() for key, value in network.state_dict().items()}
            if epoch-best_epoch >= config.patience:
                break
    fitted.epochs_run = epoch
    if validation is not None:
        network.load_state_dict(best_state)
        fitted.best_epoch, fitted.best_validation_score = best_epoch, best_score
    else:
        fitted.best_epoch = epoch
    network.eval()
    return fitted


def repeated_folds(x, groups, original, repeats=5, seed=1729):
    if repeats < 1 or set(original) != set(range(5)) or len(groups) != len(x):
        raise ValueError("Need existing five folds and positive repetitions")
    membership = [np.asarray(original, int).copy()]
    for repeat in range(1, repeats):
        current = np.full(len(x), -1, dtype=int)
        for fold, (_, val) in enumerate(GroupKFold(5, shuffle=True, random_state=seed+repeat).split(x, groups=groups)):
            current[val] = fold
        membership.append(current)
    for current in membership:
        if set(current) != set(range(5)):
            raise ValueError("Incomplete outer folds")
        for group in set(groups):
            if len(set(current[groups == group])) != 1:
                raise ValueError("A dependency group crosses folds")
    return membership


def measured_errors(model, x, y, reference_targets):
    raw = np.maximum(model.predict_raw(x), 0)
    pred = raw[:, :1]*raw[:, 1:]
    actual = y[:, [0, 2, 3, 4, 1]]
    output = np.column_stack((pred, raw[:, 0]))
    errors = output-actual
    reference_scale = reference_targets[:, [0, 2, 3, 4]].std(axis=0)
    reference_scale = np.where(reference_scale > 0, reference_scale, 1)
    per_row = np.mean(np.abs(errors[:, :4])/reference_scale, axis=1)
    scores = {"standardized_nutrient_mae": float(per_row.mean())}
    for j, name in enumerate(NAMES):
        scores[name+"_mae"] = float(np.abs(errors[:, j]).mean())
        scores[name+"_rmse"] = float(np.sqrt(np.mean(errors[:, j]**2)))
    return scores, raw, per_row


def corrected_interval(differences, ratios, confidence=.95):
    """Approximate corrected resampled t interval, not an exact coverage guarantee."""
    d, ratio = np.asarray(differences, float), np.asarray(ratios, float)
    if (d.ndim != 1 or len(d)<2 or ratio.shape != d.shape or not np.isfinite(d).all()
            or not np.isfinite(ratio).all() or (ratio <= 0).any() or not 0 < confidence < 1):
        raise ValueError("Need finite paired differences and positive resampling ratios")
    n, mean, variance = len(d), float(d.mean()), float(d.var(ddof=1))
    correction = 1/n+float(ratio.mean())
    se = float(np.sqrt(correction*variance))
    margin = float(stats.t.ppf((1+confidence)/2, n-1)*se)
    statistic = mean/se if se else None
    pvalue = float(2*stats.t.sf(abs(statistic), n-1)) if se else (1. if mean == 0 else None)
    return {"n_paired_folds": n, "mean_difference": mean, "sample_sd": float(np.sqrt(variance)),
            "mean_validation_training_ratio": float(ratio.mean()), "variance_multiplier": correction,
            "corrected_se": se, "df": n-1, "ci_lower": mean-margin, "ci_upper": mean+margin,
            "t_statistic": statistic, "p_two_sided": pvalue, "confidence": confidence}


def holm_adjust(pvalues):
    p = np.asarray(pvalues, float)
    if p.ndim != 1 or not np.isfinite(p).all() or (p<0).any() or (p>1).any():
        raise ValueError("Need valid p-values")
    order = np.argsort(p, kind="stable")
    adjusted = np.minimum(1, np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]))
    result = np.empty_like(p)
    result[order] = adjusted
    return result


def run_loss_alignment(paths=None, *, config=CONFIG, weights=LAMBDAS, repeats=5, seeds=(42,43,44),
                         cpu_threads=2, experiment_name="loss_alignment"):
    if not re.fullmatch(r"[A-Za-z0-9_]+", experiment_name):
        raise ValueError("Invalid experiment name")
    if (not weights or weights[0] != 0 or list(weights) != sorted(set(weights))
            or any(not np.isfinite(w) or w<0 for w in weights) or len(set(seeds)) != len(seeds) or not seeds):
        raise ValueError("Need ordered nonnegative unique weights starting at zero and unique seeds")
    paths = paths or ProjectPaths()
    out = paths.root / "result" / experiment_name
    if (out / "summary.json").exists():
        raise FileExistsError("Preserve completed study; use a fresh experiment name")
    cohort_path = paths.root / "docs/provenance/week1/cohort.csv"
    cohort,x,y,feature_source = load_cohort_and_training_features(paths,cohort_path)
    ids,groups = cohort.dish_id.to_numpy(str),cohort.group_id.to_numpy(str)
    if cohort.group_id.isna().any() or cohort.group_id.str.strip().eq("").any():
        raise ValueError("Missing dependency groups")
    folds_all = repeated_folds(x,groups,cohort.validation_fold.to_numpy(int),repeats)
    plan = {"created_at_utc":datetime.now(timezone.utc).isoformat(),"config":asdict(config),
            "weights":list(weights),"repeats":repeats,"outer_folds":5,"inner_folds":4,"seeds":list(seeds),
            "scope":"Exploratory loss alignment and approximate paired inference after prior test inspection",
            "loss":"mean standardized intermediate MSE + lambda * mean four-nutrient standardized absolute error after predicted mass*density",
            "clipping":"Nonnegative clamp after inverse scaling, exactly matching incumbent inference; intermediate MSE retained",
            "scales":"Input, intermediate and final-nutrient scales from each fit's training rows only",
            "primary_comparison":"Inner-selected lambda procedure (including zero fallback) minus fixed lambda=0 baseline",
            "primary_endpoint":"Four-nutrient standardized MAE; negative paired difference favors selected procedure",
            "accepted_tradeoff":"Aggregate improvement may accompany a worse individual nutrient; report every nutrient",
            "selection":"Four inner GroupKFold scores; best candidate mean; tie favors smaller lambda; median best inner epoch per candidate",
            "stopping":"Finish declared weights and repetitions; no additions based on results or p-values",
            "outer_design":"Repeat0 original frozen five folds; repeats1..4 shuffled GroupKFold with seed1729+repeat",
            "seeds_rule":"Inner:42+1000*repeat+100*fold+inner; refit:initialization_seed+1000*repeat+100*fold+50",
            "seed_inference":"Average scores over three initializations before inference; never treat seeds as independent folds",
            "inference":{"method":"Approximate Nadeau-Bengio corrected resampled t; two-sided95%CI, primary alpha=.05",
                         "variance":"(1/J+mean(n_validation_groups/n_training_groups))*sample_variance(paired fold differences)",
                         "sensitivity":"Row-count ratio correction, and randomized repetitions only; no naive t-test",
                         "secondary":"Five nutrient/mass MAE differences; Holm-adjust five two-sided p-values; intervals are marginal",
                         "assumptions":"Group exchangeability/independence only approximate; existing groups are capture-session proxies, not verified plate series",
                         "limits":"Correction is an approximate extension to grouped repeated nested CV; no exact coverage or post-selection-bias removal guarantee"},
            "date_effects_analyzed":False,"groups_used_only_for_dependency_control":True,
            "official_test_features_loaded":False,"previous_test_already_observed":True,"independent_confirmation":False,
            "reference":"https://proceedings.neurips.cc/paper_files/paper/1999/file/7d12b66d3df6af8d429c1a357d8b9e1a-Paper.pdf",
            "input_sha256":{"cohort":sha256_file(cohort_path),"training_features":sha256_file(feature_source)}}
    write_json(out/"plan.json",plan)
    membership=pd.concat([pd.DataFrame({"repeat":r,"dish_id":ids,"group_id":groups,"outer_fold":fold})
                          for r,fold in enumerate(folds_all)],ignore_index=True)
    membership.to_csv(out/"outer_membership.csv",index=False)
    torch.set_num_threads(cpu_threads);torch.use_deterministic_algorithms(True)
    started=time.perf_counter();search=[];choices=[];metrics=[];audits=[];prediction_frames=[];histories=[]
    with threadpool_limits(limits=cpu_threads):
        for repeat,folds in enumerate(folds_all):
            for outer in range(5):
                fit,val=np.flatnonzero(folds!=outer),np.flatnonzero(folds==outer)
                if set(groups[fit]) & set(groups[val]):raise ValueError("Outer dependency overlap")
                inner_splits=list(GroupKFold(4).split(x[fit],groups=groups[fit]))
                rules=[]
                for weight in weights:
                    scores=[];epochs=[]
                    for inner,(ii,jj) in enumerate(inner_splits):
                        fi,vi=fit[ii],fit[jj]
                        if set(groups[fi])&set(groups[vi]):raise ValueError("Inner dependency overlap")
                        model=fit_aligned(x[fi],y[fi],weight,config,seed=42+1000*repeat+100*outer+inner,
                                          validation=(x[vi],y[vi]))
                        scores.append(model.best_validation_score);epochs.append(model.best_epoch)
                        search.append({"repeat":repeat,"outer_fold":outer,"lambda":weight,"inner_fold":inner,
                                       "score":model.best_validation_score,"best_epoch":model.best_epoch,
                                       "epochs_run":model.epochs_run,"fit_count":len(fi),"validation_count":len(vi)})
                    rule={"repeat":repeat,"outer_fold":outer,"lambda":weight,"inner_score":float(np.mean(scores)),
                          "refit_epochs":max(1,int(np.floor(np.median(epochs)+.5)))}
                    rules.append(rule)
                winner=min(rules,key=lambda q:(q["inner_score"],q["lambda"]))["lambda"]
                choices.extend({**row,"selected":row["lambda"]==winner} for row in rules)
                print(f"repeat={repeat} fold={outer} lambda={winner:g} inner scores="+
                      ", ".join(f"{q['lambda']:g}:{q['inner_score']:.4f}" for q in rules),flush=True)
                refit_weights=list(weights) if repeat==0 else list(dict.fromkeys((0.,winner)))
                for weight in refit_weights:
                    rule=next(q for q in rules if q["lambda"]==weight)
                    for seed in seeds:
                        model=fit_aligned(x[fit],y[fit],weight,config,
                                          seed=seed+1000*repeat+100*outer+50,epochs=rule["refit_epochs"])
                        path=paths.local/"models"/experiment_name/f"repeat_{repeat}"/f"fold_{outer}_lambda_{weight:g}_seed_{seed}.joblib"
                        path.parent.mkdir(parents=True,exist_ok=True)
                        joblib.dump({"model":model,"fit_dish_ids":ids[fit],"validation_dish_ids":ids[val],
                                     "lambda":weight,"repeat":repeat,"outer_fold":outer,"seed":seed,
                                     "final_nutrient_scale":np.where(y[fit][:,[0,2,3,4]].std(axis=0)>0,y[fit][:,[0,2,3,4]].std(axis=0),1)},path)
                        audits.append({"repeat":repeat,"outer_fold":outer,"lambda":weight,"seed":seed,
                                       "model_path":path.relative_to(paths.root).as_posix(),"sha256":sha256_file(path)})
                        for split,index in (("train",fit),("validation",val)):
                            measured,raw,per_row=measured_errors(model,x[index],y[index],y[fit])
                            labels=[f"lambda_{weight:g}"] if repeat==0 else []
                            if weight==0:labels.append("baseline")
                            if weight==winner:labels.append("selected")
                            for procedure in labels:
                                metrics.append({"repeat":repeat,"outer_fold":outer,"seed":seed,"procedure":procedure,
                                                "lambda":weight,"split":split,"n":len(index),"fit_count":len(fit),
                                                "fit_groups":len(set(groups[fit])),"validation_groups":len(set(groups[val])),**measured})
                                if split=="validation":
                                    frame=pd.DataFrame({"dish_id":ids[index],"repeat":repeat,"outer_fold":outer,
                                                        "seed":seed,"procedure":procedure,"lambda":weight,
                                                        "standardized_error":per_row})
                                    for j,(name,idx) in enumerate(zip(NAMES,INDICES)):
                                        pred=(raw[:,0]*raw[:,j+1]) if j<4 else raw[:,0]
                                        frame["true_"+name]=y[index,idx];frame["pred_"+name]=pred
                                    prediction_frames.append(frame)
                pd.DataFrame(search).to_csv(out/"inner_search.csv",index=False,float_format="%.10f")
                write_json(paths.local/experiment_name/"progress.json",{"repeat":repeat,"outer_fold":outer,"saved_models":len(audits)})
    table=pd.DataFrame(metrics);choice_table=pd.DataFrame(choices)
    table.to_csv(out/"fold_metrics.csv",index=False,float_format="%.10f")
    choice_table.to_csv(out/"choices.csv",index=False,float_format="%.10f")
    predictions=pd.concat(prediction_frames,ignore_index=True)
    prediction_path=paths.features/experiment_name/"oof_predictions.csv"
    prediction_path.parent.mkdir(parents=True,exist_ok=True)
    predictions.to_csv(prediction_path,index=False,float_format="%.10f")
    predictions.loc[predictions.repeat.eq(0)&predictions.seed.eq(seeds[0])].to_csv(out/"primary_oof_predictions.csv",index=False,float_format="%.10f")
    score_cols=["standardized_nutrient_mae",*[name+"_mae" for name in NAMES]]
    paired=[]
    for (repeat,fold),part in table.loc[table.split.eq("validation")&table.procedure.isin(["baseline","selected"])].groupby(["repeat","outer_fold"]):
        for metric in score_cols:
            means=part.groupby("procedure")[metric].mean()
            paired.append({"repeat":repeat,"outer_fold":fold,"metric":metric,
                           "baseline":float(means.baseline),"selected":float(means.selected),
                           "difference":float(means.selected-means.baseline),
                           "group_ratio":float(part.validation_groups.iloc[0]/part.fit_groups.iloc[0]),
                           "row_ratio":float(part.n.iloc[0]/part.fit_count.iloc[0])})
    paired=pd.DataFrame(paired);paired.to_csv(out/"paired_differences.csv",index=False,float_format="%.10f")
    inference=[]
    for metric,part in paired.groupby("metric",sort=False):
        for sensitivity,subset,ratio in (("primary_group_ratio",part,"group_ratio"),
                                          ("row_ratio_sensitivity",part,"row_ratio"),
                                          ("randomized_repeats_only",part.loc[part.repeat>0],"group_ratio")):
            if len(subset)<2:continue
            inference.append({"metric":metric,"analysis":sensitivity,
                              **corrected_interval(subset.difference,subset[ratio])})
    infer=pd.DataFrame(inference);infer["p_holm_secondary"]=np.nan
    for analysis,part in infer.groupby("analysis"):
        idx=part.index[part.metric.ne("standardized_nutrient_mae")&part.p_two_sided.notna()]
        if len(idx):infer.loc[idx,"p_holm_secondary"]=holm_adjust(infer.loc[idx,"p_two_sided"])
    infer.to_csv(out/"inference.csv",index=False,float_format="%.10f")
    summary_rows=[]
    for (repeat,seed,procedure,split),part in table.groupby(["repeat","seed","procedure","split"]):
        summary_rows.append({"repeat":repeat,"seed":seed,"procedure":procedure,"split":split,
                             "n":int(part.n.sum()),**{metric:float(np.average(part[metric],weights=part.n)) for metric in score_cols}})
    aggregate=pd.DataFrame(summary_rows);aggregate.to_csv(out/"repeat_metrics.csv",index=False,float_format="%.10f")
    report={**plan,"completed_at_utc":datetime.now(timezone.utc).isoformat(),"inner_fit_count":len(search),
            "refit_count":len(audits),"cohort_count":len(ids),"model_audit":audits,
            "prediction_path":prediction_path.relative_to(paths.root).as_posix(),"predictions_sha256":sha256_file(prediction_path),
            "runtime_seconds":round(time.perf_counter()-started,3)}
    write_json(out/"summary.json",report)
    return report
