"""Architecture x loss comparison with an equal-budget direct NN and cached decomposition."""
from dataclasses import asdict
from datetime import datetime, timezone
import json
import re
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
import torch
from threadpoolctl import threadpool_limits

from .a_validation import load_cohort_and_training_features
from .head_comparison import NNConfig
from .loss_alignment import fit_aligned, corrected_interval, holm_adjust
from .project_paths import ProjectPaths, sha256_file, write_json


ENDPOINTS=("standardized_nutrient_mae","calories_mae","fat_g_mae","carb_g_mae","protein_g_mae")
CONTRASTS={
    "architecture_original":"density_mass baseline minus direct baseline",
    "architecture_aligned":"density_mass selected minus direct selected",
    "loss_direct":"direct selected minus direct baseline",
    "loss_interaction":"(density selected minus density baseline) minus (direct selected minus direct baseline)",
}


def direct_scores(model,x,y,reference):
    pred=model.predict(x)
    errors=pred-y[:,[0,2,3,4]]
    scale=reference[:,[0,2,3,4]].std(axis=0);scale=np.where(scale>0,scale,1)
    individual=np.mean(abs(errors)/scale,axis=1)
    scores={"standardized_nutrient_mae":float(individual.mean())}
    for j,name in enumerate(("calories","fat_g","carb_g","protein_g")):
        scores[name+"_mae"]=float(abs(errors[:,j]).mean())
        scores[name+"_rmse"]=float(np.sqrt(np.mean(errors[:,j]**2)))
    return scores,pred,individual


def paired_contrasts(metrics):
    rows=[]
    held=metrics.loc[metrics.split.eq("validation")&metrics.procedure.isin(["baseline","selected"])]
    for (repeat,fold),part in held.groupby(["repeat","outer_fold"]):
        for endpoint in ENDPOINTS:
            values=part.groupby(["architecture","procedure"])[endpoint].mean()
            required={(a,p) for a in ["direct","density_mass"] for p in ["baseline","selected"]}
            if set(values.index)!=required:
                raise ValueError("Missing paired architecture/procedure cells")
            seed_sets=[]
            for architecture,procedure in required:
                cell=part.loc[part.architecture.eq(architecture)&part.procedure.eq(procedure)]
                if len(cell)!=cell.seed.nunique():raise ValueError("Duplicate paired initialization")
                seed_sets.append(set(cell.seed))
            if any(seeds!=seed_sets[0] for seeds in seed_sets[1:]):
                raise ValueError("Paired procedures must use the same initializations")
            if any(part[column].nunique()!=1 for column in ["n","fit_count","fit_groups","validation_groups"]):
                raise ValueError("Paired procedures must use the same held-out and training sample counts")
            db,ds=values["direct","baseline"],values["direct","selected"]
            mb,ms=values["density_mass","baseline"],values["density_mass","selected"]
            differences={"architecture_original":mb-db,"architecture_aligned":ms-ds,
                         "loss_direct":ds-db,"loss_interaction":(ms-mb)-(ds-db)}
            for name,difference in differences.items():
                rows.append({"repeat":repeat,"outer_fold":fold,"endpoint":endpoint,"contrast":name,
                             "difference":float(difference),"direct_baseline":float(db),"direct_selected":float(ds),
                             "density_baseline":float(mb),"density_selected":float(ms),
                             "group_ratio":float(part.validation_groups.iloc[0]/part.fit_groups.iloc[0]),
                             "row_ratio":float(part.n.iloc[0]/part.fit_count.iloc[0])})
    return pd.DataFrame(rows)


def run_architecture_comparison(paths=None,*,experiment_name="architecture_comparison",cpu_threads=2):
    if not re.fullmatch(r"[A-Za-z0-9_]+",experiment_name):raise ValueError("Invalid experiment name")
    paths=paths or ProjectPaths();root=paths.root;out=root/"result"/experiment_name
    if (out/"summary.json").exists():raise FileExistsError("Preserve completed comparison")
    source=root/"result/loss_alignment"
    previous=json.loads((source/"summary.json").read_text(encoding="utf-8"))
    config=NNConfig(**previous["config"]);weights=previous["weights"];seeds=previous["seeds"]
    cohort_path=root/"docs/provenance/week1/cohort.csv"
    cohort,x,y,features=load_cohort_and_training_features(paths,cohort_path)
    if previous["input_sha256"]!={"cohort":sha256_file(cohort_path),"training_features":sha256_file(features)}:
        raise ValueError("Cached decomposition uses different data")
    ids=cohort.dish_id.to_numpy(str);groups=cohort.group_id.to_numpy(str)
    membership=pd.read_csv(source/"outer_membership.csv")
    folds={r:part.set_index("dish_id").loc[ids,"outer_fold"].to_numpy(int)
           for r,part in membership.groupby("repeat")}
    old=pd.read_csv(source/"fold_metrics.csv")
    for audit in previous["model_audit"]:
        if sha256_file(root/audit["model_path"])!=audit["sha256"]:raise ValueError("Cached model hash mismatch")
    plan={"created_at_utc":datetime.now(timezone.utc).isoformat(),"scope":"Exploratory architecture x loss comparison, not independent confirmation",
          "config":asdict(config),"weights":weights,"seeds":seeds,"repeats":previous["repeats"],
          "design":"Direct and decomposition each select lambda/epochs using the same grid, inner folds, score and seed budget",
          "loss_direct":"Standardized final-nutrient MSE + lambda * standardized final-nutrient MAE",
          "loss_density":"Standardized intermediate mass/density MSE + lambda * standardized final-nutrient MAE",
          "supervision_limit":"Decomposition uses additional mass labels; this compares full methods, not a pure architectural causal effect",
          "baseline":"Same fixed 256-64 MLP, dropout0.2, decay0.01, lr0.001; output width4 direct versus5 decomposition",
          "contrasts":CONTRASTS,"primary_endpoints":"Four aggregate-score contrasts; Holm correction within this family of four",
          "nutrients":"Individual nutrient MAEs descriptive; no unadjusted nutrient significance claims in this supplement",
          "inference":"Same approximate corrected paired CV method and three sensitivity variants as prior loss study; seeds averaged first",
          "stopping":"Complete declared direct training and all contrasts; no extensions based on outcomes",
          "source_hashes":{name:sha256_file(source/name) for name in ["summary.json","outer_membership.csv","fold_metrics.csv","choices.csv"]},
          "input_sha256":previous["input_sha256"],"official_test_features_loaded":False,
          "previous_test_already_observed":True,"date_effects_analyzed":False,"independent_confirmation":False}
    write_json(out/"plan.json",plan)
    torch.set_num_threads(cpu_threads);torch.use_deterministic_algorithms(True)
    start=time.perf_counter();search=[];choices=[];audits=[];direct_metrics=[];predictions=[]
    with threadpool_limits(limits=cpu_threads):
        for repeat,current in folds.items():
            for outer in range(5):
                fit,val=np.flatnonzero(current!=outer),np.flatnonzero(current==outer)
                if set(groups[fit])&set(groups[val]):raise ValueError("Outer group leakage")
                rules=[]
                for weight in weights:
                    scores=[];epochs=[]
                    for inner,(fi,vi) in enumerate(GroupKFold(4).split(x[fit],groups=groups[fit])):
                        a,b=fit[fi],fit[vi]
                        model=fit_aligned(x[a],y[a],weight,config,kind="direct",seed=42+1000*repeat+100*outer+inner,
                                          validation=(x[b],y[b]))
                        scores.append(model.best_validation_score);epochs.append(model.best_epoch)
                        search.append({"repeat":repeat,"outer_fold":outer,"inner_fold":inner,"lambda":weight,
                                       "score":model.best_validation_score,"best_epoch":model.best_epoch,
                                       "epochs_run":model.epochs_run,"fit_count":len(a),"validation_count":len(b)})
                    rules.append({"repeat":repeat,"outer_fold":outer,"lambda":weight,"inner_score":float(np.mean(scores)),
                                  "refit_epochs":max(1,int(np.floor(np.median(epochs)+.5)))})
                winner=min(rules,key=lambda q:(q["inner_score"],q["lambda"]))["lambda"]
                choices.extend({**q,"selected":q["lambda"]==winner} for q in rules)
                print(f"direct repeat={repeat} fold={outer} lambda={winner:g}",flush=True)
                jobs=weights if repeat==0 else list(dict.fromkeys([0.,winner]))
                for weight in jobs:
                    epochs=next(q["refit_epochs"] for q in rules if q["lambda"]==weight)
                    for seed in seeds:
                        model=fit_aligned(x[fit],y[fit],weight,config,kind="direct",seed=seed+1000*repeat+100*outer+50,epochs=epochs)
                        path=paths.local/"models"/experiment_name/f"repeat_{repeat}"/f"fold_{outer}_lambda_{weight:g}_seed_{seed}.joblib"
                        path.parent.mkdir(parents=True,exist_ok=True)
                        joblib.dump({"model":model,"fit_dish_ids":ids[fit],"validation_dish_ids":ids[val],
                                     "lambda":weight,"repeat":repeat,"outer_fold":outer,"seed":seed},path)
                        audits.append({"repeat":repeat,"outer_fold":outer,"lambda":weight,"seed":seed,
                                       "model_path":path.relative_to(root).as_posix(),"sha256":sha256_file(path)})
                        labels=[f"lambda_{weight:g}"] if repeat==0 else []
                        if weight==0:labels.append("baseline")
                        if weight==winner:labels.append("selected")
                        for split,index in [("train",fit),("validation",val)]:
                            measured,pred,error=direct_scores(model,x[index],y[index],y[fit])
                            for label in labels:
                                direct_metrics.append({"architecture":"direct","repeat":repeat,"outer_fold":outer,"seed":seed,
                                                       "procedure":label,"lambda":weight,"split":split,"n":len(index),"fit_count":len(fit),
                                                       "fit_groups":len(set(groups[fit])),"validation_groups":len(set(groups[val])),**measured})
                                if split=="validation":
                                    part=pd.DataFrame({"dish_id":ids[index],"repeat":repeat,"outer_fold":outer,"seed":seed,
                                                       "procedure":label,"lambda":weight,"standardized_error":error})
                                    for j,(name,idx) in enumerate(zip(["calories","fat_g","carb_g","protein_g"],[0,2,3,4])):
                                        part["true_"+name]=y[index,idx];part["pred_"+name]=pred[:,j]
                                    predictions.append(part)
                pd.DataFrame(search).to_csv(out/"direct_inner_search.csv",index=False,float_format="%.10f")
                write_json(paths.local/experiment_name/"progress.json",{"repeat":repeat,"outer_fold":outer,"saved_models":len(audits)})
    direct=pd.DataFrame(direct_metrics);density=old.loc[old.procedure.isin(["baseline","selected"])].copy()
    density["architecture"]="density_mass"
    metrics=pd.concat([direct,density],ignore_index=True)
    metrics.to_csv(out/"fold_metrics.csv",index=False,float_format="%.10f")
    pd.DataFrame(choices).to_csv(out/"direct_choices.csv",index=False,float_format="%.10f")
    prediction_path=paths.features/experiment_name/"direct_oof_predictions.csv";prediction_path.parent.mkdir(parents=True,exist_ok=True)
    pd.concat(predictions,ignore_index=True).to_csv(prediction_path,index=False,float_format="%.10f")
    paired=paired_contrasts(metrics);paired.to_csv(out/"paired_contrasts.csv",index=False,float_format="%.10f")
    intervals=[]
    for contrast,part in paired.loc[paired.endpoint.eq("standardized_nutrient_mae")].groupby("contrast"):
        for analysis,frame,ratio in [("primary_group_ratio",part,"group_ratio"),("row_ratio_sensitivity",part,"row_ratio"),
                                     ("randomized_repeats_only",part.loc[part["repeat"]>0],"group_ratio")]:
            if len(frame)<2:continue
            intervals.append({"contrast":contrast,"analysis":analysis,**corrected_interval(frame.difference,frame[ratio])})
    inference=pd.DataFrame(intervals);inference["p_holm_four_contrasts"]=np.nan
    for _,part in inference.groupby("analysis"):
        inference.loc[part.index,"p_holm_four_contrasts"]=holm_adjust(part.p_two_sided)
    inference.to_csv(out/"inference.csv",index=False,float_format="%.10f")
    aggregate=[]
    for keys,part in metrics.groupby(["architecture","repeat","seed","procedure","split"]):
        aggregate.append({**dict(zip(["architecture","repeat","seed","procedure","split"],keys)),"n":int(part.n.sum()),
                          **{metric:float(np.average(part[metric],weights=part.n)) for metric in ENDPOINTS}})
    pd.DataFrame(aggregate).to_csv(out/"repeat_metrics.csv",index=False,float_format="%.10f")
    report={**plan,"inner_fit_count":len(search),"direct_refit_count":len(audits),"cached_density_refit_count":len(previous["model_audit"]),
            "model_audit":audits,"direct_prediction_path":prediction_path.relative_to(root).as_posix(),
            "direct_predictions_sha256":sha256_file(prediction_path),"runtime_seconds":round(time.perf_counter()-start,3)}
    write_json(out/"summary.json",report)
    return report
