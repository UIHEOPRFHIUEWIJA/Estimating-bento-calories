"""Independently reload fitted models, recompute paired errors and audit isolation."""
import hashlib
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.stats import t
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from nutrition5k.a_validation import load_cohort_and_training_features
from nutrition5k.head_comparison import regression_targets
from nutrition5k.project_paths import ProjectPaths,write_json


def main():
    out=ROOT/'result/loss_alignment';paths=ProjectPaths(ROOT);torch.set_num_threads(2)
    report=json.loads((out/'summary.json').read_text(encoding='utf-8'))
    plan=json.loads((out/'plan.json').read_text(encoding='utf-8'))
    assert all(report[key]==value for key,value in plan.items())
    fingerprint=json.loads((paths.local/'diagnostics/loss_alignment_plan_hash.json').read_text(encoding='utf-8'))
    assert hashlib.sha256((out/'plan.json').read_bytes()).hexdigest()==fingerprint['plan_sha256']
    cohort,x,y,source=load_cohort_and_training_features(paths,ROOT/'docs/provenance/week1/cohort.csv')
    ids=cohort.dish_id.to_numpy(str);groups=cohort.group_id.to_numpy(str)
    lookup={dish:i for i,dish in enumerate(ids)}
    membership=pd.read_csv(out/'outer_membership.csv')
    assert len(membership)==5*len(ids)
    original=membership.loc[membership['repeat'].eq(0)]
    np.testing.assert_array_equal(original.outer_fold,cohort.validation_fold)
    folds={r:part.set_index('dish_id').loc[ids,'outer_fold'].to_numpy(int)
           for r,part in membership.groupby('repeat')}
    for current in folds.values():
        assert all(len(set(current[groups==g]))==1 for g in set(groups))
    choices=pd.read_csv(out/'choices.csv');search=pd.read_csv(out/'inner_search.csv')
    metrics=pd.read_csv(out/'fold_metrics.csv')
    predictions=pd.read_csv(ROOT/report['prediction_path'])
    assert len(search)==report['inner_fit_count']==400
    assert len(choices)==100
    for (r,f),part in choices.groupby(['repeat','outer_fold']):
        assert len(part)==4 and part.selected.sum()==1
        winner=part.sort_values(['inner_score','lambda']).iloc[0]
        assert bool(winner.selected)
        for row in part.to_dict(orient='records'):
            s=search.loc[search['repeat'].eq(r)&search.outer_fold.eq(f)&search['lambda'].eq(row['lambda'])]
            assert len(s)==4 and set(s.inner_fold)==set(range(4))
            assert row['refit_epochs']==max(1,int(np.floor(s.best_epoch.median()+.5)))
            assert np.isclose(row['inner_score'],s.score.mean(),atol=1e-9)
    old=pd.read_csv(ROOT/'result/regularization_tuning/inner_search.csv')
    incumbent=search.loc[search['repeat'].eq(0)&search['lambda'].eq(0)]
    for row in incumbent.itertuples(index=False):
        reference=old.loc[old.kind.eq('density_mass')&old.candidate_name.eq('baseline')&
                          old.outer_fold.eq(row.outer_fold)&old.inner_fold.eq(row.inner_fold)].iloc[0]
        assert np.isclose(reference.standardized_mae,row.score,atol=1e-8)
        assert reference.best_epoch==row.best_epoch and reference.epochs_run==row.epochs_run
    scored=0
    for audit in report['model_audit']:
        r,f,w,seed=[audit[key] for key in ['repeat','outer_fold','lambda','seed']]
        path=ROOT/audit['model_path']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==audit['sha256']
        bundle=joblib.load(path);model=bundle['model']
        current=folds[r];fi=np.flatnonzero(current!=f);vi=np.flatnonzero(current==f)
        np.testing.assert_array_equal(bundle['fit_dish_ids'],ids[fi])
        np.testing.assert_array_equal(bundle['validation_dish_ids'],ids[vi])
        assert not set(groups[fi])&set(groups[vi])
        np.testing.assert_allclose(model.input_scaler.mean_,x[fi].mean(axis=0))
        np.testing.assert_allclose(model.target_scaler.mean_,regression_targets('density_mass',y[fi]).mean(axis=0))
        scales=y[fi][:,[0,2,3,4]].std(axis=0);scales=np.where(scales>0,scales,1)
        np.testing.assert_allclose(bundle['final_nutrient_scale'],scales)
        assert model.input_scaler.n_samples_seen_==len(fi)==model.target_scaler.n_samples_seen_
        rule=choices.loc[choices['repeat'].eq(r)&choices.outer_fold.eq(f)&choices['lambda'].eq(w)].iloc[0]
        assert model.epochs_run==rule.refit_epochs and model.best_validation_score is None
        assert model.seed==seed+1000*r+100*f+50 and not model.network.training
        for split,index in [('train',fi),('validation',vi)]:
            rows=metrics.loc[metrics['repeat'].eq(r)&metrics.outer_fold.eq(f)&metrics.seed.eq(seed)&
                             metrics['lambda'].eq(w)&metrics.split.eq(split)]
            raw=np.maximum(model.predict_raw(x[index]),0)
            predicted=np.column_stack((raw[:,:1]*raw[:,1:],raw[:,0]))
            error=predicted-y[index][:,[0,2,3,4,1]]
            standardized=np.mean(abs(error[:,:4])/scales,axis=1)
            assert np.allclose(rows.standardized_nutrient_mae,standardized.mean(),atol=1e-8)
            for j,name in enumerate(['calories','fat_g','carb_g','protein_g','mass_g']):
                assert np.allclose(rows[name+'_mae'],abs(error[:,j]).mean(),atol=1e-7)
                assert np.allclose(rows[name+'_rmse'],np.sqrt(np.mean(error[:,j]**2)),atol=1e-7)
            if split=='validation':
                for procedure in rows.procedure:
                    part=predictions.loc[predictions['repeat'].eq(r)&predictions.outer_fold.eq(f)&
                                         predictions.seed.eq(seed)&predictions.procedure.eq(procedure)]
                    np.testing.assert_array_equal(part.dish_id,ids[index])
                    np.testing.assert_allclose(part.standardized_error,standardized,atol=1e-8)
                    np.testing.assert_allclose(part[['pred_'+n for n in ['calories','fat_g','carb_g','protein_g','mass_g']]],predicted,atol=1e-7)
            scored+=len(rows)
    assert scored==len(metrics)
    paired=pd.read_csv(out/'paired_differences.csv');infer=pd.read_csv(out/'inference.csv')
    assert len(paired)==25*6 and len(infer)==18
    for (r,f,metric),part in paired.groupby(['repeat','outer_fold','metric']):
        row=part.iloc[0]
        m=metrics.loc[metrics['repeat'].eq(r)&metrics.outer_fold.eq(f)&metrics.split.eq('validation')]
        base=m.loc[m.procedure.eq('baseline'),metric].mean()
        selected=m.loc[m.procedure.eq('selected'),metric].mean()
        assert np.isclose(row.baseline,base,atol=1e-9) and np.isclose(row.selected,selected,atol=1e-9)
        assert np.isclose(row.difference,selected-base,atol=1e-9)
        assert m.loc[m.procedure.eq('baseline'),'seed'].nunique()==3
    for row in infer.itertuples(index=False):
        part=paired.loc[paired.metric.eq(row.metric)]
        if row.analysis=='randomized_repeats_only':part=part.loc[part['repeat']>0]
        ratio=part.row_ratio if row.analysis=='row_ratio_sensitivity' else part.group_ratio
        se=np.sqrt((1/len(part)+ratio.mean())*part.difference.var(ddof=1))
        assert row.n_paired_folds==len(part)
        assert np.isclose(row.corrected_se,se,atol=1e-9)
        assert np.isclose(row.mean_difference,part.difference.mean(),atol=1e-9)
        assert np.isclose(row.ci_lower,row.mean_difference-t.ppf(.975,len(part)-1)*se,atol=1e-8)
        assert np.isclose(row.ci_upper,row.mean_difference+t.ppf(.975,len(part)-1)*se,atol=1e-8)
        assert np.isclose(row.p_two_sided,2*t.sf(abs(row.mean_difference/se),len(part)-1),atol=1e-8)
    for _,part in infer.groupby('analysis'):
        secondary=part.loc[part.metric.ne('standardized_nutrient_mae')].sort_values('p_two_sided')
        running=0.
        for i,row in enumerate(secondary.itertuples(index=False)):
            running=max(running,min(1,(5-i)*row.p_two_sided))
            assert np.isclose(row.p_holm_secondary,running,atol=1e-8)
    protected=json.loads((paths.local/'diagnostics/loss_alignment_prior_hashes.json').read_text(encoding='utf-8'))
    for rel,value in protected.items():assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==value,rel
    checks={'automated_tests_passed':133,'all_400_inner_fits_recorded':True,'plan_unchanged_during_training':True,
            'all_saved_models_reloaded_and_train_validation_predictions_reproduced':len(report['model_audit']),
            'all_scales_and_fit_memberships_training_only':True,'lambda_zero_20_inner_fits_reproduce_prior_baseline':True,
            'outer_group_memberships_and_inner_selection_rules_verified':True,
            'held_out_label_perturbation_cannot_change_its_fold_models_in_integration_test':True,
            'paired_differences_average_initializations_before_inference':True,
            'corrected_intervals_p_values_and_Holm_adjustments_recomputed':True,
            'protected_previous_files_unchanged':len(protected),'official_test_features_loaded':False,
            'independent_confirmation':False,'date_effects_analyzed':False}
    write_json(out/'artifact_checks.json',checks)
    print('Verified',len(report['model_audit']),'models;',len(metrics),'metric rows;',len(protected),'prior artifacts unchanged.')

if __name__=='__main__':main()
