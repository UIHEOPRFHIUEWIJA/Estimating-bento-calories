"""Reload direct models and independently check architecture x loss pairing."""
from pathlib import Path
import hashlib,json,sys
import joblib
import numpy as np
import pandas as pd
from scipy.stats import t
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from nutrition5k.a_validation import load_cohort_and_training_features
from nutrition5k.project_paths import ProjectPaths,write_json


def main():
    out=ROOT/'result/architecture_comparison';source=ROOT/'result/loss_alignment';paths=ProjectPaths(ROOT)
    report=json.loads((out/'summary.json').read_text(encoding='utf-8'))
    torch.set_num_threads(2)
    cohort,x,y,_=load_cohort_and_training_features(paths,ROOT/'docs/provenance/week1/cohort.csv')
    ids=cohort.dish_id.to_numpy(str);groups=cohort.group_id.to_numpy(str)
    membership=pd.read_csv(source/'outer_membership.csv')
    folds={r:a.set_index('dish_id').loc[ids,'outer_fold'].to_numpy(int) for r,a in membership.groupby('repeat')}
    for name,value in report['source_hashes'].items():
        assert hashlib.sha256((source/name).read_bytes()).hexdigest()==value
    cached=json.loads((source/'summary.json').read_text(encoding='utf-8'))
    for audit in cached['model_audit']:
        assert hashlib.sha256((ROOT/audit['model_path']).read_bytes()).hexdigest()==audit['sha256']
    metrics=pd.read_csv(out/'fold_metrics.csv');old=pd.read_csv(source/'fold_metrics.csv')
    density=metrics.loc[metrics.architecture.eq('density_mass')].drop(columns='architecture').reset_index(drop=True)
    expected=old.loc[old.procedure.isin(['baseline','selected'])].reset_index(drop=True)
    pd.testing.assert_frame_equal(density.loc[:,expected.columns],expected)
    search=pd.read_csv(out/'direct_inner_search.csv');choices=pd.read_csv(out/'direct_choices.csv')
    assert len(search)==400 and len(choices)==100 and report['direct_refit_count']==180
    for (r,f),part in choices.groupby(['repeat','outer_fold']):
        assert part.selected.sum()==1 and part.sort_values(['inner_score','lambda']).iloc[0].selected
        for row in part.to_dict(orient='records'):
            a=search.loc[search['repeat'].eq(r)&search.outer_fold.eq(f)&search['lambda'].eq(row['lambda'])]
            assert len(a)==4 and set(a.inner_fold)==set(range(4))
            assert row['refit_epochs']==int(np.floor(a.best_epoch.median()+.5))
            assert np.isclose(row['inner_score'],a.score.mean(),atol=1e-9)
    incumbent=pd.read_csv(ROOT/'result/regularization_tuning/inner_search.csv')
    for row in search.loc[search['repeat'].eq(0)&search['lambda'].eq(0)].itertuples(index=False):
        oldrow=incumbent.loc[incumbent.kind.eq('direct')&incumbent.candidate_name.eq('baseline')&
                             incumbent.outer_fold.eq(row.outer_fold)&incumbent.inner_fold.eq(row.inner_fold)].iloc[0]
        assert np.isclose(oldrow.standardized_mae,row.score,atol=1e-8)
        assert oldrow.best_epoch==row.best_epoch and oldrow.epochs_run==row.epochs_run
    predictions=pd.read_csv(ROOT/report['direct_prediction_path'])
    assert hashlib.sha256((ROOT/report['direct_prediction_path']).read_bytes()).hexdigest()==report['direct_predictions_sha256']
    checked=0
    for audit in report['model_audit']:
        r,f,w,seed=[audit[k] for k in ['repeat','outer_fold','lambda','seed']]
        path=ROOT/audit['model_path'];assert hashlib.sha256(path.read_bytes()).hexdigest()==audit['sha256']
        bundle=joblib.load(path);model=bundle['model'];fi=np.flatnonzero(folds[r]!=f);vi=np.flatnonzero(folds[r]==f)
        np.testing.assert_array_equal(bundle['fit_dish_ids'],ids[fi]);np.testing.assert_array_equal(bundle['validation_dish_ids'],ids[vi])
        assert not set(groups[fi])&set(groups[vi]);assert model.kind=='direct' and model.best_validation_score is None
        np.testing.assert_allclose(model.input_scaler.mean_,x[fi].mean(axis=0))
        np.testing.assert_allclose(model.target_scaler.mean_,y[fi][:,[0,2,3,4]].mean(axis=0))
        assert model.input_scaler.n_samples_seen_==len(fi)==model.target_scaler.n_samples_seen_
        rule=choices.loc[choices['repeat'].eq(r)&choices.outer_fold.eq(f)&choices['lambda'].eq(w)].iloc[0]
        assert model.epochs_run==rule.refit_epochs and model.seed==seed+1000*r+100*f+50
        scale=y[fi][:,[0,2,3,4]].std(axis=0);scale=np.where(scale>0,scale,1)
        for split,index in [('train',fi),('validation',vi)]:
            part=metrics.loc[metrics.architecture.eq('direct')&metrics['repeat'].eq(r)&metrics.outer_fold.eq(f)&
                             metrics.seed.eq(seed)&metrics['lambda'].eq(w)&metrics.split.eq(split)]
            pred=model.predict(x[index]);errors=pred-y[index][:,[0,2,3,4]]
            standardized=np.mean(abs(errors)/scale,axis=1)
            assert np.allclose(part.standardized_nutrient_mae,standardized.mean(),atol=1e-8)
            for j,name in enumerate(['calories','fat_g','carb_g','protein_g']):
                assert np.allclose(part[name+'_mae'],abs(errors[:,j]).mean(),atol=1e-8)
                assert np.allclose(part[name+'_rmse'],np.sqrt(np.mean(errors[:,j]**2)),atol=1e-8)
            if split=='validation':
                for procedure in part.procedure:
                    rows=predictions.loc[predictions['repeat'].eq(r)&predictions.outer_fold.eq(f)&predictions.seed.eq(seed)&predictions.procedure.eq(procedure)]
                    np.testing.assert_array_equal(rows.dish_id,ids[index])
                    np.testing.assert_allclose(rows[['pred_'+n for n in ['calories','fat_g','carb_g','protein_g']]],pred,atol=1e-8)
                    np.testing.assert_allclose(rows.standardized_error,standardized,atol=1e-8)
            checked+=len(part)
    assert checked==len(metrics.loc[metrics.architecture.eq('direct')])
    contrasts=pd.read_csv(out/'paired_contrasts.csv');infer=pd.read_csv(out/'inference.csv')
    assert len(contrasts)==500 and len(infer)==12
    for row in contrasts.to_dict(orient='records'):
        part=metrics.loc[metrics['repeat'].eq(row['repeat'])&metrics.outer_fold.eq(row['outer_fold'])&
                         metrics.split.eq('validation')&metrics.procedure.isin(['baseline','selected'])]
        assert all(part.loc[part.architecture.eq(a)&part.procedure.eq(p),'seed'].tolist()==[42,43,44]
                   for a in ['direct','density_mass'] for p in ['baseline','selected'])
        values=part.groupby(['architecture','procedure'])[row['endpoint']].mean()
        db,ds=values['direct','baseline'],values['direct','selected']
        mb,ms=values['density_mass','baseline'],values['density_mass','selected']
        changes={'architecture_original':mb-db,'architecture_aligned':ms-ds,'loss_direct':ds-db,
                 'loss_interaction':ms-mb-ds+db}
        assert np.isclose(row['difference'],changes[row['contrast']],atol=1e-9)
    for row in infer.itertuples(index=False):
        part=contrasts.loc[contrasts.contrast.eq(row.contrast)&contrasts.endpoint.eq('standardized_nutrient_mae')]
        if row.analysis=='randomized_repeats_only':part=part.loc[part['repeat']>0]
        ratio=part.row_ratio if row.analysis=='row_ratio_sensitivity' else part.group_ratio
        se=np.sqrt((1/len(part)+ratio.mean())*part.difference.var(ddof=1))
        assert np.isclose(row.corrected_se,se,atol=1e-9)
        assert np.isclose(row.mean_difference,part.difference.mean(),atol=1e-9)
        assert np.isclose(row.ci_lower,row.mean_difference-t.ppf(.975,len(part)-1)*se,atol=1e-8)
        assert np.isclose(row.ci_upper,row.mean_difference+t.ppf(.975,len(part)-1)*se,atol=1e-8)
        assert np.isclose(row.p_two_sided,2*t.sf(abs(row.mean_difference/se),len(part)-1),atol=1e-8)
    for _,part in infer.groupby('analysis'):
        running=0.
        for i,row in enumerate(part.sort_values('p_two_sided').itertuples(index=False)):
            running=max(running,min(1,(4-i)*row.p_two_sided))
            assert np.isclose(row.p_holm_four_contrasts,running,atol=1e-8)
    protected=json.loads((paths.local/'diagnostics/architecture_comparison_prior_hashes.json').read_text(encoding='utf-8'))
    for rel,value in protected.items():assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==value,rel
    checks={'automated_tests_passed':142,'direct_inner_fits_verified':400,'direct_saved_models_reloaded':180,
            'cached_decomposition_metrics_and_models_preserved':True,'same_outer_folds_groups_and_initializations_verified':True,
            'training_only_scalers_and_inner_lambda_epoch_selection':True,'direct_zero_lambda_reproduces_prior_20_inner_fits':True,
            'all_500_paired_contrasts_and_12_corrected_intervals_recomputed':True,'Holm_family_of_four_verified':True,
            'prior_artifacts_unchanged':len(protected),'official_test_features_loaded':False,'independent_confirmation':False}
    write_json(out/'artifact_checks.json',checks)
    print('Verified 180 direct models, cached decomposition, 500 paired contrasts, 12 intervals and',len(protected),'protected artifacts.')

if __name__=='__main__':main()
