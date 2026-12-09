"""Direct/decomposition loss symmetry and equal-budget paired comparisons."""
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import pytest
import torch

from nutrition5k.head_comparison import NNConfig,fit_nn
from nutrition5k.loss_alignment import differentiable_nutrients,alignment_loss,fit_aligned
from nutrition5k.architecture_comparison import paired_contrasts,run_architecture_comparison
from nutrition5k.project_paths import ProjectPaths


def targets():
    x=np.arange(10,dtype=float)
    return np.column_stack((100+10*x,50+5*x,5+x,10+x,8+x))


def test_direct_final_loss_is_differentiable_and_zero_weight_is_exact_incumbent():
    z=torch.tensor([[10.,2.,1.,3.]],requires_grad=True)
    raw=differentiable_nutrients(z,torch.zeros(4),torch.ones(4),kind='direct')
    torch.testing.assert_close(raw,z)
    loss=alignment_loss(z,torch.zeros_like(z),torch.zeros_like(z),torch.zeros(4),torch.ones(4),torch.ones(4),.3,kind='direct')
    torch.testing.assert_close(loss,(z*z).mean()+.3*z.abs().mean())
    loss.backward();assert torch.all(z.grad>0)
    x=np.arange(30,dtype=float).reshape(10,3);y=targets()
    config=NNConfig(hidden_dim=4,max_epochs=2,patience=1,batch_size=8)
    a=fit_nn('direct',x,y,config,seed=9,epochs=2)
    b=fit_aligned(x,y,0,config,kind='direct',seed=9,epochs=2)
    np.testing.assert_array_equal(a.predict(x),b.predict(x))
    c=fit_aligned(x[:8],y[:8],.3,config,kind='direct',seed=9,validation=(x[8:]+999,y[8:]))
    np.testing.assert_allclose(c.input_scaler.mean_,x[:8].mean(axis=0))
    np.testing.assert_allclose(c.target_scaler.mean_,y[:8][:,[0,2,3,4]].mean(axis=0))
    assert c.predict(x).shape==(10,4)


def test_paired_interaction_is_difference_of_loss_improvements_and_seeds_are_averaged():
    rows=[]
    for arch,proc,value in [('direct','baseline',10),('direct','selected',8),('density_mass','baseline',12),('density_mass','selected',7)]:
        for seed in [42,43]:
            rows.append({'architecture':arch,'procedure':proc,'repeat':0,'outer_fold':0,'seed':seed,
                         'split':'validation','n':2,'fit_count':8,'validation_groups':2,'fit_groups':8,
                         **{metric:value for metric in ['standardized_nutrient_mae','calories_mae','fat_g_mae','carb_g_mae','protein_g_mae']}})
    contrasts=paired_contrasts(pd.DataFrame(rows))
    a=contrasts.query('endpoint=="standardized_nutrient_mae"').set_index('contrast').difference
    assert a.to_dict()=={'architecture_original':2.,'architecture_aligned':-1.,'loss_direct':-2.,'loss_interaction':-3.}
    assert len(contrasts)==20


@pytest.mark.parametrize('problem',['missing_seed','duplicate_seed','different_counts'])
def test_inference_rejects_unpaired_initializations_or_sample_counts(problem):
    rows=[]
    for arch in ['direct','density_mass']:
        for procedure in ['baseline','selected']:
            for seed in [42,43]:
                rows.append({'architecture':arch,'procedure':procedure,'repeat':0,'outer_fold':0,'seed':seed,
                             'split':'validation','n':2,'fit_count':8,'validation_groups':2,'fit_groups':8,
                             **{metric:1. for metric in ['standardized_nutrient_mae','calories_mae','fat_g_mae','carb_g_mae','protein_g_mae']}})
    if problem=='missing_seed':rows.pop()
    elif problem=='duplicate_seed':rows.append(rows[-1].copy())
    else:rows[-1]['n']=3
    with pytest.raises(ValueError):paired_contrasts(pd.DataFrame(rows))


def test_runner_reuses_cached_density_without_test_loading_and_saves_train_only_direct_models(tmp_path,monkeypatch):
    import nutrition5k.loss_alignment as loss
    import nutrition5k.architecture_comparison as architecture
    torch.set_num_threads(1)
    paths=ProjectPaths(tmp_path);paths.features.mkdir(parents=True)
    ids=np.asarray([f'dish_{i}' for i in range(10)]);folds=np.arange(10)%5
    cohort=pd.DataFrame({'dish_id':ids,'split':'train','group_id':[f'g_{i}' for i in range(10)],'validation_fold':folds})
    cp=tmp_path/'docs/provenance/week1/cohort.csv';cp.parent.mkdir(parents=True);cohort.to_csv(cp,index=False)
    source=paths.features/'train_resnet18.npz';source.write_bytes(b'train fixture')
    (paths.features/'test_resnet18.npz').write_bytes(b'poisoned test')
    x=np.arange(30,dtype=float).reshape(10,3)/10;y=targets()
    loader=lambda *args:(cohort,x,y,source)
    monkeypatch.setattr(loss,'load_cohort_and_training_features',loader)
    monkeypatch.setattr(architecture,'load_cohort_and_training_features',loader)
    config=NNConfig(hidden_dim=4,max_epochs=2,patience=1,batch_size=8)
    prior=loss.run_loss_alignment(paths,config=config,weights=(0.,.1),repeats=1,seeds=(42,),cpu_threads=1)
    oldhash={audit['model_path']:hashlib.sha256((tmp_path/audit['model_path']).read_bytes()).hexdigest() for audit in prior['model_audit']}
    real_load=np.load
    def guard(path,*args,**kwargs):
        assert 'test_resnet18' not in str(path)
        return real_load(path,*args,**kwargs)
    monkeypatch.setattr(np,'load',guard)
    report=run_architecture_comparison(paths,cpu_threads=1)
    assert report['inner_fit_count']==40 and report['direct_refit_count']==10
    assert report['cached_density_refit_count']==10 and report['official_test_features_loaded'] is False
    for audit in report['model_audit']:
        bundle=joblib.load(tmp_path/audit['model_path']);model=bundle['model']
        fold=audit['outer_fold']
        assert model.kind=='direct' and model.best_validation_score is None
        np.testing.assert_array_equal(bundle['fit_dish_ids'],ids[folds!=fold])
        np.testing.assert_allclose(model.input_scaler.mean_,x[folds!=fold].mean(axis=0))
    for rel,value in oldhash.items():assert hashlib.sha256((tmp_path/rel).read_bytes()).hexdigest()==value
    metrics=pd.read_csv(tmp_path/'result/architecture_comparison/fold_metrics.csv')
    assert set(metrics.architecture)=={'direct','density_mass'}
    assert len(pd.read_csv(tmp_path/'result/architecture_comparison/paired_contrasts.csv'))==100
    with pytest.raises(FileExistsError):run_architecture_comparison(paths)


@pytest.mark.parametrize('name',['../escape','nested/name',''])
def test_output_guard(name):
    with pytest.raises(ValueError):run_architecture_comparison(experiment_name=name)
