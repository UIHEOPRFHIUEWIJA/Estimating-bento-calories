"""Loss gradients, train-only scales, nested isolation and corrected paired inference."""
from dataclasses import replace

import joblib
import numpy as np
import pandas as pd
import pytest
import torch
from scipy import stats

from nutrition5k.head_comparison import NNConfig, fit_nn, regression_targets
from nutrition5k.loss_alignment import (
    alignment_loss, differentiable_nutrients, fit_aligned, repeated_folds,
    corrected_interval, holm_adjust, run_loss_alignment,
)
from nutrition5k.project_paths import ProjectPaths


def targets(n=10):
    i=np.arange(n,dtype=float)
    return np.column_stack((100+10*i,50+5*i,5+i,10+i,8+i))


def test_differentiable_product_matches_nonnegative_inference_and_backpropagates():
    z=torch.tensor([[10.,2.,.1,.2,.3]],requires_grad=True)
    pred=differentiable_nutrients(z,torch.zeros(5),torch.ones(5))
    np.testing.assert_allclose(pred.detach(),[[20,1,2,3]])
    pred.sum().backward()
    assert z.grad[0,0]>0 and torch.all(z.grad[0,1:]>0)
    negative=differentiable_nutrients(torch.tensor([[-1.,2.,1.,1.,1.]]),torch.zeros(5),torch.ones(5))
    np.testing.assert_array_equal(negative,torch.zeros((1,4)))


def test_aligned_loss_is_original_plus_scaled_nutrition_mae():
    z=torch.tensor([[10.,2.,.1,.2,.3]],requires_grad=True)
    intermediate=torch.zeros_like(z)
    actual=torch.zeros((1,4))
    args=(z,intermediate,actual,torch.zeros(5),torch.ones(5),torch.ones(4))
    original=torch.mean(z*z)
    torch.testing.assert_close(alignment_loss(*args,0),original)
    torch.testing.assert_close(alignment_loss(*args,.3),original+.3*torch.tensor(26/4))
    with pytest.raises(ValueError):alignment_loss(*args,-1)


def test_zero_weight_reproduces_existing_optimizer_exactly():
    torch.set_num_threads(1)
    x=np.arange(30,dtype=float).reshape(10,3);y=targets()
    config=NNConfig(hidden_dim=4,max_epochs=3,patience=1,batch_size=5)
    a=fit_nn('density_mass',x,y,config,epochs=3,seed=7)
    b=fit_aligned(x,y,0,config,epochs=3,seed=7)
    np.testing.assert_array_equal(a.predict_raw(x),b.predict_raw(x))


def test_positive_loss_uses_training_only_scales_and_validation_controls_only_stopping():
    torch.set_num_threads(1)
    x=np.arange(30,dtype=float).reshape(10,3);y=targets()
    config=NNConfig(hidden_dim=4,max_epochs=3,patience=1,batch_size=5)
    a=fit_aligned(x[:8],y[:8],.3,config,seed=8,validation=(x[8:]+1000,y[8:]))
    np.testing.assert_allclose(a.input_scaler.mean_,x[:8].mean(axis=0))
    np.testing.assert_allclose(a.target_scaler.mean_,regression_targets('density_mass',y[:8]).mean(axis=0))
    assert a.input_scaler.n_samples_seen_==8
    assert 1<=a.best_epoch<=a.epochs_run<=3
    b=fit_aligned(x[:8],y[:8],.3,config,seed=8,epochs=2)
    c=fit_aligned(x[:8],y[:8],.3,config,seed=8,epochs=2)
    np.testing.assert_array_equal(b.predict(x),c.predict(x))
    assert b.best_validation_score is None and not b.network.training


def test_repeated_folds_preserve_original_and_dependency_groups_without_labels():
    x=np.arange(60).reshape(20,3);groups=np.repeat(np.arange(10),2);original=np.repeat(np.arange(10)%5,2)
    a=repeated_folds(x,groups,original,repeats=3)
    b=repeated_folds(x+10000,groups,original,repeats=3)
    np.testing.assert_array_equal(a,b)
    np.testing.assert_array_equal(a[0],original)
    assert any(not np.array_equal(original,row) for row in a[1:])
    for row in a:
        assert set(row)==set(range(5))
        assert all(len(set(row[groups==g]))==1 for g in set(groups))


def test_corrected_interval_inflates_naive_variance_and_is_symmetric():
    d=np.array([-.1,.2,-.3,.1,-.2])
    result=corrected_interval(d,np.full(5,.25))
    expected=np.sqrt((1/5+.25)*np.var(d,ddof=1))
    assert result['corrected_se']==pytest.approx(expected)
    assert expected>np.std(d,ddof=1)/np.sqrt(5)
    margin=stats.t.ppf(.975,4)*expected
    assert result['ci_lower']==pytest.approx(d.mean()-margin)
    opposite=corrected_interval(-d,np.full(5,.25))
    assert result['ci_upper']==pytest.approx(-opposite['ci_lower'])
    assert result['p_two_sided']==pytest.approx(opposite['p_two_sided'])
    assert corrected_interval(np.zeros(5),np.ones(5))['p_two_sided']==1
    with pytest.raises(ValueError):corrected_interval([1],[.25])


def test_holm_adjustment_preserves_order_and_controls_secondary_family():
    np.testing.assert_allclose(holm_adjust([.01,.04,.03]),[.03,.06,.06])
    with pytest.raises(ValueError):holm_adjust([np.nan])


def test_runner_outer_truth_does_not_change_its_models_or_selected_weight_and_no_test_load(tmp_path,monkeypatch):
    import nutrition5k.loss_alignment as module
    x=np.arange(30,dtype=float).reshape(10,3)/10;y=targets()
    ids=np.array([f'dish_{i}' for i in range(10)]);folds=np.arange(10)%5
    cohort=pd.DataFrame({'dish_id':ids,'split':'train','group_id':[f'g_{i}' for i in range(10)],'validation_fold':folds})
    config=NNConfig(hidden_dim=4,max_epochs=2,patience=1,batch_size=8)
    real_load=np.load
    def guarded_load(path,*args,**kwargs):
        assert 'test_resnet18' not in str(path)
        return real_load(path,*args,**kwargs)
    monkeypatch.setattr(np,'load',guarded_load)
    results=[]
    for iteration in range(2):
        paths=ProjectPaths(tmp_path/str(iteration));paths.features.mkdir(parents=True)
        source=paths.features/'train_resnet18.npz';source.write_bytes(b'train fixture')
        (paths.features/'test_resnet18.npz').write_bytes(b'must not load')
        cp=paths.root/'docs/provenance/week1/cohort.csv';cp.parent.mkdir(parents=True);cohort.to_csv(cp,index=False)
        current=y.copy()
        if iteration:current[folds==0,0]+=1000
        monkeypatch.setattr(module,'load_cohort_and_training_features',lambda *args:(cohort,x,current,source))
        report=run_loss_alignment(paths,config=config,weights=(0.,.1),repeats=1,seeds=(42,),cpu_threads=1)
        assert report['inner_fit_count']==40
        assert report['refit_count']==10
        assert report['official_test_features_loaded'] is False
        choices=pd.read_csv(paths.root/'result/loss_alignment/choices.csv')
        saved=[]
        for weight in [0.,.1]:
            bundle=joblib.load(paths.local/f'models/loss_alignment/repeat_0/fold_0_lambda_{weight:g}_seed_42.joblib')
            np.testing.assert_array_equal(bundle['fit_dish_ids'],ids[folds!=0])
            np.testing.assert_allclose(bundle['model'].input_scaler.mean_,x[folds!=0].mean(axis=0))
            saved.append(bundle['model'])
        results.append((choices.query('outer_fold==0').reset_index(drop=True),saved))
        with pytest.raises(FileExistsError):run_loss_alignment(paths,config=config,weights=(0.,.1),repeats=1,seeds=(42,))
    pd.testing.assert_frame_equal(results[0][0],results[1][0])
    for a,b in zip(results[0][1],results[1][1]):
        np.testing.assert_array_equal(a.predict_raw(x),b.predict_raw(x))


@pytest.mark.parametrize('name',['../escape','nested/name',''])
def test_output_path_guard(name):
    with pytest.raises(ValueError):run_loss_alignment(experiment_name=name)
