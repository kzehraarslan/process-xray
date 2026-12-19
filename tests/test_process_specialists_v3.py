"""Training-only score alignment and exact fallback; no large data or fits."""
import numpy as np
import pandas as pd
import pytest

from src.models.process_specialists_v3 import (
    balanced_ratio, identify_cohorts, normalize_specialist, routed_scores,
    select_candidate, supported,
)


def test_balanced_odds_correction_is_monotone_and_preserves_boundaries():
    p=np.array([0.,.1,.5,.9,1.])
    result=normalize_specialist(p,10.,20.)
    assert result[0]==0. and result[-1]==1. and np.all(np.diff(result)>0)
    assert result[2]==pytest.approx(1/3)
    np.testing.assert_allclose(normalize_specialist(p,20.,20.),p,rtol=0,atol=1e-15)
    # Algebraic normalization returns the same global-weighted score for a shared
    # underlying unweighted probability, despite two different fit class ratios.
    posterior=np.array([.02,.1,.5])
    def weighted(p,w):return w*p/(1-p+w*p)
    np.testing.assert_allclose(normalize_specialist(weighted(posterior,30.),10.,30.),weighted(posterior,10.))
    with pytest.raises(ValueError):normalize_specialist([np.nan],10.,20.)
    with pytest.raises(ValueError):normalize_specialist([.5],10.,0.)


def test_support_is_checked_on_fit_only_and_class_weights_use_fit_counts():
    assert not supported(np.array([1]*18+[0]*499))
    assert supported(np.array([1]*20+[0]*180))
    assert not supported(np.array([1]*20+[0]*19))
    assert balanced_ratio([0,0,0,1])==3.
    with pytest.raises(ValueError):balanced_ratio([0,0])


def test_fallback_is_exact_and_conservative_route_only_changes_known_cohorts():
    g=np.array([.2,.3,.4,.5]);transitions=np.array(['invoice','goods','other','invoice'])
    original=g.copy();specialists={'invoice':np.array([.6,.7])}
    direct=routed_scores(g,specialists,transitions,1.)
    np.testing.assert_array_equal(direct,[.6,.3,.4,.7])
    conservative=routed_scores(g,specialists,transitions,.25)
    np.testing.assert_allclose(conservative,[.3,.3,.4,.55])
    np.testing.assert_array_equal(g,original)
    np.testing.assert_array_equal(routed_scores(g,{},transitions,1.),g)
    with pytest.raises(ValueError):routed_scores(g,{'invoice':np.array([.1])},transitions,1.)


def test_cohorts_come_from_observed_transition_values_and_dominance():
    rows=[]
    for activity,count in [('Vendor creates invoice',5),('Record Goods Receipt',4),('Other',1)]:
        for i in range(count):
            rows.append({'featA_first_activity':'Create Purchase Order Item','featA_last_activity':activity,
                         'featB_last2_transition':'Create Purchase Order Item -> '+activity,'label_future_event':i%2})
    frame=pd.DataFrame(rows);result=identify_cohorts(frame)
    assert result['invoice']['cases']==5 and result['invoice']['positives']==2
    assert result['goods_receipt']['cases']==4 and result['goods_receipt']['positives']==2
    assert result['invoice']['transition'] in frame.featB_last2_transition.tolist()
    frame.loc[0,'featB_last2_transition']='inconsistent'
    with pytest.raises(ValueError,match='Ambiguous'):identify_cohorts(frame)


def candidate(name,aps,p10,unseen,share):
    return {'name':name,'folds':[{'overall':{'average_precision':ap}} for ap in aps],
            'mean_ap':float(np.mean(aps)),'mean_p10':p10,'sd_ap':float(np.std(aps)),
            'supported_unseen_folds':1,'supported_unseen_ap':unseen,'specialist_share':share}


def test_training_only_selection_prefers_joint_improvement_without_silent_guard_relaxation():
    base=candidate('global',[.1,.1,.3],.15,.1,0.)
    robust=candidate('conservative',[.12,.13,.31],.16,.11,.25)
    overfit=candidate('routing',[.4,.4,.4],.1,.05,1.)
    assert select_candidate(base,[robust,overfit]) is robust
    assert robust['joint_guard_passed'] and not overfit['joint_guard_passed']
    exploratory=select_candidate(base,[overfit])
    assert exploratory is overfit and not exploratory['joint_guard_passed']
