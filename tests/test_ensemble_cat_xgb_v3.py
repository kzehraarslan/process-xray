"""Score-only ensemble regressions; no model fits or large datasets."""
import numpy as np
import pandas as pd
import pytest

from src.models.ensemble_cat_xgb_v3 import (
    agreement, blend, choose_candidate, percentiles, validate_aligned,
)


def test_midranks_preserve_ties_and_are_label_free_batch_relative():
    np.testing.assert_allclose(percentiles([10., 10., 20., 30.]), [.25, .25, .625, .875])
    np.testing.assert_allclose(percentiles([3., 3., 3.]), [.5, .5, .5])
    np.testing.assert_array_equal(percentiles([1., 2., 3.]), percentiles([10., 20., 30.]))
    assert percentiles([1., 2.])[0] != percentiles([1., 2., 3.])[0]


def test_raw_and_rank_blends_preserve_endpoints_and_do_not_mutate_inputs():
    a, b = np.array([.1, .4, .9]), np.array([.8, .2, .1])
    original = a.copy()
    np.testing.assert_array_equal(blend(a, b, 1., "raw"), a)
    np.testing.assert_array_equal(blend(a, b, 0., "raw"), b)
    np.testing.assert_allclose(blend(a, b, .75, "raw"), .75*a+.25*b)
    np.testing.assert_allclose(blend(a, b, .5, "rank"), .5*percentiles(a)+.5*percentiles(b))
    np.testing.assert_array_equal(a, original)
    with pytest.raises(ValueError):
        blend(a, b[:2], .5, "raw")
    with pytest.raises(ValueError):
        blend(a, b, .5, "probability")
    with pytest.raises(ValueError):
        blend(a, [np.nan]*3, .5, "raw")


def test_positive_top_decile_complementarity_counts_unique_cases():
    y = np.array([1, 1]+[0]*18)
    a, b = np.zeros(20), np.zeros(20)
    a[[0, 2]], b[[1, 2]] = [1., .9], [1., .9]
    result = agreement(y, a, b)
    assert result["top10_k_each_model"] == 2 and result["top10_shared_cases"] == 1
    assert result["top10_overlap_fraction"] == .5
    assert result["shared_top10_positive_cases"] == 0
    assert result["cat_only_top10_positive_cases"] == result["xgb_only_top10_positive_cases"] == 1
    assert result["union_top10_positive_cases"] == 2 and result["union_positive_recall"] == 1.


def test_alignment_rejects_duplicates_reordering_and_changed_labels():
    a = pd.DataFrame({"case_id": ["a", "b"], "label": [0, 1]})
    validate_aligned(a, a.copy(), ["a", "b"], [0, 1], "label", "label")
    for bad in [a.iloc[::-1], a.assign(case_id=["a", "a"]), a.assign(label=[1, 0])]:
        with pytest.raises(ValueError):
            validate_aligned(a, bad, ["a", "b"], [0, 1], "label", "label")


def candidate(weight, aps, p10, unseen, method="raw"):
    return {"cat_weight": weight, "method": method,
            "folds": [{"overall": {"average_precision": ap}} for ap in aps],
            "mean_ap": float(np.mean(aps)), "mean_p10": p10, "minimum_fold_ap": min(aps),
            "supported_unseen_folds": [1], "supported_unseen_mean_ap": unseen}


def test_fixed_gate_uses_ap_precision_temporal_consistency_and_supported_unseen():
    baseline = candidate(1., [.1, .1, .3], .15, .1)
    valid = candidate(.75, [.12, .12, .31], .16, .11)
    high_ap_bad_precision = candidate(.5, [.3, .3, .4], .14, .2)
    high_ap_bad_unseen = candidate(.25, [.3, .3, .4], .2, .09)
    one_lucky_fold = candidate(0., [.09, .09, .8], .2, .2)
    assert choose_candidate([baseline, valid, high_ap_bad_precision, high_ap_bad_unseen, one_lucky_fold]) is valid
    assert choose_candidate([baseline, high_ap_bad_precision, high_ap_bad_unseen, one_lucky_fold]) is baseline


def test_no_supported_unseen_data_retains_catboost_without_relaxing_the_gate():
    baseline = candidate(1., [.1, .1, .3], .15, None)
    good_ap = candidate(.5, [.2, .2, .4], .2, None)
    baseline["supported_unseen_folds"] = []
    good_ap["supported_unseen_folds"] = []
    assert choose_candidate([baseline, good_ap]) is baseline
