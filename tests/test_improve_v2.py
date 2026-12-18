import numpy as np
import pandas as pd
import pytest

pytest.importorskip("catboost")
from src.models.improve_v2 import metrics, categorical_shift, numeric_shift, cohort_errors, post_shift_feasibility, ABLATIONS, run


def test_top_metrics_have_correct_denominators_and_stable_ties():
    y = np.array([1, 0, 1] + [0]*17)
    scores = np.array([.9, .9, .8] + [.1]*17)
    result = metrics(y, scores)
    assert result["precision_top5"] == 1
    assert result["precision_top10"] == .5
    assert result["recall_top10"] == .5
    assert result["positive_prevalence"] == .1
    assert metrics(y, scores, .99)["pr_auc"] == result["pr_auc"]
    assert metrics(y, scores, .99)["recall"] == 0


def test_distribution_shift_detects_changes_without_validation_bin_fitting():
    assert categorical_shift(pd.Series(["a"]*10), pd.Series(["b"]*10)) == 1
    train = pd.Series(np.arange(100))
    same = numeric_shift(train, train)
    changed = numeric_shift(train, train + 1000)
    assert same["psi"] == 0
    assert changed["psi"] > 0
    assert same["training_bin_edges"] == changed["training_bin_edges"]


def test_cohort_error_counts_and_prevalence():
    table = pd.DataFrame({"prediction_time": pd.to_datetime(["2018-06-01"]*4, utc=True),
                          "featB_last2_transition": ["a"]*4, "featA_flow_type": ["flow"]*4,
                          "label_future_event": [0, 1, 1, 0]})
    cohort = cohort_errors(table, np.array([.8,.1,.9,.1]))["month"][0]
    assert (cohort["FP"], cohort["FN"], cohort["TP"]) == (1,1,1)
    assert cohort["prevalence"] == .5


def test_ablations_are_nested_and_post_shift_window_is_not_fresh():
    assert set(ABLATIONS["RF-no-transition"]) < set(ABLATIONS["RF-no-activity-identities"])
    assert set(ABLATIONS["RF-no-calendar"]) == {"featA_pred_hour", "featA_pred_dayofweek"}
    feasibility = post_shift_feasibility()
    assert feasibility["latest_mature_prediction"] == "2018-11-18 00:00:00+00:00"
    assert not feasibility["fresh_independent_post_september_holdout"]


def test_existing_report_cannot_be_replaced(tmp_path):
    path = tmp_path/"results.json"
    path.write_text("preserve")
    with pytest.raises(FileExistsError):
        run(path)
    assert path.read_text() == "preserve"
