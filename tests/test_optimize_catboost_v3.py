"""Leakage, ordering, masking and selection guards; no model fits or big data."""
import copy

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("catboost")
from src.models import optimize_catboost_v3 as experiment


def temporal_table():
    rows = []
    for date in ("2018-01-01", "2018-03-17", "2018-03-23", "2018-03-29"):
        for label in (0, 1):
            time = pd.Timestamp(date, tz="UTC") + pd.Timedelta(seconds=label)
            rows.append({"case_id": f"{date}-{label}", "group_id": f"{date}-{label}",
                         "prediction_time": time, "label_available_time": time+pd.Timedelta(days=60),
                         "label_future_event": label})
    return pd.DataFrame(rows)


def test_folds_enforce_maturity_order_grouping_and_disjoint_evaluations():
    table = temporal_table()
    used = set()
    for fit, val, record in experiment.temporal_folds(table):
        assert table.iloc[fit].label_available_time.lt(pd.Timestamp(record["evaluation_start"])).all()
        assert not set(fit) & set(val)
        assert not used & set(val)
        used.update(val)
    with pytest.raises(ValueError, match="chronological"):
        experiment.temporal_folds(table.iloc[::-1])
    broken = table.copy()
    broken.loc[2, "group_id"] = broken.loc[0, "group_id"]
    with pytest.raises(ValueError, match="leakage"):
        experiment.temporal_folds(broken)
    broken = table.copy()
    broken.loc[0, "label_available_time"] += pd.Timedelta(days=1)
    with pytest.raises(ValueError, match="60-day"):
        experiment.temporal_folds(broken)


def test_training_reader_pushes_only_training_predicate(monkeypatch):
    calls = []
    def read(path, **kwargs):
        calls.append(kwargs)
        return temporal_table().iloc[:2]
    monkeypatch.setattr(experiment.pd, "read_parquet", read)
    result = experiment.load_training_only("unused.parquet", ["feature"])
    assert len(result) == 2
    assert calls[0]["filters"] == [("label_available_time", "<", experiment.VALIDATION_START.to_pydatetime())]
    assert calls[0]["columns"][-1] == "feature"


def test_whole_identity_masking_is_deterministic_nonmutating_and_preserves_missing():
    frame = pd.DataFrame({"ctxV3_resource_1": ["actor-a", "actor-a", "actor-b", "", "NONE"],
                          "ctxV3_resource_2": ["actor-b", "actor-a", "actor-a", "NONE", ""],
                          "featA_spend_area": ["", "x", "x", "x", ""], "amount": [1., 2., 3., 4., 5.]})
    original = frame.copy(deep=True)
    masked, summary = experiment.mask_training_identities(frame, 1.)
    assert masked.ctxV3_resource_1.tolist() == [experiment.MASK]*3 + ["", "NONE"]
    assert masked.ctxV3_resource_2.tolist() == [experiment.MASK]*3 + ["NONE", ""]
    assert summary["ctxV3_resource_1"]["masked_identities"] == 2
    pd.testing.assert_frame_equal(frame, original)
    pd.testing.assert_frame_equal(masked[["featA_spend_area", "amount"]], frame[["featA_spend_area", "amount"]])
    a, _ = experiment.mask_training_identities(frame, .4)
    b, _ = experiment.mask_training_identities(frame, .4)
    pd.testing.assert_frame_equal(a, b)
    zero, _ = experiment.mask_training_identities(frame, 0.)
    # CatBoost categorical inputs are exposed as object strings; values must stay exact.
    pd.testing.assert_frame_equal(zero, frame, check_dtype=False)
    with pytest.raises(ValueError, match="fraction"):
        experiment.mask_training_identities(frame, 1.1)


def test_natural_unseen_groups_exclude_missing_and_do_not_depend_on_masking():
    train = pd.Series(["a", "b", "NONE", ""])
    evaluation = pd.Series(["a", "c", "NONE", ""])
    assert experiment.identity_status(train, evaluation).tolist() == ["seen", "unseen", "missing", "missing"]


def entry(name, aps, unseen):
    return {"name": name, "folds": [{"overall": {"average_precision": v}} for v in aps],
            "mean_average_precision": float(np.mean(aps)), "mean_precision_top10": .2,
            "std_average_precision": float(np.std(aps)),
            "stable_unseen_folds": 3, "mean_resource1_unseen_ap_stable_folds": unseen}


def test_selection_requires_cross_fold_improvement_and_unseen_guard():
    baseline = entry("baseline", [.2, .2, .2], .1)
    one_lucky_fold = entry("one", [.1, .1, .9], .2)
    harmful_to_unseen = entry("harm", [.3, .3, .3], .09)
    valid = entry("valid", [.21, .22, .19], .11)
    selected = experiment.choose_candidate([baseline, one_lucky_fold, harmful_to_unseen, valid])
    assert selected["name"] == "valid"
    assert experiment.choose_candidate([baseline, one_lucky_fold, harmful_to_unseen]) is None
    unstable = copy.deepcopy(valid)
    unstable["stable_unseen_folds"] = 1
    assert experiment.choose_candidate([baseline, unstable]) is None


def test_outer_access_requires_saved_training_only_selection(tmp_path, monkeypatch):
    monkeypatch.setattr(experiment, "path", lambda suffix: tmp_path / suffix)
    with pytest.raises(ValueError, match="Freeze"):
        experiment.outer_evaluation(None, None, None, None, None, None)


def test_outer_candidate_must_match_the_saved_choice(tmp_path):
    selection = tmp_path / "selection.json"
    selection.write_text('{"selected_name": "original"}')
    with pytest.raises(ValueError, match="differs"):
        experiment.outer_evaluation({"name": "changed"}, None, None, None, None, None,
                                    selection_file=selection)


@pytest.mark.parametrize("broken", [False, True])
def test_reader_local_indexes_are_ignored_but_case_values_must_match(tmp_path, monkeypatch, broken):
    selection = tmp_path / "selection.json"
    selection.write_text('{"selected_name": "candidate"}')
    train = temporal_table().iloc[:2].copy()
    independently_read = train.copy()
    independently_read.index = [101, 102]  # independent Parquet-filter row positions
    if broken:
        independently_read.iloc[0, independently_read.columns.get_loc("label_future_event")] = 1
    monkeypatch.setattr(experiment, "load_train_validation", lambda *args: (independently_read, pd.DataFrame(columns=["case_id"])))
    def stop_after_alignment(*args, **kwargs):
        raise RuntimeError("alignment passed")
    monkeypatch.setattr(experiment.pd, "read_parquet", stop_after_alignment)
    model = type("FittedStub", (), {"feature_names_": ["feature"]})()
    arguments = dict(selection_file=selection, fitted_model=model,
                     fit_metadata={"training_seconds": None, "training_masking": {}})
    if broken:
        with pytest.raises(AssertionError):
            experiment.outer_evaluation({"name": "candidate"}, train, None,
                                        pd.DataFrame({"feature": [0, 1]}), None, [], **arguments)
    else:
        with pytest.raises(RuntimeError, match="alignment passed"):
            experiment.outer_evaluation({"name": "candidate"}, train, None,
                                        pd.DataFrame({"feature": [0, 1]}), None, [], **arguments)


def test_documented_support_addendum_still_uses_only_inner_scores():
    from src.models.evaluate_optimized_catboost_v3 import select_training_candidate
    baseline = entry("baseline", [.2, .2, .2], .1)
    better = entry("candidate", [.21, .23, .22], .15)
    harmful = entry("harm", [.4, .4, .4], .05)
    for row in (baseline, better, harmful):
        for fold in row["folds"]:
            fold["resources"] = {"resource1_unseen": {"average_precision": row["mean_resource1_unseen_ap_stable_folds"]}}
    assert select_training_candidate([baseline, better, harmful])["name"] == "candidate"
    assert select_training_candidate([baseline, harmful]) is None


def test_metrics_use_average_precision_and_stable_within_group_top_k():
    # 10 tied scores; stable top-10% is the first case, not a random tie order.
    y = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 1])
    result = experiment.score_metrics(y, np.full(10, .2))
    assert result["average_precision"] == pytest.approx(.2)
    assert result["precision_top10"] == 1.
    assert result["recall_top10"] == .5
    assert result["unstable"]
    assert experiment.score_metrics(np.array([]), np.array([]))["average_precision"] is None
