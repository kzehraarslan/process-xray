import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("catboost")
from src.models import ablate_context_v3 as experiment
from src.models.predict_v2 import CATEGORICAL_FEATURES, FLOAT_FEATURES, INTEGER_FEATURES


def test_exactly_two_fits_with_raw_disjoint_groups_and_fixed_parameters(monkeypatch):
    features=json.loads((Path(__file__).resolve().parents[1]/"reports/ml_baseline_metrics_v2.json").read_text())["feature_columns"]
    values={name:"category" for name in CATEGORICAL_FEATURES}
    values.update({name:1.25 for name in FLOAT_FEATURES})
    values.update({name:0 for name in INTEGER_FEATURES})
    frame=pd.DataFrame([{**values,"label_future_event":i%2,
        "featA_spend_area":"", "ctxV3_resource_1":"NONE", "ctxV3_resource_2":"actor",
        "ctxV3_amount_1":10., "ctxV3_amount_2":20.,
        "featB_last2_transition":"Create Purchase Order Item -> "+activity}
        for i,activity in enumerate(["Vendor creates invoice"]*2+["Record Goods Receipt"]*2)])
    original=frame.copy(deep=True)
    fitted=[]
    class Model:
        classes_=[0,1]
        def __init__(self,**params):
            assert params==experiment.CONFIG
        def fit(self,X,y,**kwargs):
            assert set(kwargs)=={"cat_features"}
            fitted.append((X.copy(),kwargs["cat_features"]))
        def predict_proba(self,X): return np.array([[.8,.2],[.2,.8]]*2)
    monkeypatch.setattr(experiment.catboost,"CatBoostClassifier",Model)
    result=experiment.fit_groups(frame,frame,features)
    assert len(fitted)==2 and set(result)==set(experiment.GROUPS)
    for (name,columns),(X,cats) in zip(experiment.GROUPS.items(),fitted):
        assert list(X)==features+columns
        pd.testing.assert_frame_equal(X,original[features+columns],check_dtype=False)
        assert ("ctxV3_resource_1" in cats)==(name=="V3-resource-only")
        assert "ctxV3_amount_1" not in cats
        assert result[name]["validation_metrics"]["pr_auc"]==1
    pd.testing.assert_frame_equal(frame,original)


def test_previous_results_are_never_overwritten(tmp_path):
    output=tmp_path/"result.json"
    output.write_text("preserved")
    with pytest.raises(FileExistsError): experiment.run(output)
    assert output.read_text()=="preserved"
