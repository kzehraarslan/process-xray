import numpy as np
import pandas as pd
import pytest
from examples.export_predictions_v2_demo import COLUMNS,validate_export,write_checked_csv


def frame():
    return pd.DataFrame({'case_id':['0001','0002'],'prediction_time':['2018-10-01T01:02:03+00:00']*2,
                         'risk_score':[np.nextafter(.3,1.),.40236694583499255],
                         'model_version':['v2_random_forest']*2})


def test_four_column_export_round_trips_exactly_and_preserves_ids(tmp_path):
    data=frame();loaded=write_checked_csv(data,tmp_path/'predictions.csv')
    assert list(loaded)==COLUMNS and loaded.case_id.tolist()==['0001','0002']
    np.testing.assert_array_equal(loaded.risk_score,data.risk_score)
    assert not any(c.startswith('label') for c in loaded)
    with pytest.raises(FileExistsError):write_checked_csv(data,tmp_path/'predictions.csv')


@pytest.mark.parametrize('problem',['label','duplicate','nan','out_of_range','missing','wrong_model'])
def test_invalid_or_extra_export_data_rejected(problem):
    data=frame()
    if problem=='label':data['label_future_event']=[0,1]
    elif problem=='duplicate':data.loc[1,'case_id']='0001'
    elif problem=='nan':data.loc[0,'risk_score']=np.nan
    elif problem=='out_of_range':data.loc[0,'risk_score']=1.01
    elif problem=='missing':data.loc[0,'prediction_time']=None
    else:data.loc[0,'model_version']='experimental_v3'
    with pytest.raises(ValueError):validate_export(data)
