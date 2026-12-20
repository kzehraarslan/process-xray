"""Research inference adapter tests, including saved model stage binding."""
import unittest
from pathlib import Path
import pandas as pd
from predict_landmark import make_online_features,load_update_model,predict_risk_update,FEATURES

ROOT=Path(__file__).parent
def events(n=5):
    t=pd.Timestamp('2018-01-01T00:00:00Z')
    return pd.DataFrame([{'event_order':i+1,'event_time':t+pd.Timedelta(days=i),'activity':'Create Purchase Order Item' if i==0 else 'Record Goods Receipt','resource':'NONE','cum_net_worth_eur':100.} for i in range(n)])
def x(q,k=3):return make_online_features(q,flow_type='normal',spend_area='',k=k)
class TestInference(unittest.TestCase):
    def test_valid_deadline(self):
        f,m=x(events(3))
        self.assertEqual(list(f),FEATURES)
        self.assertEqual(m['remaining_days'],59.)
        self.assertEqual(f['featB_cnt_record_goods_receipt'],2)
        self.assertEqual(f['featB_repeat_count'],1)
    def test_later_time_not_allowed(self):
        with self.assertRaises(ValueError):x(events(4))
    def test_coincident_target_rejection(self):
        e=events(4);e.loc[3,'event_time']=e.loc[2,'event_time'];e.loc[3,'activity']='Change Price'
        with self.assertRaises(ValueError):x(e)
    def test_naive_timestamps_rejected(self):
        e=events(3);e['event_time']=e.event_time.dt.tz_localize(None)
        with self.assertRaises(ValueError):x(e)
    def test_order_normalized_and_unique(self):
        e=events(3);e['event_order']=['1','2','10'];e=e.iloc[::-1]
        self.assertEqual(x(e)[0]['featA_first_activity'],'Create Purchase Order Item')
        e['event_order']=['1','01','2']
        with self.assertRaises(ValueError):x(e)
    def test_model_stage_guard(self):
        m=load_update_model(5,ROOT/'results')
        with self.assertRaises(ValueError):
            predict_risk_update(events(3),flow_type='normal',spend_area='',k=3,model=m)
        z=predict_risk_update(events(5),flow_type='normal',spend_area='',k=5,model=m)
        self.assertEqual(z['prefix_length'],5)
        self.assertTrue(0<=z['risk_score']<=1)
        self.assertFalse(z['score_calibrated'])
if __name__=='__main__':unittest.main()
