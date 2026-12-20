"""Small data-independent eligibility, label, and prefix isolation checks."""
import unittest
import pandas as pd
from benchmark_fixed_deadline import build_landmarks, TARGET

A='Create Purchase Order Item';B='Record Goods Receipt';C='Receive Order Confirmation';X='Change Price'
FEATURES=['featA_flow_type','featA_spend_area','featA_first_activity','featA_last_activity','featA_elapsed_seconds','featA_pred_hour','featA_pred_dayofweek','featB_unique_activity_count','featB_repeat_count','featB_has_repeat','featB_mean_step_seconds','featB_max_step_seconds','featB_last2_transition','featB_cnt_record_goods_receipt','ctxV3_resource_1','ctxV3_resource_2','ctxV3_amount_1','ctxV3_amount_2']
def fixture():
    layouts={
      'endpoint':[(0,A),(1,B),(2,C),(3,C),(4,C),(61,X)],
      'early':[(0,A),(1,B),(2,X),(3,C),(4,C)],
      'tie':[(0,A),(1,B),(2,C),(3,C),(4,C),(4,X)],
      'late':[(0,A),(1,B),(2,C),(3,C),(62,C),(63,X)],
      'negative':[(0,A),(1,B),(2,C),(3,C),(4,C),(5,C)],
      'at_deadline':[(0,A),(1,B),(2,C),(3,C),(61,C)],
    }
    rows=[];bases=[]
    for split in ('train','validation'):
        t=pd.Timestamp('2018-01-01' if split=='train' else '2018-06-01',tz='UTC')
        for key,layout in layouts.items():
            cid=f'{split}_{key}'
            pred=t+pd.Timedelta(days=1)
            for i,(day,act) in enumerate(layout,1):
                rows.append(dict(case_id=cid,event_order=i,event_time=t+pd.Timedelta(days=day),activity=act,resource='actor'+str(i),cum_net_worth_eur=float(i),purchase_document_id=cid,time_suspect=False))
            f=dict(zip(FEATURES,['normal','area',A,B,86400,0,pred.dayofweek,2,0,0,86400,86400,A+' -> '+B,1,'actor1','actor2',1.,2.]))
            bases.append(dict(case_id=cid,group_id=cid,partition=split,t2=pred,deadline=pred+pd.Timedelta(days=60),**{TARGET:int(key in {'endpoint','early','tie'})},**f))
    return pd.DataFrame(bases),pd.DataFrame(rows)
class LandmarkTests(unittest.TestCase):
    def test_inclusive_original_deadline_and_same_label(self):
        b,e=fixture();F,S=build_landmarks(b,e,FEATURES)
        for split in ['train','validation']:
            q=F[5][F[5].partition.eq(split)].set_index('case_id')
            self.assertEqual(set(q.index),{split+'_endpoint',split+'_negative'})
            self.assertEqual(q.loc[split+'_endpoint',TARGET],1)
            self.assertEqual(q.loc[split+'_endpoint','remaining_days'],57.)
            self.assertEqual(q.loc[split+'_negative',TARGET],0)
            self.assertEqual(S[5][split]['exclusions']['target_already_observed']['cases'],2)
            self.assertEqual(S[5][split]['exclusions']['not_reached_by_deadline']['cases'],1)
            self.assertEqual(S[5][split]['exclusions']['at_deadline']['cases'],1)
    def test_post_prefix_numerical_changes_do_not_affect_features(self):
        b,e=fixture();F,_=build_landmarks(b,e,FEATURES)
        e.loc[e.event_order>5,'cum_net_worth_eur']=999999.
        e.loc[e.event_order>5,'resource']='unseen-future-actor'
        G,_=build_landmarks(b,e,FEATURES)
        for k in (2,3,5):pd.testing.assert_frame_equal(F[k],G[k])
    def test_invalid_original_labels_fail_closed(self):
        b,e=fixture();b.loc[b.case_id.eq('train_endpoint'),TARGET]=0
        with self.assertRaises(AssertionError):build_landmarks(b,e,FEATURES)
if __name__=='__main__':unittest.main()
