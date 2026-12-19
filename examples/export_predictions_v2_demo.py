"""Export approved V2 scores only; no training or model/data modification.

python -B examples/export_predictions_v2_demo.py --output /tmp/predictions_v2_demo.csv
Use a new verification path too when repeating a completed export.
"""
import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.models import predict_v2
from src.models.prepared_cases_v2 import PreparedCaseAdapter

MODEL=ROOT/'data/processed/best_baseline_model_v2.joblib'
DATASET=ROOT/'data/samples/prefix_features_v2_demo.parquet'
OUTPUT=ROOT/'data/samples/predictions_v2_demo.csv'
VERIFICATION=ROOT/'reports/predictions_v2_demo_verification.json'
COLUMNS=['case_id','prediction_time','risk_score','model_version']
MODEL_SHA='82c1763cd40e24bbc12f3f3b801dd519db99d2b1c7c4529721d1ffd14c456bcd'
DATASET_SHA='2584540d20f1b194b67d3842a1b75d529eb0b49c0752892cf76572438cf92deb'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_export(frame):
    if list(frame)!=COLUMNS:raise ValueError('Export must contain exactly the four approved columns in order.')
    if frame.empty or frame.isna().any().any():raise ValueError('Empty export or missing values.')
    if not frame.case_id.map(lambda v:isinstance(v,str) and bool(v.strip())).all():raise ValueError('Invalid case IDs.')
    if frame.case_id.duplicated().any():raise ValueError('Duplicate case IDs.')
    if not (np.isfinite(frame.risk_score).all() and frame.risk_score.between(0,1).all()):raise ValueError('Invalid risk scores.')
    if not frame.model_version.eq(predict_v2.MODEL_VERSION).all():raise ValueError('Unexpected model version.')
    pd.to_datetime(frame.prediction_time,utc=True,errors='raise')


def write_checked_csv(frame,output):
    validate_export(frame)
    output=Path(output)
    if output.exists():raise FileExistsError(f'Refusing to overwrite {output}')
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x',encoding='utf-8',newline='') as stream:
        frame.to_csv(stream,index=False,float_format='%.17g',lineterminator='\n')
    loaded=pd.read_csv(output,dtype={'case_id':'string'},converters={'risk_score':float})
    validate_export(loaded)
    if loaded.case_id.tolist()!=frame.case_id.tolist():raise ValueError('CSV case order changed.')
    if not np.array_equal(loaded.risk_score.to_numpy(),frame.risk_score.to_numpy()):raise ValueError('CSV float round trip changed scores.')
    if not np.array_equal(pd.to_datetime(loaded.prediction_time,utc=True).to_numpy(),pd.to_datetime(frame.prediction_time,utc=True).to_numpy()):
        raise ValueError('CSV timestamps changed.')
    return loaded


def run(output=OUTPUT,verification=VERIFICATION):
    output,verification=Path(output).resolve(),Path(verification).resolve()
    if output.exists() or verification.exists():raise FileExistsError('Choose fresh output and verification paths; existing files are preserved.')
    if output==verification or output in [MODEL,DATASET] or verification in [MODEL,DATASET]:raise ValueError('Output paths must be distinct from inputs.')
    if sha(MODEL)!=MODEL_SHA or sha(DATASET)!=DATASET_SHA:raise ValueError('Approved model or demo checksum mismatch.')
    table=pd.read_parquet(DATASET)
    model=predict_v2.load_model(MODEL)
    if type(model).__name__!='Pipeline' or type(model.named_steps['classifier']).__name__!='RandomForestClassifier':
        raise ValueError('Expected the approved V2 Random Forest Pipeline.')
    features=list(model.feature_names_in_)
    if len(features)!=23 or set(features)!=predict_v2.ALL_FEATURES:raise ValueError('Unexpected model feature schema.')
    if len(table)!=75 or set(table)!=set(['case_id','prediction_time']+features):raise ValueError('Expected the 75-case, label-free V2 demo table.')
    # Parallel RF floating-point summation order can vary by a few ULPs.
    # A sequential joblib backend ensures bitwise repeatability without changing
    # the fitted Pipeline or its parameters/artifact.
    with joblib.parallel_backend('sequential'):
        adapter=PreparedCaseAdapter(DATASET,MODEL)
        scored=adapter.predict_cases()
        direct=model.predict_proba(table[features])[:,list(model.classes_).index(1)]
    if not np.array_equal(scored.risk_score.to_numpy(),direct):raise ValueError('Adapter/direct Pipeline parity failed.')
    if scored.case_id.tolist()!=table.case_id.tolist():raise ValueError('Missing/reordered cases.')
    frame=scored[COLUMNS].copy()
    frame.prediction_time=frame.prediction_time.map(lambda t:t.isoformat())
    loaded=write_checked_csv(frame,output)
    if not np.array_equal(loaded.risk_score.to_numpy(),direct):raise ValueError('CSV/direct Pipeline parity failed.')
    if sha(MODEL)!=MODEL_SHA or sha(DATASET)!=DATASET_SHA:raise ValueError('Input changed during export.')
    evidence={'model_path':str(MODEL.relative_to(ROOT)),'model_sha256':MODEL_SHA,
              'dataset_path':str(DATASET.relative_to(ROOT)),'dataset_sha256':DATASET_SHA,
              'csv_path':output.relative_to(ROOT).as_posix() if output.is_relative_to(ROOT) else output.name,
              'csv_sha256':sha(output),'csv_bytes':output.stat().st_size,
              'rows':len(loaded),'columns':COLUMNS,'model_version':predict_v2.MODEL_VERSION,
              'prediction_horizon_days':60,'score_calibrated':False,'python':platform.python_version(),
              'pandas':pd.__version__,'joblib':joblib.__version__,
              'checks':{'input_checksums_unchanged':True,'unique_case_ids':True,'all_75_in_original_order':True,
                        'no_missing_values':True,'scores_finite_in_0_1':True,'exact_direct_pipeline_parity':True,
                        'csv_float_round_trip_exact':True,'csv_contains_only_approved_fields':True},
              'maximum_absolute_score_difference':float(np.max(np.abs(direct-loaded.risk_score.to_numpy()))),
              'parity_scope':'Bitwise equality using sequential joblib RF prediction and Python float CSV conversion; parallel floating-point summation order or other parsers can differ by ULPs.',
              'dataframe_consumption':'CSV reload into pandas verified; st.dataframe can display that frame without model loading or training. Teammate UI not modified or executed.',
              'label_access':'Only the label-free 75-case feature demo was read; no target labels, evaluation rows or raw future events loaded.'}
    verification.parent.mkdir(parents=True,exist_ok=True)
    with verification.open('x') as stream:json.dump(evidence,stream,indent=2);stream.write('\n')
    print(json.dumps({'rows':len(loaded),'csv':str(output),'sha256':evidence['csv_sha256'],
                      'exact_pipeline_parity':True,'max_absolute_difference':0.0},indent=2))
    return evidence


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--verification',type=Path,default=VERIFICATION)
    args=parser.parse_args();run(args.output,args.verification)
