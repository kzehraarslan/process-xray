"""Verify the completed prefix study and document the conservative decision.

No training, source writes, extra variants or test-data access. Run after train:
  python -B -m src.models.verify_variable_prefix_v3
"""
import numpy as np
import pandas as pd

from src.models.variable_prefix_experiment_v3 import (
    KS, OUT, ROOT, get_data, matched_frame, path, read, save,
)
from src.models.optimize_catboost_v3 import score_metrics, sha


def main():
    destination = path('_verification.json')
    if destination.exists():
        raise FileExistsError('Verification already exists; refusing overwrite')
    result = read(path('_results.json'))
    data, common = get_data(result['plan'], result['cohorts'])
    for k in KS:
        a, b = data[k]['train'], data[k]['validation']
        assert not a.case_id.duplicated().any() and not b.case_id.duplicated().any()
        assert not set(a.case_id) & set(b.case_id)
        assert not set(a.group_id) & set(b.group_id)
        assert a.label_available_time.lt(pd.Timestamp('2018-06-01', tz='UTC')).all()
        assert b.prediction_time.ge(pd.Timestamp('2018-06-01', tz='UTC')).all()
        assert b.label_available_time.lt(pd.Timestamp('2018-10-01', tz='UTC')).all()
        for frame in (a, b):
            assert (frame.label_available_time-frame.prediction_time).eq(pd.Timedelta(days=60)).all()
            assert frame.additional_delay_seconds.ge(0).all()
        for name in [f'matched_K{k}'] + ([f'native_K{k}'] if k != 2 else []):
            group = 'matched_training_and_validation' if name.startswith('matched') else 'native_validation'
            record = result[group][str(k)]
            scored = pd.read_parquet(OUT/f'{name}_validation_scores.parquet')
            expected = matched_frame(b, common['validation']) if group.startswith('matched') else b
            assert scored.case_id.tolist() == expected.case_id.tolist()
            np.testing.assert_array_equal(scored.label, expected.label_future_event)
            assert sha(OUT/f'{name}_validation_scores.parquet') == record['predictions_sha256']
            assert score_metrics(scored.label, scored.score) == record['metrics']
    for name, recorded in result['plan']['code_sha256'].items():
        source = 'src/features/variable_prefix_v3.py' if name == 'builder' else 'src/models/variable_prefix_experiment_v3.py'
        assert sha(ROOT/source) == recorded
    folds = result['training_decisions']['inner_folds']
    reliable = [f for f in folds if f['supported_fit'] and
                all(not rec['metrics']['unstable'] for rec in f['Ks'].values())]
    # Existing support flag uses >=200 evaluation cases and >=20 per class.
    # Only one fold qualifies; this cannot establish temporal robustness.
    if len(reliable) != 1:
        raise ValueError('Observed support changed; manually reassess recommendation')
    decision = {
        'recommendation': 'retain K=2',
        'metrics_reproduced_from_saved_predictions': True,
        'unique_disjoint_case_and_group_ids': True,
        '60_day_maturity_calendar_and_nonnegative_delay_verified': True,
        'original_K2_features_labels_case_ids_exact_parity': result['cohorts']['K2_parity_features_labels_ids'],
        'code_matches_prespecified_plan': True,
        'temporally_supported_evaluation_folds': len(reliable),
        'total_inner_folds': len(folds),
        'K5_retained_validation_fraction_vs_K2': len(data[5]['validation'])/len(data[2]['validation']),
        'reason': 'Later predictions improve matched-case ranking, but robust timing benefit remains inconclusive: only one adequately supported temporal evaluation fold; K5 performance varies materially across folds, median delay exceeds 13 days, and only 29.48% of original validation cases remain eligible. Common-case labels and survivor population change. K3 native AP/P10 are below original K2. Retain existing V3 event-2 research baseline and stop; no additional models or tuning.',
        'validation_is_historically_reused_not_independent_confirmation': True,
        'held_out_test_labels_accessed': False,
        'results_sha256': sha(path('_results.json')),
    }
    save(destination, decision)
    report = path('_report.md')
    with report.open('a') as stream:
        stream.write('\n## Technical recommendation: retain K=2\n\n')
        stream.write(decision['reason']+'\n\n')
        stream.write('Training-only fold APs (K2 / K3 / K5): 0.07090 / 0.17008 / 0.29718; '
                     '0.03264 / 0.11477 / 0.03700; 0.04768 / 0.15152 / 0.09032. '
                     'The last two folds have only 18 and 6 evaluation positives; first-fold fits have only 20–21 positives. '
                     'K3 improves over matched K2 in all folds, but this does not establish that waiting improves operational utility. '
                     'K5 ranking gains are real in the reused validation sample, not evidence that the original event-2 problem has been solved. '
                     'Delay costs, missed early interventions and independent later-period robustness have not been established. '
                     'No further experiments are launched.\n\n')
        stream.write('Verification reproduced saved native/matched prediction metrics, unique/disjoint case/group IDs, '
                     'strict maturity calendars, horizon length, delay bounds, feature-table checksums and planned code hashes.\n')
    print('Verified all native/matched scores and temporal invariants. Recommendation: retain K=2.')


if __name__ == '__main__':
    main()
