import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.notebook import Session, register_dataframe
from app.services.decision_evidence import build_evidence
from types import SimpleNamespace

client = TestClient(app)
API = '/api/v1'


def _job(df):
    job_id = register_dataframe(df)
    assert client.post(f'{API}/datasets/{job_id}/profile').status_code == 200
    return job_id


def _card(stage, col, **params):
    return SimpleNamespace(id='card', job_id='job', stage_name=stage,
                           column_name=col, params=params, recommendation='none')


def test_missing_evidence_is_actual_data_and_survives_execution_and_notebook_edits():
    original = pd.DataFrame({'value': [10., None, 30., None, 50., 60.] * 5,
                             'context': [f'uploaded-{i}' for i in range(30)]},
                            index=[f'label-{i}' for i in range(30)])
    job_id = _job(original)
    registered = Session(job_id, 0).current(quiet=True)
    cards = client.post(f'{API}/datasets/{job_id}/stages/missing_values').json()['cards']
    card = next(c for c in cards if c['column_name'] == 'value')
    evidence = client.get(f"{API}/decisions/{card['id']}/evidence").json()
    assert evidence['available'] and evidence['sample_kind'] == 'issue'
    assert evidence['matching_rows'] == 10
    assert len(evidence['rows']) == 5
    assert [r['row_number'] for r in evidence['rows']] == [2, 4, 8, 10, 14]
    for r in evidence['rows']:
        assert r['values']['value'] is None
        assert r['values']['context'] == original.iloc[r['row_number']-1]['context']
        assert r['index_label'] == registered.index[r['row_number']-1]
    client.post(f"{API}/decisions/{card['id']}/approve")
    execution = client.post(f'{API}/datasets/{job_id}/stages/missing_values/execute')
    assert execution.status_code == 200, execution.text
    later = client.get(f"{API}/decisions/{card['id']}/evidence").json()
    assert later['rows'] == evidence['rows']
    assert later['source_version'] == 0 and later['current_version'] > 0
    session = Session(job_id, 0)
    assert session.evidence(card['id'])['rows'] == evidence['rows']
    # Existing cards can retain their evidence while the active version changes.
    session.update(original.fillna({'value': 999}), reanalyze=False)
    assert session.evidence(card['id'])['rows'] == evidence['rows']


def test_fewer_than_five_problems_does_not_invent_rows_and_context_is_explicit():
    frame = pd.DataFrame({'a': [1., None, 3., 4., 5., 6.]})
    job = SimpleNamespace(active_version=3, ts_meta={})
    ev = build_evidence(_card('missing_values','a'), job, frame)
    assert len(ev['rows']) == 1 and ev['rows'][0]['row_number'] == 2
    ev = build_evidence(_card('scaling','a'), job, frame)
    assert ev['sample_kind'] == 'context' and ev['matching_rows'] is None
    assert ev['statistics']['maximum'] == 6


def test_evidence_from_an_older_card_is_not_fabricated_from_current_data():
    from app.models.decision import DecisionCard
    from app.db.session import SessionLocal
    job_id = _job(pd.DataFrame({'value':[1.,None]*20}))
    with SessionLocal() as db:
        card = DecisionCard(job_id=job_id,stage_name='missing_values',column_name='value',
                            finding='older analysis',recommendation='impute_median',recommendation_label='Fill')
        db.add(card);db.commit();db.refresh(card);card_id=card.id
    result=client.get(f'{API}/decisions/{card_id}/evidence').json()
    assert result['available'] is False and 'predates' in result['reason']


def test_outlier_rows_use_the_same_detector_and_preserve_nonconsecutive_index():
    from app.preprocessing.outliers import detect_univariate
    frame = pd.DataFrame({'amount': list(range(30)) + [9999, -9999]}, index=np.arange(32)*3)
    finding = detect_univariate(frame['amount'], 'amount')
    card = _card('outliers','amount', low=finding['iqr_low'], high=finding['iqr_high'])
    ev = build_evidence(card, SimpleNamespace(active_version=0,ts_meta={}), frame)
    assert ev['matching_rows'] == finding['n_flagged']
    assert [r['row_number'] for r in ev['rows']] == [31,32]
    assert [r['index_label'] for r in ev['rows']] == [90,93]
    assert [r['values']['amount'] for r in ev['rows']] == [9999,-9999]


def test_long_integer_identifiers_remain_exact_when_displayed_in_browser():
    frame = pd.DataFrame({'value':[None], 'id':[1234567890123456789]})
    ev = build_evidence(_card('missing_values','value'),SimpleNamespace(active_version=0,ts_meta={}),frame)
    assert ev['rows'][0]['values']['id']=='1234567890123456789'


def test_missing_card_returns_404_and_session_rejects_another_jobs_card():
    assert client.get(f'{API}/decisions/no-such-card/evidence').status_code == 404
    a = _job(pd.DataFrame({'value':[1.,None]*20}))
    b = _job(pd.DataFrame({'value':[1.,2.]*20}))
    card=client.post(f'{API}/datasets/{a}/stages/missing_values').json()['cards'][0]
    with pytest.raises(ValueError,match='this session'):
        Session(b,0).evidence(card['id'])
