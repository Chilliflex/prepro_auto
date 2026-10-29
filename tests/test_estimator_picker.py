import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from app.ml.estimator_catalog import custom_estimator_catalog
from app.ml.trainer import train
from app.ml.types import TrainSpec
from app.ml.tuning import plan_tuning
from app.ml.types import ProblemType

client=TestClient(app)


def test_catalog_discovers_sklearn_models_and_lists_optional_install_requirements():
    result=client.get('/api/v1/ml/estimators')
    assert result.status_code == 200
    rows=result.json()['estimators']
    assert len(rows)>50
    assert any(m['path']=='sklearn.linear_model.LinearRegression' and m['task']=='regression' for m in rows)
    assert any(m['path']=='sklearn.svm.SVC' and m['task']=='classification' for m in rows)
    assert next(m for m in rows if m['path']=='xgboost.XGBRegressor')['install']=='pip install xgboost'
    assert next(m for m in rows if m['path']=='sklearn.ensemble.StackingRegressor')['requires_estimator_objects']


def test_picker_checks_parameters_and_tasks_without_fitting(monkeypatch):
    from sklearn.svm import SVR
    monkeypatch.setattr(SVR,'fit',lambda *a,**k: (_ for _ in ()).throw(AssertionError('Should not fit')))
    def check(**kwargs):
        return client.post('/api/v1/ml/estimators/validate',json=kwargs).json()
    assert check(estimator='sklearn.svm.SVR',params={'C':10},task='regression')['ok']
    assert not check(estimator='sklearn.svm.SVR',params={'C':-1})['ok']
    assert not check(estimator='sklearn.svm.SVR',params={'invented':1})['ok']
    assert not check(estimator='sklearn.svm.SVR',params={},task='classification')['ok']
    assert not check(estimator='os.system',params={})['ok']


def test_custom_model_trains_and_tuning_preview_discloses_fixed_configuration():
    rng=np.random.default_rng(22)
    X=pd.DataFrame({'x':rng.normal(size=100)})
    y=2*X['x']+rng.normal(0,.05,100)
    custom={'id':'custom_7','estimator':'sklearn.linear_model.Ridge','params':{'alpha':.1}}
    spec=TrainSpec(target='y',models=[],custom_models=[custom],cv_folds=3,tuning='auto')
    preview=plan_tuning(['custom_7'],X,y,None,ProblemType.REGRESSION,spec)
    row=preview['models'][0]
    assert row['available'] and not row['tunable'] and row['space']==[]
    art=train(X.assign(y=y),spec)
    assert art.report.best.ok and art.report.best.model_id=='custom_7'
    assert art.report.best.holdout['r2']>.99


def test_installed_optional_boosters_do_not_require_sklearn_parameter_constraints():
    from app.ml.estimator_catalog import validate_custom_estimator
    for row in custom_estimator_catalog():
        if row['library']!='scikit-learn' and row['available']:
            assert validate_custom_estimator(row['path'],{},row['task'])['ok']
