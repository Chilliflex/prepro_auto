"""
Foundation-model forecasting (zero-shot), kept apart from app.ml on purpose.

app.ml fits models: split, cross-validate, tune, a sealed test read. Nothing
here is fit. A frozen pretrained model reads the target's own history and
forecasts it, and the only thing this package adds around that is honesty:
which windows were held back, what the model was scored against, and where
its forecasts are allowed to go (never into the cleaned dataset).

    port.py      the ForecastModel protocol every caller depends on
    windows.py   held-back windows whose contexts end before their origin
    scoring.py   MAE/RMSE, persistence and seasonal-naive, skill, coverage
    fake.py      a seasonal-naive stand-in so the pipeline runs without torch
    timesfm_adapter.py   the one file that imports TimesFM
"""
