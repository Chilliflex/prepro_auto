"""Diagnose the supplied house-price run with fixed-model, TRAIN-only CV.

This does not execute either supplied notebook/script or modify app sessions.
The reference reproduction explicitly includes the notebook's target-based
row filtering before CV; its score is not an unbiased deployment estimate.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, ShuffleSplit, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.ml.encoders import FrequencyEncoder


def reference_frame(raw):
    df = raw.drop(columns=['area_type', 'society', 'balcony', 'availability']).dropna().copy()
    df['bhk'] = df['size'].str.split().str[0].astype(int)
    df = df.drop(columns='size')
    def sqft(value):
        parts = str(value).split('-')
        try:
            return (float(parts[0]) + float(parts[1])) / 2 if len(parts) == 2 else float(value)
        except ValueError:
            return np.nan
    df['total_sqft'] = df['total_sqft'].map(sqft)
    df = df[df['total_sqft'].notna()].copy()
    df['price_per_sqft'] = df['price'] * 100000 / df['total_sqft']
    df['location'] = df['location'].str.strip()
    counts = df['location'].value_counts()
    df['location'] = df['location'].where(~df['location'].isin(counts[counts <= 10].index), 'Other')
    df = df[~(df['total_sqft'] / df['bhk'] < 300)]
    chunks = []
    for _, group in df.groupby('location'):
        mean, std = np.mean(group['price_per_sqft']), np.std(group['price_per_sqft'])
        chunks.append(group[(group['price_per_sqft'] > mean - std) & (group['price_per_sqft'] <= mean + std)])
    df = pd.concat(chunks, ignore_index=True)
    excluded = []
    for _, group in df.groupby('location'):
        stats = group.groupby('bhk')['price_per_sqft'].agg(['mean', 'count'])
        for bhk, part in group.groupby('bhk'):
            if bhk - 1 in stats.index and stats.loc[bhk - 1, 'count'] > 5:
                excluded.extend(part[part['price_per_sqft'] < stats.loc[bhk - 1, 'mean']].index)
    df = df.drop(index=excluded)
    df = df[df['bath'] < df['bhk'] + 2].drop(columns='price_per_sqft')
    return pd.concat([df.drop(columns='location'), pd.get_dummies(df['location']).drop(columns='Other')], axis=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepared', required=True)
    parser.add_argument('--raw', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    prepared = pd.read_parquet(args.prepared)
    Xtr, _, ytr, _ = train_test_split(prepared.drop(columns='Price'), prepared['Price'], test_size=.2, random_state=42)
    results = []
    for parse_area, onehot_location, label in [
        (False, False, 'Original: text square footage and frequency location'),
        (True, False, 'Numeric square footage; frequency location'),
        (True, True, 'Numeric square footage; bounded one-hot location'),
    ]:
        frame = Xtr.copy()
        if parse_area:
            frame['Total_sqft'] = pd.to_numeric(frame['Total_sqft'], errors='coerce')
        numeric = list(frame.select_dtypes(include='number').columns)
        transforms = [('num', Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler())]), numeric)]
        if not parse_area:
            transforms.append(('area_freq', FrequencyEncoder(), ['Total_sqft']))
        if onehot_location:
            transforms.append(('location', Pipeline([('impute', SimpleImputer(strategy='most_frequent')),
                ('encode', OneHotEncoder(handle_unknown='infrequent_if_exist', max_categories=256, sparse_output=False))]), ['Location']))
        else:
            transforms.append(('location', FrequencyEncoder(), ['Location']))
        model = Pipeline([('prep', ColumnTransformer(transforms)), ('model', LGBMRegressor(
            learning_rate=.03, max_depth=3, n_estimators=400, random_state=42, verbosity=-1, n_jobs=1))])
        scores = cross_validate(model, frame, ytr, cv=KFold(5, shuffle=True, random_state=42),
                                scoring={'r2': 'r2', 'rmse': 'neg_root_mean_squared_error'}, n_jobs=1)
        row = {'scenario': label, 'rows': len(frame), 'cv_r2': float(np.mean(scores['test_r2'])),
               'cv_rmse': float(-np.mean(scores['test_rmse']))}
        results.append(row)
        print(json.dumps(row), flush=True)
    from app.ml.trainer import build_finisher
    model = Pipeline([('prep', build_finisher(Xtr)), ('model', LGBMRegressor(
        learning_rate=.03, max_depth=3, n_estimators=400, random_state=42, verbosity=-1, n_jobs=1))])
    scores = cross_validate(model, Xtr, ytr, cv=KFold(5, shuffle=True, random_state=42),
                            scoring={'r2': 'r2', 'rmse': 'neg_root_mean_squared_error'}, n_jobs=1)
    row = {'scenario': 'Updated app finisher (numeric text, bounded category identity)',
           'rows': len(Xtr), 'cv_r2': float(np.mean(scores['test_r2'])),
           'cv_rmse': float(-np.mean(scores['test_rmse']))}
    results.append(row)
    print(json.dumps(row), flush=True)
    raw = pd.read_csv(args.raw)
    cleaned = reference_frame(raw)
    reference = Pipeline([('scale', StandardScaler()), ('model', LinearRegression())])
    scores = cross_validate(reference, cleaned.drop(columns='price'), cleaned['price'],
                            cv=ShuffleSplit(5, test_size=.2, random_state=0), scoring='r2', n_jobs=1)
    row = {'scenario': 'Notebook recipe: target-filtered rows, ShuffleSplit R2', 'rows': len(cleaned),
           'cv_r2': float(np.mean(scores['test_score'])),
           'caveat': 'Uses target-based row filtering before CV, as the reference notebook does.'}
    results.append(row)
    print(json.dumps(row), flush=True)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps({'recorded_holdout_r2': .39970311221720234,
        'recorded_holdout_rmse': 102.65394739997328, 'comparisons': results,
        'evaluation': 'First four scenarios: identical train rows/folds/model; holdout not scored.'}, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
