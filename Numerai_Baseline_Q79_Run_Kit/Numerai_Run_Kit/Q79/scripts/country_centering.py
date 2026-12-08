"""Canonical complete-date country mean adjustment; no targets or fitted parameters."""
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata


def adjust_country_dates(frame, source, strength, minimum_group=30):
    keys = ['date', 'numerai_ticker']
    if not np.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError('Require finite strength in [0,1]')
    if isinstance(minimum_group, bool) or not isinstance(minimum_group, int) or minimum_group < 1:
        raise ValueError('Require positive integer minimum group size')
    needed = keys + ['feature_country', source]
    if any(name not in frame for name in needed) or frame.empty:
        raise ValueError('Require keys, country and source predictions')
    if frame[keys].isna().any().any() or frame.duplicated(keys).any():
        raise ValueError('Require unique nonmissing stock/date keys')
    countries = frame.feature_country
    if not countries.dropna().map(lambda value: isinstance(value, str)).all():
        raise ValueError('Country must contain strings or missing values')
    if countries.dropna().isin(['__MISSING__', '__OTHER__']).any():
        raise ValueError('Country collides with reserved pooling labels')
    work = frame[needed].copy()
    work['_position'] = np.arange(len(frame))
    result = np.empty(len(frame), dtype=np.float64)
    for _, cross in work.groupby('date', sort=True):
        cross = cross.sort_values(keys, kind='stable')
        values = cross[source].to_numpy(dtype=np.float64)
        if not np.isfinite(values).all() or len(np.unique(values)) < 2:
            raise ValueError('Require finite nonconstant complete-date predictions')
        y = norm.ppf((rankdata(values, method='average') - .5) / len(values))
        labels = cross.feature_country.astype('string').fillna('__MISSING__')
        counts = labels.value_counts()
        labels = labels.where(labels.map(counts).ge(minimum_group) & labels.ne('__MISSING__'), '__OTHER__').to_numpy()
        center = float(y.mean())
        adjusted = y.copy()
        for country in sorted(set(labels)):
            mask = labels == country
            adjusted[mask] -= strength * (float(y[mask].mean()) - center)
        result[cross['_position'].to_numpy()] = adjusted
    return result
