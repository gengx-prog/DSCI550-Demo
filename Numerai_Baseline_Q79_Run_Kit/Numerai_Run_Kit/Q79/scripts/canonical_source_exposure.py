"""Label-free exposure adjustment on explicitly complete stock cross-sections.

The caller must supply every stock for each date. Sorting by stable stock keys
makes floating-point projection independent of incoming parquet row order.
Zero strength preserves the supplied source values, rather than Gaussianizing.
"""
import numpy as np
from feature_exposure import gaussian_prediction, ridge_component, standardized_features


def adjust_complete_dates(frame, features, source, strengths=(0., .25, .5), ridge=.1):
    strengths = tuple(strengths)
    if not strengths or len(set(strengths)) != len(strengths):
        raise ValueError('Require distinct strengths')
    if any(not np.isfinite(s) or not 0 <= s <= 1 for s in strengths):
        raise ValueError('Strength must be finite and in [0,1]')
    if not features or len(set(features)) != len(features):
        raise ValueError('Require distinct exposure features')
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError('Ridge must be finite and positive')
    keys = ['date', 'numerai_ticker']
    if frame.empty or frame[keys].isna().any().any() or frame.duplicated(keys).any():
        raise ValueError('Require nonempty unique nonmissing stock/date keys')
    # Work on positions, without relying on user-provided DataFrame index labels.
    ordered = frame[keys + list(features) + [source]].copy()
    ordered['_source_position'] = np.arange(len(frame))
    ordered = ordered.sort_values(keys, kind='stable').reset_index(drop=True)
    result = {s: np.empty(len(frame), dtype=np.float64) for s in strengths}
    for _, group in ordered.groupby('date', sort=True):
        values = group[source].to_numpy(dtype=np.float64)
        y = gaussian_prediction(values)
        positions = group['_source_position'].to_numpy()
        if any(s > 0 for s in strengths):
            x = standardized_features(group[list(features)])
            fitted = ridge_component(x, y[:, None], ridge)[:, 0]
        for s in strengths:
            adjusted = values if s == 0 else y - s * fitted
            if not np.isfinite(adjusted).all() or np.std(adjusted) == 0:
                raise ValueError('Invalid adjusted prediction')
            result[s][positions] = adjusted
    return result
