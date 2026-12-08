"""Fixed convex date-rank ensembles; no fitted weights or target access."""
import numpy as np


def fixed_rank_ensemble(frame, weights):
    if not weights or any(not np.isfinite(w) or w <= 0 for w in weights.values()):
        raise ValueError('Require finite positive weights')
    if abs(sum(weights.values())-1.) > 1e-12:
        raise ValueError('Weights must sum to one')
    if frame.empty or frame[['date','numerai_ticker']].isna().any().any() or frame.duplicated(['date','numerai_ticker']).any():
        raise ValueError('Require unique complete stock/date cross-sections')
    names=sorted(weights)
    if not np.isfinite(frame[names].to_numpy()).all():
        raise ValueError('Require finite source predictions')
    ranks=frame.groupby('date',sort=True)[names].rank(method='average',pct=True)
    if (frame.groupby('date')[names].nunique()<2).any().any():
        raise ValueError('Require nonconstant sources per date')
    total=np.zeros(len(frame),dtype=np.float64)
    for name in names:total+=weights[name]*ranks[name].to_numpy(dtype=np.float64)
    return total
