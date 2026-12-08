"""Label-free date-local ridge exposure adjustment of Gaussian-ranked predictions."""
import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.stats import norm, rankdata
from threadpoolctl import threadpool_limits


def standardized_features(values):
    x = np.array(values, dtype=np.float64, order="C", copy=True)
    if x.ndim != 2 or np.isinf(x).any():
        raise ValueError("Expected finite-or-missing feature matrix")
    observed = ~np.isnan(x)
    count = observed.sum(axis=0)
    mean = np.divide(np.nansum(x, axis=0), count, out=np.zeros(x.shape[1]), where=count > 0)
    x -= mean
    np.copyto(x, 0., where=~observed)
    scale = np.sqrt(np.mean(x*x, axis=0))
    scale[scale < 1e-12] = 1.
    x /= scale
    return x


def gaussian_prediction(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all() or len(np.unique(values)) < 2:
        raise ValueError("Predictions must be finite and nonconstant")
    return norm.ppf((rankdata(values, method="average")-.5)/len(values))


def ridge_component(x, y, ridge=.1):
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("Ridge must be finite and positive")
    with threadpool_limits(limits=8, user_api="blas"):
        gram = x.T@x/len(x)
        gram.flat[::len(gram)+1] += ridge
        coefficient = solve(gram, x.T@y/len(x), assume_a="pos", check_finite=True)
        return x@coefficient


def apply_adjustments(frame, feature_groups, trials, ridge=.1):
    """Mutate candidate columns using only date, features and named source predictions."""
    if frame.index.has_duplicates:
        raise ValueError("Require unique row index")
    sources = sorted({spec["source"] for spec in trials.values()})
    for name in trials:
        frame[name] = np.nan
    diagnostics = []
    for date, positions in frame.groupby("date", sort=True).groups.items():
        group = frame.loc[positions]
        y = np.column_stack([gaussian_prediction(group[source]) for source in sources])
        for label, features in feature_groups.items():
            x = standardized_features(group[features])
            fitted = ridge_component(x, y, ridge)
            for name, spec in trials.items():
                if spec["feature_group"] != label:
                    continue
                weight = spec["strength"]
                if not 0 <= weight <= 1:
                    raise ValueError("Adjustment strength must be in [0,1]")
                column = sources.index(spec["source"])
                adjusted = y[:, column]-weight*fitted[:, column]
                if not np.isfinite(adjusted).all() or adjusted.std() == 0:
                    raise ValueError("Invalid adjusted predictions")
                frame.loc[positions, name] = adjusted
                exposure = np.max(np.abs(x.T@adjusted/len(x)/adjusted.std()))
                diagnostics.append({"date": date, "model": name, "features": len(features),
                    "max_abs_feature_corr": float(exposure), "prediction_std": float(adjusted.std())})
    return pd.DataFrame(diagnostics)
