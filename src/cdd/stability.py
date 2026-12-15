"""Population Stability Index (phase p11).

PSI = sum over bins of (actual% - expected%) * ln(actual% / expected%), with bins at the deciles of
the expected (train) values. Usual reading: < 0.10 stable, 0.10 to 0.25 watch, > 0.25 act.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

NBINS = 10
EPS = 1e-6   # floor for an empty bin, so the log stays finite


def psi(expected: ArrayLike, actual: ArrayLike, edges: np.ndarray) -> float:
    """PSI of actual against expected over the given bin edges."""
    e = np.histogram(expected, edges)[0] / max(len(expected), 1)
    a = np.histogram(actual, edges)[0] / max(len(actual), 1)
    e, a = np.clip(e, EPS, None), np.clip(a, EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def edges_of(x: ArrayLike, nbins: int = NBINS) -> np.ndarray:
    """Quantile bin edges of x (NaNs ignored), open at both ends; repeated quantiles merge."""
    q = np.unique(np.nanquantile(np.asarray(x, dtype=float), np.linspace(0, 1, nbins + 1)))
    q[0], q[-1] = -np.inf, np.inf
    return q


def with_nan(x_ref: ArrayLike, x: ArrayLike, edges: np.ndarray) -> float:
    """PSI over the non-missing values plus one extra term for the share of missing values."""
    x_ref, x = np.asarray(x_ref, dtype=float), np.asarray(x, dtype=float)
    base = psi(x_ref[~np.isnan(x_ref)], x[~np.isnan(x)], edges)
    e_nan, a_nan = max(np.isnan(x_ref).mean(), EPS), max(np.isnan(x).mean(), EPS)
    return base + float((a_nan - e_nan) * np.log(a_nan / e_nan))


def month_of(dates: ArrayLike) -> np.ndarray:
    """'YYYY-MM' for each date."""
    s = pd.to_datetime(pd.Series(dates))
    return (s.dt.year.astype(str) + "-" + s.dt.month.astype(str).str.zfill(2)).values


def denoise(x: ArrayLike) -> np.ndarray:
    """floor(x * 100) / 100, the step the p5/p8 features apply; removes the anonymising noise."""
    return np.floor(np.asarray(x, dtype=float) * 100) / 100
