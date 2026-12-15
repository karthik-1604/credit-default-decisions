"""Calibration (phase p13): are the predicted PDs usable as probabilities?

The models were trained on a sample that kept 5% of non-defaulters, so a calibrated model predicts the
SAMPLE default probability. For the real population the odds shrink by the same factor (the prior-shift
correction): odds_population = odds_sample / NEG_WEIGHT.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

NEG_WEIGHT = 20


def to_population_pd(p: ArrayLike, neg_weight: float = NEG_WEIGHT) -> np.ndarray:
    """Map a sample-scale PD to the population scale: p / (p + neg_weight * (1 - p))."""
    p = np.asarray(p, dtype=float)
    return p / (p + neg_weight * (1.0 - p))


def reliability(p: ArrayLike, y: ArrayLike, w: ArrayLike | None = None, nbins: int = 10) -> pd.DataFrame:
    """Weighted mean predicted PD and observed default rate per bin of equal weight (sorted by p)."""
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    w = np.ones_like(p) if w is None else np.asarray(w, dtype=float)
    order = np.argsort(p, kind="mergesort")
    cw = np.cumsum(w[order])
    bins = np.minimum((cw - w[order] / 2) / cw[-1] * nbins, nbins - 1).astype(int)
    frame = pd.DataFrame({"bin": bins, "w": w[order], "wp": w[order] * p[order], "wy": w[order] * y[order]})
    g = frame.groupby("bin").sum()
    return pd.DataFrame({"weight_share": g["w"] / cw[-1], "mean_predicted": g["wp"] / g["w"],
                         "observed_rate": g["wy"] / g["w"]})


def brier(p: ArrayLike, y: ArrayLike, w: ArrayLike | None = None) -> float:
    """Weighted mean squared error between PD and outcome."""
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    w = np.ones_like(p) if w is None else np.asarray(w, dtype=float)
    return float(np.sum(w * (p - y) ** 2) / np.sum(w))


def ece(p: ArrayLike, y: ArrayLike, w: ArrayLike | None = None, nbins: int = 10) -> float:
    """Expected calibration error: weight-averaged |predicted - observed| over the reliability bins."""
    r = reliability(p, y, w, nbins)
    return float(np.sum(r["weight_share"] * np.abs(r["mean_predicted"] - r["observed_rate"])))
