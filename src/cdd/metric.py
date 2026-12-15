"""The competition metric: mean of the normalised weighted Gini and the share of defaulters
caught in the riskiest 4% of the (re-weighted) population.

Non-defaulters get weight 20 because the competition kept only 5% of them. This is the same
code the kaggle/ scripts carry inline (p1 to p9); it lives here once so it can be tested.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

NEG_WEIGHT = 20


def amex_metric_parts(y_true: ArrayLike, y_pred: ArrayLike) -> tuple[float, float, float]:
    """Return (score, top_four, gini_norm)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = np.transpose(np.array([y_true, y_pred]))
    labels = labels[labels[:, 1].argsort()[::-1]]
    weights = np.where(labels[:, 0] == 0, NEG_WEIGHT, 1)
    cut_vals = labels[np.cumsum(weights) <= int(0.04 * np.sum(weights))]
    top_four = np.sum(cut_vals[:, 0]) / np.sum(labels[:, 0])
    gini = [0.0, 0.0]
    for i in [1, 0]:
        labels = np.transpose(np.array([y_true, y_pred]))
        labels = labels[labels[:, i].argsort()[::-1]]
        weight = np.where(labels[:, 0] == 0, NEG_WEIGHT, 1)
        weight_random = np.cumsum(weight / np.sum(weight))
        total_pos = np.sum(labels[:, 0] * weight)
        cum_pos_found = np.cumsum(labels[:, 0] * weight)
        lorentz = cum_pos_found / total_pos
        gini[i] = np.sum((lorentz - weight_random) * weight)
    gini_norm = gini[1] / gini[0]
    return float(0.5 * (gini_norm + top_four)), float(top_four), float(gini_norm)


def amex_metric(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """The competition score; higher is better."""
    return amex_metric_parts(y_true, y_pred)[0]
