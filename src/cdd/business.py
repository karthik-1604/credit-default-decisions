"""Business layer: from default scores to a decline cutoff and a profit figure (phase p10).

Everything works on the re-weighted population: each non-defaulter stands for NEG_WEIGHT real
customers, because the competition kept only 5% of them. Applicants are declined riskiest first.
Unit economics (G, L) are illustrative, not company figures.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

NEG_WEIGHT = 20          # the competition kept 5% of non-defaulters
G = 200.0                # profit per approved good customer (illustrative)
L = 3000.0               # loss per approved defaulter (illustrative)
PER = 100_000            # counts are reported per 100,000 applicants
GRID = np.round(np.arange(0, 0.5001, 0.001), 3)   # decline fractions 0.000 .. 0.500


def sample_weights(y: ArrayLike, neg_weight: float = NEG_WEIGHT) -> np.ndarray:
    """Weight neg_weight for a non-defaulter, 1 for a defaulter."""
    return np.where(np.asarray(y) == 0, neg_weight, 1).astype(float)


def rank01(x: ArrayLike) -> np.ndarray:
    """Average ranks scaled to (0, 1]; used for the rank blend."""
    x = np.asarray(x)
    return pd.Series(x).rank(method="average").values / len(x)


def curves(score: ArrayLike, y: ArrayLike, w: ArrayLike, grid: np.ndarray = GRID) -> dict:
    """Weighted goods and bads declined at each decline fraction in grid (riskiest first).

    A decline fraction d declines the riskiest applicants whose cumulative weight is at most d * total.
    Ties keep their input order (stable sort), so results are reproducible.
    """
    score, y, w = np.asarray(score), np.asarray(y), np.asarray(w, dtype=float)
    order = np.argsort(-score, kind="mergesort")
    ys, ws = y[order], w[order]
    cw = np.cumsum(ws)
    cbad = np.cumsum(ws * ys)
    cgood = cw - cbad
    wt, bads, goods = cw[-1], cbad[-1], cgood[-1]
    idx = np.searchsorted(cw, grid * wt, side="right") - 1
    safe = np.clip(idx, 0, None)
    dec_bad = np.where(idx >= 0, cbad[safe], 0.0)
    dec_good = np.where(idx >= 0, cgood[safe], 0.0)
    dec_w = np.where(idx >= 0, cw[safe], 0.0)
    return dict(Wt=wt, bads=bads, goods=goods, dec_bad=dec_bad, dec_good=dec_good, dec_w=dec_w)


def profit_per(c: dict, g: float = G, loss: float = L, per: int = PER) -> np.ndarray:
    """Profit per `per` applicants at each cutoff: g per approved good minus loss per approved bad."""
    app_good = c["goods"] - c["dec_good"]
    app_bad = c["bads"] - c["dec_bad"]
    return (g * app_good - loss * app_bad) * per / c["Wt"]


def table(c: dict, per: int = PER) -> pd.DataFrame:
    """Cutoff table: approval rate, bad rate among approved, defaulters caught, goods declined."""
    app_w = c["Wt"] - c["dec_w"]
    app_bad = c["bads"] - c["dec_bad"]
    return pd.DataFrame({
        "decline_rate": c["dec_w"] / c["Wt"],
        "approval_rate": app_w / c["Wt"],
        "bad_rate_approved": np.where(app_w > 0, app_bad / np.maximum(app_w, 1e-9), np.nan),
        "defaulters_caught_share": c["dec_bad"] / c["bads"],
        "good_declined_per_100k": c["dec_good"] * per / c["Wt"],
        "bad_approved_per_100k": app_bad * per / c["Wt"],
    })


def best_cutoff(score: ArrayLike, y: ArrayLike, w: ArrayLike, g: float = G, loss: float = L,
                grid: np.ndarray = GRID) -> dict:
    """The profit-maximising row of the cutoff table, with its profit and the approve-all profit."""
    c = curves(score, y, w, grid)
    p = profit_per(c, g, loss)
    k = int(np.argmax(p))
    row = table(c).iloc[k].to_dict()
    row.update(grid=float(grid[k]), profit_per_100k=float(p[k]), profit_no_model_per_100k=float(p[0]))
    return row
