import numpy as np
import pytest

from cdd.business import GRID, best_cutoff, curves, profit_per, rank01, sample_weights, table

# Four applicants, riskiest first after sorting: one defaulter (weight 1), then three
# non-defaulters (weight 20 each). Cumulative weight 1, 21, 41, 61.
SCORE = np.array([0.9, 0.8, 0.1, 0.2])
Y = np.array([1, 0, 0, 0])
W = sample_weights(Y)
SMALL_GRID = np.array([0.0, 0.02, 0.5, 1.0])


def test_sample_weights_undo_the_five_percent_sampling():
    assert list(sample_weights([0, 1, 0])) == [20.0, 1.0, 20.0]


def test_rank01_averages_ties():
    assert list(rank01([10, 20, 20, 30])) == [0.25, 0.625, 0.625, 1.0]


def test_curves_by_hand():
    c = curves(SCORE, Y, W, SMALL_GRID)
    assert (c["Wt"], c["bads"], c["goods"]) == (61, 1, 60)
    # 0% declines nobody; 2% of 61 = 1.22 declines the defaulter; 50% = 30.5 adds one good; 100% all.
    assert list(c["dec_bad"]) == [0, 1, 1, 1]
    assert list(c["dec_good"]) == [0, 0, 20, 60]
    assert list(c["dec_w"]) == [0, 1, 21, 61]


def test_profit_by_hand():
    p = profit_per(curves(SCORE, Y, W, SMALL_GRID), g=200, loss=3000, per=100_000)
    assert p[0] == pytest.approx((200 * 60 - 3000 * 1) * 100_000 / 61)   # approve everyone
    assert p[1] == pytest.approx(200 * 60 * 100_000 / 61)                 # decline only the defaulter
    assert p[3] == pytest.approx(0.0)                                     # decline everyone


def test_table_by_hand():
    t = table(curves(SCORE, Y, W, SMALL_GRID), per=100_000)
    assert t["approval_rate"].iloc[0] == 1.0
    assert t["bad_rate_approved"].iloc[0] == pytest.approx(1 / 61)
    assert t["bad_rate_approved"].iloc[1] == 0.0
    assert t["defaulters_caught_share"].iloc[1] == 1.0
    assert np.isnan(t["bad_rate_approved"].iloc[3])                        # nobody approved


def test_declined_share_never_exceeds_the_grid_point():
    rng = np.random.default_rng(0)
    y = (rng.random(2000) < 0.26).astype(int)
    c = curves(rng.random(2000), y, sample_weights(y))
    assert np.all(c["dec_w"] / c["Wt"] <= GRID + 1e-12)
    assert np.all(np.diff(c["dec_bad"]) >= 0) and np.all(np.diff(c["dec_good"]) >= 0)


def test_best_cutoff_picks_declining_the_defaulter():
    best = best_cutoff(SCORE, Y, W, g=200, loss=3000, grid=SMALL_GRID)
    assert best["grid"] == 0.02
    assert best["profit_per_100k"] > best["profit_no_model_per_100k"]
