import numpy as np
import pytest

from cdd.business import sample_weights
from cdd.calibration import brier, ece, reliability, to_population_pd


def test_population_pd_by_hand():
    # sample odds 1:1 become 1:20 in the population
    assert to_population_pd(0.5) == pytest.approx(1 / 21)
    assert list(to_population_pd([0.0, 1.0])) == [0.0, 1.0]


def test_population_pd_keeps_the_ranking():
    p = np.linspace(0.01, 0.99, 50)
    assert np.all(np.diff(to_population_pd(p)) > 0)


def test_prior_shift_recovers_population_rates():
    # Population with true PD q; keep 1 in 20 non-defaulters; a model calibrated on the sample,
    # shifted back, must match q.
    q = np.array([0.01, 0.05, 0.2])
    sample_p = q / (q + (1 - q) / 20)
    assert to_population_pd(sample_p) == pytest.approx(q)


def test_reliability_bins_by_hand():
    p = [0.1, 0.2, 0.7, 0.8]
    y = [0, 0, 1, 1]
    r = reliability(p, y, nbins=2)
    assert list(r["weight_share"]) == [0.5, 0.5]
    assert list(r["mean_predicted"]) == pytest.approx([0.15, 0.75])
    assert list(r["observed_rate"]) == [0.0, 1.0]
    assert ece(p, y, nbins=2) == pytest.approx(0.5 * 0.15 + 0.5 * 0.25)


def test_weights_count_as_repeated_rows():
    p = np.array([0.1, 0.9])
    y = np.array([0, 1])
    w = np.array([3.0, 1.0])
    rep_p, rep_y = np.repeat(p, [3, 1]), np.repeat(y, [3, 1])
    assert brier(p, y, w) == pytest.approx(brier(rep_p, rep_y))
    # one bin: |mean predicted - observed| = |(3 * 0.1 + 0.9) / 4 - 1 / 4| = 0.05
    assert ece(p, y, w, nbins=1) == pytest.approx(0.05)
    assert ece(rep_p, rep_y, nbins=1) == pytest.approx(0.05)


def test_well_calibrated_scores_have_small_ece():
    rng = np.random.default_rng(0)
    p = rng.random(200_000)
    y = (rng.random(200_000) < p).astype(int)
    assert ece(p, y) < 0.01
    assert ece(p, y, sample_weights(y)) > 0.1    # the same scores read on the re-weighted population
