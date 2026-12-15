import numpy as np
import pytest

from cdd.stability import EPS, denoise, edges_of, month_of, psi, with_nan

TWO_BINS = np.array([-np.inf, 0.5, np.inf])


def test_psi_of_a_population_against_itself_is_zero():
    x = np.random.default_rng(0).random(1000)
    assert psi(x, x, edges_of(x)) == 0.0


def test_psi_by_hand():
    expected = [0.1, 0.2, 0.7, 0.9]                  # 50% / 50%
    actual = [0.1] * 8 + [0.9] * 2                   # 80% / 20%
    # (0.8 - 0.5) ln(0.8 / 0.5) + (0.2 - 0.5) ln(0.2 / 0.5) = 0.3 ln 4
    assert psi(expected, actual, TWO_BINS) == pytest.approx(0.3 * np.log(4))


def test_empty_bin_is_floored_not_infinite():
    assert np.isfinite(psi([0.1, 0.9], [0.1, 0.1], TWO_BINS))


def test_edges_are_open_ended_deciles_and_ignore_nan():
    x = np.append(np.arange(100, dtype=float), [np.nan] * 50)
    ed = edges_of(x)
    assert len(ed) == 11 and ed[0] == -np.inf and ed[-1] == np.inf
    assert np.all(np.diff(ed) > 0)


def test_repeated_quantiles_merge_into_fewer_bins():
    x = np.array([0.0] * 80 + list(range(1, 21)), dtype=float)
    assert len(edges_of(x)) < 11


def test_with_nan_adds_only_the_missing_share_term():
    rng = np.random.default_rng(1)
    a = rng.random(1000)
    b = rng.random(1000)
    ed = edges_of(a)
    assert with_nan(a, b, ed) == pytest.approx(psi(a, b, ed))
    b_half_missing = b.copy()
    b_half_missing[:500] = np.nan
    extra = (0.5 - EPS) * np.log(0.5 / EPS)
    assert with_nan(a, b_half_missing, ed) == pytest.approx(psi(a, b[500:], ed) + extra)


def test_month_of():
    assert list(month_of(["2018-03-15", "2019-10-01"])) == ["2018-03", "2019-10"]


def test_denoise_removes_noise_below_one_hundredth():
    noisy = np.array([0.0, 0.004, 0.0099, 1.0, 1.007])
    assert list(denoise(noisy)) == [0.0, 0.0, 0.0, 1.0, 1.0]
