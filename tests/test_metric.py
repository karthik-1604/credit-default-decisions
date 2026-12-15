import numpy as np
import pandas as pd
import pytest

from cdd.metric import amex_metric, amex_metric_parts


def reference_metric(y_true, y_pred):
    """The competition host's published pandas version, kept as an independent check."""
    y_true = pd.DataFrame({"target": y_true})
    y_pred = pd.DataFrame({"prediction": y_pred})

    def top_four_percent_captured(y_true, y_pred):
        df = pd.concat([y_true, y_pred], axis="columns").sort_values("prediction", ascending=False)
        df["weight"] = df["target"].apply(lambda x: 20 if x == 0 else 1)
        four_pct_cutoff = int(0.04 * df["weight"].sum())
        df["weight_cumsum"] = df["weight"].cumsum()
        df_cutoff = df.loc[df["weight_cumsum"] <= four_pct_cutoff]
        return (df_cutoff["target"] == 1).sum() / (df["target"] == 1).sum()

    def weighted_gini(y_true, y_pred):
        df = pd.concat([y_true, y_pred], axis="columns").sort_values("prediction", ascending=False)
        df["weight"] = df["target"].apply(lambda x: 20 if x == 0 else 1)
        df["random"] = (df["weight"] / df["weight"].sum()).cumsum()
        total_pos = (df["target"] * df["weight"]).sum()
        df["cum_pos_found"] = (df["target"] * df["weight"]).cumsum()
        df["lorentz"] = df["cum_pos_found"] / total_pos
        df["gini"] = (df["lorentz"] - df["random"]) * df["weight"]
        return df["gini"].sum()

    def normalized_weighted_gini(y_true, y_pred):
        y_true_pred = y_true.rename(columns={"target": "prediction"})
        return weighted_gini(y_true, y_pred) / weighted_gini(y_true, y_true_pred)

    return 0.5 * (normalized_weighted_gini(y_true, y_pred) + top_four_percent_captured(y_true, y_pred))


def test_two_customers_by_hand():
    # Defaulter ranked first: Gini is perfect (1); 4% of weight 21 rounds down to 0, so top_four is 0.
    assert amex_metric_parts([1, 0], [0.9, 0.1]) == pytest.approx((0.5, 0.0, 1.0))
    # Ranked the wrong way round: Gini (-400/21) / (20/21) = -20, so the score is -10.
    assert amex_metric([1, 0], [0.1, 0.9]) == pytest.approx(-10.0)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_the_published_reference(seed):
    rng = np.random.default_rng(seed)
    y = (rng.random(3000) < 0.26).astype(int)
    pred = np.clip(0.4 * y + rng.random(3000), 0, None)   # informative, no ties
    assert amex_metric(y, pred) == pytest.approx(reference_metric(y, pred), abs=1e-10)


def test_perfect_ranking_has_gini_one_and_beats_noise():
    rng = np.random.default_rng(3)
    y = (rng.random(5000) < 0.26).astype(int)
    perfect = y + rng.random(5000) * 0.1
    score, top_four, gini = amex_metric_parts(y, perfect)
    assert gini == pytest.approx(1.0)
    assert score > amex_metric(y, rng.random(5000))
