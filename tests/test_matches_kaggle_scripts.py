"""src/cdd must compute exactly what the kaggle/ scripts computed when they produced the results.

The scripts read Kaggle inputs at import time, so their functions are pulled out by name with ast
and run on synthetic data next to the src versions.
"""

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cdd import business, metric, stability

ROOT = Path(__file__).resolve().parents[1] / "kaggle"


def script_functions(rel_path, names, **globals_):
    source = (ROOT / rel_path).read_text(encoding="utf-8")
    tree = ast.parse(source)
    namespace = {"np": np, "pd": pd, **globals_}
    found = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in found} == set(names), f"missing in {rel_path}"
    for node in found:
        exec(compile(ast.Module(body=[node], type_ignores=[]), rel_path, "exec"), namespace)
    return namespace


def data(seed=0, n=3000):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.26).astype(int)
    return y, 0.4 * y + rng.random(n)


METRIC_SCRIPTS = [
    "p3_gbdt_gpu/p3-gbdt-gpu.py", "p4_blend/p4-blend.py", "p5_winner_feats/p5-winner-features-lgb.py",
    "p6_blend/p6-blend.py", "p7_series_oof/p7-series-oof.py", "p8_series_lgb/p8-series-lgb.py",
    "p9_blend/p9-blend.py",
]


@pytest.mark.parametrize("script", METRIC_SCRIPTS)
def test_metric_matches(script):
    y, pred = data()
    ns = script_functions(script, ["amex_metric"])
    assert metric.amex_metric(y, pred) == ns["amex_metric"](y, pred)


def test_metric_parts_match_p1():
    y, pred = data(1)
    ns = script_functions("p1_baseline/p1-default-model.py", ["amex_metric"])
    assert metric.amex_metric_parts(y, pred) == ns["amex_metric"](y, pred)


def test_business_layer_matches_p10():
    ns = script_functions("p10_economics/p10-economics.py", ["rank01", "curves", "profit_per", "table"],
                          GRID=business.GRID, PER=business.PER)
    y, score = data(2)
    w = business.sample_weights(y)
    old, new = ns["curves"](score, y, w), business.curves(score, y, w)
    for key in old:
        np.testing.assert_array_equal(old[key], new[key])
    np.testing.assert_array_equal(ns["profit_per"](old, 200.0, 3000.0), business.profit_per(new, 200.0, 3000.0))
    pd.testing.assert_frame_equal(ns["table"](old), business.table(new))
    np.testing.assert_array_equal(ns["rank01"](score), business.rank01(score))


def test_stability_matches_p11():
    ns = script_functions("p11_stability/p11-stability.py", ["psi", "edges_of", "with_nan", "month_of"],
                          NBINS=stability.NBINS, EPS=stability.EPS)
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=4000), rng.normal(0.2, 1.1, size=3000)
    b[:400] = np.nan
    ed = ns["edges_of"](a)
    np.testing.assert_array_equal(ed, stability.edges_of(a))
    assert ns["psi"](a, b[400:], ed) == stability.psi(a, b[400:], ed)
    assert ns["with_nan"](a, b, ed) == stability.with_nan(a, b, ed)
    dates = ["2018-03-31", "2019-04-02", "2019-10-30"]
    assert list(ns["month_of"](dates)) == list(stability.month_of(dates))
