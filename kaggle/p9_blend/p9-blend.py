# Phase 9 -- re-blend adding the series-OOF LightGBM (p8): LightGBM p1, XGBoost + CatBoost p3, LightGBM p5, LightGBM p8.
# The official metric depends only on the ORDER of predictions (Gini + top-4% capture), so we blend ranks.
# Weights are chosen on out-of-fold predictions (458,913 customers) by a simplex grid search, then applied
# to the test predictions. Outputs: p9_summary.json, submission.csv.
# 5 models: coarse simplex grid (step 0.1), then a local refinement at step 0.05 around the best point.

import os, json, time, itertools
import numpy as np
import pandas as pd

T0 = time.time()
OUT = '/kaggle/working'


def log(msg):
    print(f"[{time.time() - T0:7.0f}s] {msg}", flush=True)


FILES = {}
for root, _, files in os.walk('/kaggle/input'):
    for fn in files:
        FILES.setdefault(fn, []).append(os.path.join(root, fn))


def find(name):
    return FILES[name][0]


def amex_metric(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = np.transpose(np.array([y_true, y_pred]))
    labels = labels[labels[:, 1].argsort()[::-1]]
    weights = np.where(labels[:, 0] == 0, 20, 1)
    cut_vals = labels[np.cumsum(weights) <= int(0.04 * np.sum(weights))]
    top_four = np.sum(cut_vals[:, 0]) / np.sum(labels[:, 0])
    gini = [0, 0]
    for i in [1, 0]:
        labels = np.transpose(np.array([y_true, y_pred]))
        labels = labels[labels[:, i].argsort()[::-1]]
        weight = np.where(labels[:, 0] == 0, 20, 1)
        weight_random = np.cumsum(weight / np.sum(weight))
        total_pos = np.sum(labels[:, 0] * weight)
        cum_pos_found = np.cumsum(labels[:, 0] * weight)
        lorentz = cum_pos_found / total_pos
        gini[i] = np.sum((lorentz - weight_random) * weight)
    return float(0.5 * (gini[1] / gini[0] + top_four))


def hex_to_int64(s):
    u = int(s[-16:], 16)
    return u - (1 << 64) if u >= (1 << 63) else u


def rank01(x):
    return pd.Series(x).rank(method='average').values / len(x)


OOF = {'lgb': 'oof_agg.parquet', 'xgb': 'oof_xgb.parquet', 'cat': 'oof_cat.parquet', 'lgb5': 'oof_p5.parquet', 'lgb8': 'oof_p8.parquet'}
TEST = {'lgb': 'test_pred_agg.parquet', 'xgb': 'test_xgb.parquet', 'cat': 'test_cat.parquet', 'lgb5': 'test_p5.parquet', 'lgb8': 'test_p8.parquet'}

oof = None
for name, fn in OOF.items():
    d = pd.read_parquet(find(fn))[['customer_ID', 'target', 'pd']].rename(columns={'pd': name})
    oof = d if oof is None else oof.merge(d.drop(columns='target'), on='customer_ID', how='inner')
log(f"OOF rows after join: {len(oof)}")
assert len(oof) > 458_000, "OOF join lost rows"
y = oof['target'].values
names = list(OOF)
R = {n: rank01(oof[n].values) for n in names}
single = {n: amex_metric(y, oof[n].values) for n in names}
log(f"single models (OOF amex): {single}")

best = (-1, None)
step = 0.1
grid = np.round(np.arange(0, 1 + 1e-9, step), 2)
tried = 0
for w in itertools.product(grid, repeat=len(names) - 1):
    last = round(1 - sum(w), 2)
    if last < -1e-9:
        continue
    ws = list(w) + [last]
    s = amex_metric(y, sum(wi * R[n] for wi, n in zip(ws, names)))
    tried += 1
    if s > best[0]:
        best = (s, ws)
        log(f"  new best {s:.5f} weights {dict(zip(names, ws))}")
coarse = best
fine_axes = [np.round(np.arange(max(0, c - 0.1), min(1, c + 0.1) + 1e-9, 0.05), 2) for c in coarse[1][:-1]]
for w in itertools.product(*fine_axes):
    last = round(1 - sum(w), 2)
    if last < -1e-9:
        continue
    ws = list(w) + [last]
    s = amex_metric(y, sum(wi * R[n] for wi, n in zip(ws, names)))
    tried += 1
    if s > best[0]:
        best = (s, ws)
        log(f"  refine best {s:.5f} weights {dict(zip(names, ws))}")
equal = amex_metric(y, sum(R[n] for n in names) / len(names))
log(f"tried {tried} weightings; best {best[0]:.5f}; equal-weight {equal:.5f}")

test = None
for name, fn in TEST.items():
    d = pd.read_parquet(find(fn))[['customer_ID', 'pd']].rename(columns={'pd': name})
    test = d if test is None else test.merge(d, on='customer_ID', how='inner')
log(f"test rows after join: {len(test)}")
blend = sum(wi * rank01(test[n].values) for wi, n in zip(best[1], names))
sub = pd.read_csv(find('sample_submission.csv'))
key = sub['customer_ID'].map(hex_to_int64) if test['customer_ID'].dtype != object else sub['customer_ID']
sub['prediction'] = pd.Series(blend, index=test['customer_ID'].values).reindex(key.values).values
assert sub['prediction'].notna().all(), "submission join failed"
sub.to_csv(f'{OUT}/submission.csv', index=False)

summary = dict(single_oof_amex=single, blend_weights=dict(zip(names, best[1])), blend_oof_amex=best[0],
               equal_weight_oof_amex=equal, n_oof=int(len(oof)), n_test=int(len(test)),
               elapsed_s=round(time.time() - T0))
with open(f'{OUT}/p9_summary.json', 'w') as f:
    json.dump(summary, f, indent=2)
log(f"ALL DONE {summary}")
