# Phase 3 -- GPU gradient boosting on the phase-2 feature table (1,815 features per customer).
# Models: XGBoost (CUDA) and CatBoost (GPU). Same 5 stratified folds (seed 42) as phase 1, so
# every model's out-of-fold predictions line up row-for-row for the blend in phase 4.
# Outputs (small): p3_folds.jsonl, p3_summary.json, oof_<model>.parquet, test_<model>.parquet

import os, json, time, gc
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

T0 = time.time()
OUT = '/kaggle/working'


def log(msg):
    print(f"[{time.time() - T0:7.0f}s] {msg}", flush=True)


def append(path, obj):
    with open(f'{OUT}/{path}', 'a') as f:
        f.write(json.dumps(obj) + '\n')


FILES = {}
for root, _, files in os.walk('/kaggle/input'):
    for fn in files:
        FILES.setdefault(fn, []).append(os.path.join(root, fn))


def find(name):
    return FILES[name][0]


import subprocess  # no torch here: the kernel may get a P100, which Kaggle's torch build no longer supports
log(subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv'],
                   capture_output=True, text=True).stdout.strip())
_probe = xgb.train(dict(tree_method='hist', device='cuda'),
                   xgb.DMatrix(np.random.rand(1000, 5), label=np.random.randint(0, 2, 1000)), num_boost_round=2)
log(f"XGBoost {xgb.__version__} trained on CUDA OK")
del _probe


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


train = pd.read_parquet(find('train_features.parquet'))
y = train.pop('target').values.astype(int)
train_last = train.pop('last_statement')
X = train.astype(np.float32)
del train
gc.collect()
cols = list(X.columns)
log(f"train {X.shape}, default rate {y.mean():.4f}")

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
FOLDS = list(skf.split(X, y))
SUMMARY = {}

XGB_PARAMS = dict(objective='binary:logistic', eval_metric='logloss', tree_method='hist', device='cuda',
                  max_depth=7, learning_rate=0.03, subsample=0.88, colsample_bytree=0.5,
                  min_child_weight=8, reg_lambda=2.0, seed=42)
CAT_PARAMS = dict(iterations=6000, learning_rate=0.05, depth=7, task_type='GPU', border_count=128,
                  l2_leaf_reg=4.0, random_seed=42, eval_metric='Logloss', od_type='Iter', od_wait=200,
                  verbose=1000)

models = {}
for name in ['xgb', 'cat']:
    oof = np.zeros(len(y))
    models[name] = []
    for k, (tr, va) in enumerate(FOLDS):
        t = time.time()
        if name == 'xgb':
            dtr = xgb.QuantileDMatrix(X.iloc[tr].values, y[tr])
            dva = xgb.QuantileDMatrix(X.iloc[va].values, y[va], ref=dtr)
            m = xgb.train(XGB_PARAMS, dtr, num_boost_round=6000, evals=[(dva, 'va')],
                          early_stopping_rounds=200, verbose_eval=1000)
            oof[va] = m.predict(dva, iteration_range=(0, m.best_iteration + 1))
            best = m.best_iteration
            m.save_model(f'{OUT}/model_xgb_f{k}.json')
            del dtr, dva
        else:
            m = CatBoostClassifier(**CAT_PARAMS)
            m.fit(X.iloc[tr].values, y[tr], eval_set=(X.iloc[va].values, y[va]), use_best_model=True)
            oof[va] = m.predict_proba(X.iloc[va].values)[:, 1]
            best = m.get_best_iteration()
            m.save_model(f'{OUT}/model_cat_f{k}.cbm')
        models[name].append(m)
        r = dict(model=name, fold=k, amex=amex_metric(y[va], oof[va]), auc=float(roc_auc_score(y[va], oof[va])),
                 best_iter=int(best), secs=round(time.time() - t, 1))
        append('p3_folds.jsonl', r)
        log(f"  {r}")
        gc.collect()
    SUMMARY[name] = dict(oof_amex=amex_metric(y, oof), oof_auc=float(roc_auc_score(y, oof)))
    log(f"== {name}: OOF amex {SUMMARY[name]['oof_amex']:.4f} AUC {SUMMARY[name]['oof_auc']:.4f}")
    pd.DataFrame({'customer_ID': X.index, 'target': y, 'pd': oof,
                  'last_statement': train_last.values}).to_parquet(f'{OUT}/oof_{name}.parquet')
    with open(f'{OUT}/p3_summary.json', 'w') as f:
        json.dump(SUMMARY, f, indent=2)

del X
gc.collect()

test = pd.read_parquet(find('test_features.parquet'))
test_last = test.pop('last_statement')
ids = test.index
preds = {n: np.zeros(len(test)) for n in models}
STEP = 150_000
for s in range(0, len(test), STEP):
    chunk = test.iloc[s:s + STEP][cols].values.astype(np.float32)
    for n, ms in models.items():
        for m in ms:
            if n == 'xgb':
                p = m.predict(xgb.DMatrix(chunk), iteration_range=(0, m.best_iteration + 1))
            else:
                p = m.predict_proba(chunk)[:, 1]
            preds[n][s:s + STEP] += p / len(ms)
    log(f"  test rows {min(s + STEP, len(test))}/{len(test)}")
for n, p in preds.items():
    pd.DataFrame({'customer_ID': ids, 'pd': p, 'last_statement': test_last.values}).to_parquet(f'{OUT}/test_{n}.parquet')
SUMMARY['elapsed_s'] = round(time.time() - T0)
with open(f'{OUT}/p3_summary.json', 'w') as f:
    json.dump(SUMMARY, f, indent=2)
log(f"ALL DONE {SUMMARY}")
