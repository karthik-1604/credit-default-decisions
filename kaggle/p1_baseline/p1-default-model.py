# Phase 1 -- credit-card default model on the AmEx Default Prediction data.
#
# Data: competition labels (kaggle.com/competitions/amex-default-prediction) + the de-noised
# integer-dtype parquet copy of the same statements (raddar/amex-data-integer-dtypes-parquet-format).
# Each customer has up to 13 monthly statements; target = default within 18 months of the last one.
# NOTE: negatives in train were subsampled to 5% (hence the weight 20 in the official metric).
#
# What this run produces (all small files, appended as they are made):
#   p1_folds.jsonl          per-fold metrics for each feature set
#   p1_summary.json         CV summary, feature counts, timings
#   oof_<fs>.parquet        out-of-fold PD per training customer (+ target, last statement date)
#   importance_<fs>.csv     gain importance (mean over folds)
#   model_<fs>_f<k>.txt     LightGBM boosters (for phase 2/3: SHAP reason codes, drift)
#   test_pred_<fs>.parquet  test PD (+ last statement date) ; submission.csv for the best set
#
# Feature sets (ablation for "attribute engineering"):
#   last  -- each customer's most recent statement only (raw attributes)
#   agg   -- 13-month history aggregated: mean/std/min/max/last per numeric, count/last/nunique per categorical

import os, json, time, gc
import numpy as np
import pandas as pd
import lightgbm as lgb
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
log(f"input files: { {k: v for k, v in FILES.items() if not k.endswith('.png')} }")


def find(name):
    return FILES[name][0]


# ------------------------------------------------------------------ official competition metric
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
    return float(0.5 * (gini[1] / gini[0] + top_four)), float(top_four), float(gini[1] / gini[0])


# ------------------------------------------------------------------ loading
CAT = ['B_30', 'B_38', 'D_114', 'D_116', 'D_117', 'D_120', 'D_126', 'D_63', 'D_64', 'D_66', 'D_68']


def hex_to_int64(s):
    u = int(s[-16:], 16)
    return u - (1 << 64) if u >= (1 << 63) else u


def load(name):
    df = pd.read_parquet(find(name))
    for c in df.columns:
        if df[c].dtype == np.float16:
            df[c] = df[c].astype(np.float32)
    df['S_2'] = pd.to_datetime(df['S_2'])
    df = df.sort_values(['customer_ID', 'S_2'], kind='stable').reset_index(drop=True)
    log(f"{name}: {df.shape}, customer_ID dtype {df['customer_ID'].dtype}, "
        f"{df['customer_ID'].nunique()} customers, mem {df.memory_usage().sum() / 1e9:.2f} GB")
    return df


def features(df):
    """Return {'last': frame, 'agg': frame}, indexed by customer_ID, plus last statement date."""
    num = [c for c in df.columns if c not in CAT + ['customer_ID', 'S_2', 'target']]
    g = df.groupby('customer_ID', sort=True)
    last_date = g['S_2'].max()
    n_stmt = g.size().rename('n_statements')

    last = g[num + CAT].last()  # last non-null value per column
    last.columns = [f'{c}_last' for c in last.columns]

    a_num = g[num].agg(['mean', 'std', 'min', 'max', 'last'])
    a_num.columns = [f'{c}_{s}' for c, s in a_num.columns]
    a_cat = g[CAT].agg(['count', 'last', 'nunique'])
    a_cat.columns = [f'{c}_{s}' for c, s in a_cat.columns]
    agg = pd.concat([a_num, a_cat, n_stmt], axis=1)
    for c in agg.columns:
        if agg[c].dtype == np.float64:
            agg[c] = agg[c].astype(np.float32)
    return {'last': last, 'agg': agg}, last_date


def cat_cols(frame):
    return [c for c in frame.columns if any(c == f'{k}_last' for k in CAT)]


# ------------------------------------------------------------------ train
train = load('train.parquet')
labels = pd.read_csv(find('train_labels.csv'))
if train['customer_ID'].dtype != object:
    labels['customer_ID'] = labels['customer_ID'].map(hex_to_int64).astype(np.int64)
labels = labels.set_index('customer_ID')['target']
FEATS, train_last_date = features(train)
del train
gc.collect()
y = labels.reindex(FEATS['agg'].index)
assert y.notna().mean() > 0.999, f"label join failed: {y.notna().mean():.4f}"
y = y.astype(int).values
log(f"train customers {len(y)}, default rate (subsampled) {y.mean():.4f}; "
    f"feature counts: last={FEATS['last'].shape[1]}, agg={FEATS['agg'].shape[1]}")

PARAMS = dict(objective='binary', learning_rate=0.05, num_leaves=100, min_data_in_leaf=40,
              feature_fraction=0.20, bagging_fraction=0.80, bagging_freq=1, lambda_l2=2.0,
              n_jobs=4, verbose=-1, seed=42)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
SUMMARY = {'n_train': int(len(y)), 'train_default_rate_subsampled': float(y.mean()), 'sets': {}}
BEST_ITERS = {}

for fs in ['last', 'agg']:
    X = FEATS[fs]
    cats = cat_cols(X)
    oof = np.zeros(len(y))
    imp = np.zeros(X.shape[1])
    iters = []
    for k, (tr, va) in enumerate(skf.split(X, y)):
        t = time.time()
        dtr = lgb.Dataset(X.iloc[tr], y[tr], categorical_feature=cats, free_raw_data=True)
        dva = lgb.Dataset(X.iloc[va], y[va], categorical_feature=cats, reference=dtr)
        m = lgb.train(PARAMS, dtr, num_boost_round=4000, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(500)])
        oof[va] = m.predict(X.iloc[va], num_iteration=m.best_iteration)
        imp += m.feature_importance('gain') / 5
        iters.append(m.best_iteration)
        m.save_model(f'{OUT}/model_{fs}_f{k}.txt', num_iteration=m.best_iteration)
        am, top4, gini = amex_metric(y[va], oof[va])
        r = dict(set=fs, fold=k, amex=am, top4=top4, gini=gini, auc=float(roc_auc_score(y[va], oof[va])),
                 best_iter=int(m.best_iteration), secs=round(time.time() - t, 1))
        append('p1_folds.jsonl', r)
        log(f"  {fs} fold {k}: {r}")
        del dtr, dva, m
        gc.collect()
    am, top4, gini = amex_metric(y, oof)
    SUMMARY['sets'][fs] = dict(n_features=int(X.shape[1]), oof_amex=am, oof_top4=top4, oof_gini=gini,
                               oof_auc=float(roc_auc_score(y, oof)), best_iters=iters)
    BEST_ITERS[fs] = iters
    log(f"== {fs}: OOF amex {am:.4f} (top4 {top4:.4f}, gini {gini:.4f}), AUC {SUMMARY['sets'][fs]['oof_auc']:.4f}")
    pd.DataFrame({'customer_ID': X.index, 'target': y, 'pd': oof,
                  'last_statement': train_last_date.reindex(X.index).values}).to_parquet(f'{OUT}/oof_{fs}.parquet')
    pd.Series(imp, index=X.columns).sort_values(ascending=False).to_csv(f'{OUT}/importance_{fs}.csv')
    SUMMARY['elapsed_s'] = round(time.time() - T0)
    with open(f'{OUT}/p1_summary.json', 'w') as f:
        json.dump(SUMMARY, f, indent=2)

train_index = {fs: FEATS[fs].columns for fs in FEATS}
del FEATS
gc.collect()

# ------------------------------------------------------------------ test predictions (for a late submission)
test = load('test.parquet')
TFEATS, test_last_date = features(test)
del test
gc.collect()
best_fs = max(SUMMARY['sets'], key=lambda s: SUMMARY['sets'][s]['oof_amex'])
for fs in ['last', 'agg']:
    X = TFEATS[fs][train_index[fs]]
    p = np.zeros(len(X))
    for k in range(5):
        p += lgb.Booster(model_file=f'{OUT}/model_{fs}_f{k}.txt').predict(X) / 5
    pd.DataFrame({'customer_ID': X.index, 'pd': p,
                  'last_statement': test_last_date.reindex(X.index).values}).to_parquet(f'{OUT}/test_pred_{fs}.parquet')
    log(f"test predictions {fs}: {len(p)} customers, mean PD {p.mean():.4f}")
    if fs == best_fs:
        sub = pd.read_csv(find('sample_submission.csv'))
        key = sub['customer_ID'] if X.index.dtype == object else sub['customer_ID'].map(hex_to_int64)
        sub['prediction'] = pd.Series(p, index=X.index).reindex(key.values).values
        assert sub['prediction'].notna().all(), "submission join failed"
        sub.to_csv(f'{OUT}/submission.csv', index=False)
        log(f"submission.csv written from '{fs}' ({len(sub)} rows)")

SUMMARY['best_set'] = best_fs
SUMMARY['elapsed_s'] = round(time.time() - T0)
with open(f'{OUT}/p1_summary.json', 'w') as f:
    json.dump(SUMMARY, f, indent=2)
log("ALL DONE")
