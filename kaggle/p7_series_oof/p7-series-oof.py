# Phase 7 (step 2a of the winner-recipe ablation) -- statement-level "series" model.
#
# Idea from the 1st-place write-up (jxzly, AmEx Default Prediction 2022; repo has no licence, so this is
# a re-implementation from the description, no code copied): train a LightGBM on individual monthly
# statements (each row labelled with its customer's target), take its out-of-fold prediction for every
# statement, and give the customer-level model those predictions as 13 extra features.
#
# Leakage control: folds are assigned per CUSTOMER with the same StratifiedKFold(5, shuffle, seed 42) over
# the sorted customer list as phases 1-5, so a statement is only ever predicted by a model that never saw
# any statement of that customer. Test statements get the mean of the 5 fold models.
#
# Row features: denoised raw numeric (floor(x*100)/100), categoricals as numbers, month-on-month diff of
# each numeric column, statement position (0 = latest), number of statements.
# Outputs: series_train.parquet (customer_ID, target, s0..s12, s_mean), series_test.parquet,
#          p7_summary.json, p7_folds.jsonl. s0 = latest statement; NaN where the customer has fewer.

import os, json, time, gc, shutil
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

T0 = time.time()
OUT = '/kaggle/working'
NS = 13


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


CAT = ['B_30', 'B_38', 'D_114', 'D_116', 'D_117', 'D_120', 'D_126', 'D_63', 'D_64', 'D_66', 'D_68']


def load_raw(name):
    df = pd.read_parquet(find(name))
    df = df.drop(columns=[c for c in ['target'] if c in df.columns])
    df['S_2'] = pd.to_datetime(df['S_2'])
    df = df.sort_values(['customer_ID', 'S_2'], kind='stable').reset_index(drop=True)
    num = [c for c in df.columns if c not in CAT + ['customer_ID', 'S_2']]
    for c in num:
        df[c] = (np.floor(df[c].astype(np.float64) * 100) / 100).astype(np.float32)
    cid = df['customer_ID'].values
    starts = np.r_[0, np.flatnonzero(cid[1:] != cid[:-1]) + 1]
    log(f"{name}: {len(df)} rows, {len(starts)} customers, {len(num)} numeric")
    return df, num, starts


def row_matrix(sub, num, out=None):
    """Row features for a block of whole customers (rows sorted by customer, then date)."""
    n = len(sub)
    cid = sub['customer_ID'].values
    first = np.r_[True, cid[1:] != cid[:-1]]
    lens = np.diff(np.r_[np.flatnonzero(first), n])
    pos = np.arange(n) - np.repeat(np.flatnonzero(first), lens)          # 0 = oldest
    nst = np.repeat(lens, lens)
    rev = nst - 1 - pos                                                    # 0 = latest
    k = len(num)
    X = out if out is not None else np.empty((n, 2 * k + len(CAT) + 2), dtype=np.float32)
    R = sub[num].values.astype(np.float32)
    X[:, :k] = R
    D = np.empty_like(R)
    D[1:] = R[1:] - R[:-1]
    D[first] = np.nan
    X[:, k:2 * k] = D
    del R, D
    X[:, 2 * k:2 * k + len(CAT)] = sub[CAT].astype('float32').values  # nullable ints -> NaN
    X[:, -2] = rev
    X[:, -1] = nst
    return X, rev, lens


def to_series(p, rev, lens):
    """Row predictions -> (n_customers, 13) matrix, column j = j-th latest statement."""
    ci = np.repeat(np.arange(len(lens)), lens)
    S = np.full((len(lens), NS), np.nan, dtype=np.float32)
    keep = rev < NS
    S[ci[keep], rev[keep]] = p[keep]
    return S


def series_frame(cust, S):
    f = pd.DataFrame(S, columns=[f's{j}' for j in range(NS)])
    f.insert(0, 'customer_ID', cust)
    f['s_mean'] = np.nanmean(S, axis=1)
    return f


# ------------------------------------------------------------------ train rows
df, num, starts = load_raw('train.parquet')
customers = df['customer_ID'].values[starts]
labels = pd.read_csv(find('train_labels.csv'))
if customers.dtype != object:
    labels['customer_ID'] = labels['customer_ID'].map(hex_to_int64).astype(np.int64)
y = labels.set_index('customer_ID')['target'].reindex(customers)
assert y.notna().mean() > 0.999, "label join failed"
y = y.astype(int).values

TMP = next((d for d in ['/tmp', '/kaggle/temp'] if os.path.isdir(d)), '/kaggle/working')
n_feat = 2 * len(num) + len(CAT) + 2
Xm = np.lib.format.open_memmap(f'{TMP}/X_rows.npy', mode='w+', dtype=np.float32, shape=(len(df), n_feat))
rev_all = np.empty(len(df), dtype=np.int64)
lens_all = []
edges = np.linspace(0, len(starts), 7).astype(int)
for a, b in zip(edges[:-1], edges[1:]):
    r0, r1 = starts[a], (starts[b] if b < len(starts) else len(df))
    _, rv, ln = row_matrix(df.iloc[r0:r1], num, out=Xm[r0:r1])
    rev_all[r0:r1] = rv
    lens_all.append(ln)
    log(f"  train rows {r1}/{len(df)}")
lens_all = np.concatenate(lens_all)
assert len(lens_all) == len(customers)
Xm.flush()
del df, Xm
gc.collect()
X = np.load(f'{TMP}/X_rows.npy', mmap_mode='r')
cust_of_row = np.repeat(np.arange(len(customers)), lens_all)
y_row = y[cust_of_row]
log(f"row matrix {X.shape} ({X.nbytes / 1e9:.1f} GB) memory-mapped from {TMP}; positive rows {y_row.mean():.3f}")

PARAMS = dict(objective='binary', learning_rate=0.08, num_leaves=100, min_data_in_leaf=100,
              feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=2.0,
              n_jobs=4, verbose=-1, seed=42, histogram_pool_size=4096)
fnames = [f'{c}_raw' for c in num] + [f'{c}_diff' for c in num] + CAT + ['rev', 'n_statements']
full = lgb.Dataset(X, label=y_row, feature_name=fnames, free_raw_data=True, params={'max_bin': 255, 'verbose': -1})
full.construct()
log("LightGBM row dataset constructed")

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
fold_of_cust = np.empty(len(customers), dtype=np.int64)
for k, (_, va) in enumerate(skf.split(np.zeros(len(y)), y)):
    fold_of_cust[va] = k
fold_of_row = fold_of_cust[cust_of_row]
oof_row = np.zeros(len(y_row), dtype=np.float32)
for k in range(5):
    t = time.time()
    tr = np.flatnonzero(fold_of_row != k)
    va = np.flatnonzero(fold_of_row == k)
    m = lgb.train(PARAMS, full.subset(tr), num_boost_round=1500, valid_sets=[full.subset(va)],
                  callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(250)])
    for s in range(0, len(va), 500_000):
        idx = va[s:s + 500_000]
        oof_row[idx] = m.predict(np.asarray(X[idx], dtype=np.float32), num_iteration=m.best_iteration)
    m.save_model(f'{OUT}/model_p7_f{k}.txt', num_iteration=m.best_iteration)
    r = dict(fold=k, row_auc=float(roc_auc_score(y_row[va], oof_row[va])), best_iter=int(m.best_iteration),
             secs=round(time.time() - t, 1))
    append('p7_folds.jsonl', r)
    log(f"  fold {r}")
    del m
    gc.collect()

S = to_series(oof_row, rev_all, lens_all)
tr_frame = series_frame(customers, S)
tr_frame.insert(1, 'target', y)
tr_frame.to_parquet(f'{OUT}/series_train.parquet')
SUMMARY = dict(n_row_features=n_feat, n_rows=int(len(y_row)),
               row_oof_auc=float(roc_auc_score(y_row, oof_row)),
               cust_amex_latest=amex_metric(y, S[:, 0]),
               cust_amex_mean=amex_metric(y, tr_frame['s_mean'].values))
log(f"== p7 series OOF {SUMMARY}")
with open(f'{OUT}/p7_summary.json', 'w') as f:
    json.dump(SUMMARY, f, indent=2)
del X, full, oof_row, S
gc.collect()
os.remove(f'{TMP}/X_rows.npy')

# ------------------------------------------------------------------ test rows: mean of the 5 fold models
models = [lgb.Booster(model_file=f'{OUT}/model_p7_f{k}.txt') for k in range(5)]
df, num_t, starts = load_raw('test.parquet')
assert num_t == num, "test columns differ from train"
tcust = df['customer_ID'].values[starts]
parts = []
edges = np.linspace(0, len(starts), 11).astype(int)
for a, b in zip(edges[:-1], edges[1:]):
    r0, r1 = starts[a], (starts[b] if b < len(starts) else len(df))
    Xc, rv, ln = row_matrix(df.iloc[r0:r1], num)
    p = np.mean([mm.predict(Xc) for mm in models], axis=0).astype(np.float32)
    parts.append(to_series(p, rv, ln))
    log(f"  test customers {b}/{len(tcust)}")
    del Xc, p
    gc.collect()
S_test = np.concatenate(parts)
assert len(S_test) == len(tcust)
series_frame(tcust, S_test).to_parquet(f'{OUT}/series_test.parquet')
SUMMARY['elapsed_s'] = round(time.time() - T0)
with open(f'{OUT}/p7_summary.json', 'w') as f:
    json.dump(SUMMARY, f, indent=2)
log(f"ALL DONE {SUMMARY}")
