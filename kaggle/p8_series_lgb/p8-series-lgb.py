# Phase 8 (step 2b of the winner-recipe ablation) -- phase 5 features + "LGB series OOF" features.
#
# Identical to phase 5 (same features, same LightGBM params, same 5 folds with seed 42) except that the
# 14 series features from phase 7 are appended: s0..s12 (out-of-fold statement-level prediction for the
# j-th latest statement, NaN if missing) and s_mean. Phase 7 used the SAME customer-level folds, so for
# every training customer these values come from a model that never saw that customer: no leakage.
# Test series = mean of phase 7's 5 fold models. The difference vs phase 5 is attributable to the series
# features alone (clean ablation step).
#
# Re-implemented from the 1st-place write-up (jxzly, AmEx Default Prediction 2022; their repo has no
# licence, so no code is copied).
#
# Numeric columns (denoised as floor(x*100)/100), four series per column:
#   raw, diff (month-on-month), user-rank (pct rank within the customer's own history),
#   month-rank (pct rank within the statement month across all customers of the same split)
#   -> mean, std, min, max, sum, last over all statements                      (4 x 6 = 24)
#   last 3 statements, raw and diff -> mean, std, min, max, sum               (2 x 5 = 10)
#   last 6 statements, raw          -> mean, std, min, max, sum               (5)
# Categorical columns: one-hot per level -> all statements mean, std, sum, last; last 3 mean, std, sum
# Plus n_statements.
#
# Memory plan (CPU kernel, ~30 GB): raw rows as float32, month-ranks as float16 (values in [0,1]),
# features built one customer chunk at a time into a preallocated float32 matrix (train), and
# computed + predicted chunk by chunk for test (never materialised in full).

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
STATS5 = ['mean', 'std', 'min', 'max', 'sum']
SERIES = [f's{j}' for j in range(13)] + ['s_mean']


def load_series(name):
    s = pd.read_parquet(find(name))
    s = s.drop_duplicates('customer_ID').set_index('customer_ID')[SERIES].astype(np.float32)
    log(f"{name}: {len(s)} customers, {len(SERIES)} series columns")
    return s


def load_raw(name):
    df = pd.read_parquet(find(name))
    df = df.drop(columns=[c for c in ['target'] if c in df.columns])
    df['S_2'] = pd.to_datetime(df['S_2'])
    df = df.sort_values(['customer_ID', 'S_2'], kind='stable').reset_index(drop=True)
    num = [c for c in df.columns if c not in CAT + ['customer_ID', 'S_2']]
    for c in num:  # denoise, column by column to keep memory flat
        df[c] = (np.floor(df[c].astype(np.float64) * 100) / 100).astype(np.float32)
    month = (df['S_2'].dt.year * 12 + df['S_2'].dt.month).values
    M = np.empty((len(df), len(num)), dtype=np.float16)
    for j, c in enumerate(num):
        M[:, j] = df.groupby(month)[c].rank(pct=True).values.astype(np.float16)
    cid = df['customer_ID'].values
    starts = np.r_[0, np.flatnonzero(cid[1:] != cid[:-1]) + 1]
    log(f"{name}: {len(df)} rows, {len(starts)} customers, {len(num)} numeric; month-ranks done")
    return df, M, num, starts


def chunk_features(sub, Msub, num, levels):
    cid = sub['customer_ID'].values
    rev = sub.groupby(cid, sort=False).cumcount(ascending=False).values  # 0 = latest statement
    raw = sub[num]
    G = raw.groupby(cid, sort=True)
    diff = G.diff().astype(np.float32)
    urank = G.rank(pct=True).astype(np.float32)
    mrank = pd.DataFrame(Msub.astype(np.float32), columns=num, index=raw.index)

    def agg(frame, mask, stats, tag):
        f = frame if mask is None else frame[mask]
        k = cid if mask is None else cid[mask]
        a = f.groupby(k, sort=True).agg(stats)
        a.columns = [f'{c}_{tag}_{s}' for c, s in a.columns]
        return a.astype(np.float32)

    def last(frame, tag):
        m = rev == 0
        l = frame[m].set_axis(cid[m])
        l.columns = [f'{c}_{tag}_last' for c in frame.columns]
        return l.astype(np.float32)

    blocks = []
    for tag, fr in [('raw', raw), ('diff', diff), ('urank', urank), ('mrank', mrank)]:
        blocks += [agg(fr, None, STATS5, tag), last(fr, tag)]
    for tag, fr in [('raw', raw), ('diff', diff)]:
        blocks.append(agg(fr, rev <= 2, STATS5, tag + 'L3'))
    blocks.append(agg(raw, rev <= 5, STATS5, 'rawL6'))
    oh = {}
    for c in CAT:
        v = sub[c].values
        for lev in levels[c]:
            oh[f'{c}={lev}'] = (pd.isna(v) if lev == 'nan' else (v == lev)).astype(np.float32)
    oh = pd.DataFrame(oh, index=raw.index)
    blocks += [agg(oh, None, ['mean', 'std', 'sum'], 'oh'), last(oh, 'oh'),
               agg(oh, rev <= 2, ['mean', 'std', 'sum'], 'ohL3')]
    blocks.append(pd.Series(np.bincount(np.unique(cid, return_inverse=True)[1]).astype(np.float32),
                            index=np.unique(cid), name='n_statements'))
    return pd.concat(blocks, axis=1)


def customer_chunks(starts, n_rows, n_chunks):
    edges = np.linspace(0, len(starts), n_chunks + 1).astype(int)
    for a, b in zip(edges[:-1], edges[1:]):
        r0 = starts[a]
        r1 = starts[b] if b < len(starts) else n_rows
        yield a, b, r0, r1


# ------------------------------------------------------------------ train features
df, M, num, starts = load_raw('train.parquet')
levels = {}
for c in CAT:
    v = df[c].values
    u = [x.item() if hasattr(x, 'item') else x for x in np.unique(v[~pd.isna(v)])]
    levels[c] = u + (['nan'] if pd.isna(v).any() else [])
log(f"one-hot levels: { {c: len(v) for c, v in levels.items()} }")
customers = df['customer_ID'].values[starts]
ser_tr = load_series('series_train.parquet')
cov = ser_tr.index.isin(customers).mean()
assert cov > 0.999 and len(ser_tr) == len(customers), f"series_train does not match train customers ({cov:.4f})"
X = None
names = None
for a, b, r0, r1 in customer_chunks(starts, len(df), 6):
    F = chunk_features(df.iloc[r0:r1], M[r0:r1], num, levels)
    assert (F.index.values == customers[a:b]).all(), "customer order mismatch"
    F = F.join(ser_tr.reindex(F.index))
    if X is None:
        names = list(F.columns)
        X = np.empty((len(customers), len(names)), dtype=np.float32)
        log(f"feature count {len(names)} -> train matrix {X.nbytes / 1e9:.1f} GB")
    X[a:b] = F[names].values
    log(f"  train customers {b}/{len(customers)}")
    del F
    gc.collect()
del df, M, ser_tr
gc.collect()
log(f"series columns present: {all(s in names for s in SERIES)}; s0 non-null share "
    f"{np.isfinite(X[:, names.index('s0')]).mean():.4f}")

labels = pd.read_csv(find('train_labels.csv'))
if customers.dtype != object:
    labels['customer_ID'] = labels['customer_ID'].map(hex_to_int64).astype(np.int64)
y = labels.set_index('customer_ID')['target'].reindex(customers)
assert y.notna().mean() > 0.999, "label join failed"
y = y.astype(int).values

# ------------------------------------------------------------------ LightGBM, same params/folds as phase 1
# v1 was OOM-killed here (13.4 GB float matrix + binned dataset + fold subsets + histogram cache).
# Fix: move the float matrix to disk (memory-mapped; only fold slices are read into RAM) and cap the
# LightGBM histogram cache. Model parameters are unchanged from phase 1 except histogram_pool_size,
# which only limits caching and does not change the trees.
import shutil
for d in ['/kaggle/working', '/tmp', '/kaggle/temp']:
    if os.path.isdir(d):
        log(f"disk {d}: {shutil.disk_usage(d).free / 1e9:.1f} GB free")
TMP = next((d for d in ['/tmp', '/kaggle/temp'] if os.path.isdir(d) and shutil.disk_usage(d).free > X.nbytes * 1.2),
           '/kaggle/working')
np.save(f'{TMP}/X_train.npy', X)
del X
gc.collect()
X = np.load(f'{TMP}/X_train.npy', mmap_mode='r')
log(f"train matrix memory-mapped from {TMP}")

PARAMS = dict(objective='binary', learning_rate=0.05, num_leaves=100, min_data_in_leaf=40,
              feature_fraction=0.20, bagging_fraction=0.80, bagging_freq=1, lambda_l2=2.0,
              n_jobs=4, verbose=-1, seed=42, histogram_pool_size=4096)
full = lgb.Dataset(X, label=y, feature_name=[f'f{i}' for i in range(len(names))], free_raw_data=True,
                   params={'max_bin': 255, 'verbose': -1})
full.construct()
log("LightGBM dataset constructed")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof = np.zeros(len(y))
imp = np.zeros(len(names))
for k, (tr, va) in enumerate(skf.split(np.zeros(len(y)), y)):
    t = time.time()
    m = lgb.train(PARAMS, full.subset(tr), num_boost_round=4000, valid_sets=[full.subset(va)],
                  callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(250)])
    oof[va] = m.predict(np.asarray(X[va], dtype=np.float32), num_iteration=m.best_iteration)
    imp += m.feature_importance('gain') / 5
    m.save_model(f'{OUT}/model_p8_f{k}.txt', num_iteration=m.best_iteration)
    r = dict(fold=k, amex=amex_metric(y[va], oof[va]), auc=float(roc_auc_score(y[va], oof[va])),
             best_iter=int(m.best_iteration), secs=round(time.time() - t, 1))
    append('p8_folds.jsonl', r)
    log(f"  fold {r}")
    del m
    gc.collect()
SUMMARY = dict(n_features=len(names), oof_amex=amex_metric(y, oof), oof_auc=float(roc_auc_score(y, oof)))
log(f"== p8 OOF amex {SUMMARY['oof_amex']:.5f} AUC {SUMMARY['oof_auc']:.5f}")
pd.DataFrame({'customer_ID': customers, 'target': y, 'pd': oof}).to_parquet(f'{OUT}/oof_p8.parquet')
pd.Series(imp, index=names).sort_values(ascending=False).head(300).to_csv(f'{OUT}/importance_p8_top300.csv')
with open(f'{OUT}/p8_summary.json', 'w') as f:
    json.dump(SUMMARY, f, indent=2)
del X, full
gc.collect()
os.remove(f'{TMP}/X_train.npy')

# ------------------------------------------------------------------ test: features + prediction per chunk
models = [lgb.Booster(model_file=f'{OUT}/model_p8_f{k}.txt') for k in range(5)]
df, M, num_t, starts = load_raw('test.parquet')
assert num_t == num, "test columns differ from train"
tcust = df['customer_ID'].values[starts]
ser_te = load_series('series_test.parquet')
cov = pd.Index(tcust).isin(ser_te.index).mean()
assert cov > 0.999, f"series_test does not cover test customers ({cov:.4f})"
pred = np.zeros(len(tcust))
for a, b, r0, r1 in customer_chunks(starts, len(df), 10):
    F = chunk_features(df.iloc[r0:r1], M[r0:r1], num, levels)
    assert (F.index.values == tcust[a:b]).all(), "test customer order mismatch"
    F = F.join(ser_te.reindex(F.index))
    Xc = F.reindex(columns=names).values.astype(np.float32)
    pred[a:b] = np.mean([mm.predict(Xc) for mm in models], axis=0)
    log(f"  test customers {b}/{len(tcust)}")
    del F, Xc
    gc.collect()
pd.DataFrame({'customer_ID': tcust, 'pd': pred}).to_parquet(f'{OUT}/test_p8.parquet')
sub = pd.read_csv(find('sample_submission.csv'))
key = sub['customer_ID'].map(hex_to_int64) if tcust.dtype != object else sub['customer_ID']
sub['prediction'] = pd.Series(pred, index=tcust).reindex(key.values).values
assert sub['prediction'].notna().all(), "submission join failed"
sub.to_csv(f'{OUT}/submission.csv', index=False)
SUMMARY['elapsed_s'] = round(time.time() - T0)
with open(f'{OUT}/p8_summary.json', 'w') as f:
    json.dump(SUMMARY, f, indent=2)
log(f"ALL DONE {SUMMARY}")
