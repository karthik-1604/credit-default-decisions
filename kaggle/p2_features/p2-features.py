# Phase 2a -- rich per-customer feature table (built once, reused by every model kernel).
#
# Recipe distilled from the top public solutions of the AmEx Default Prediction competition:
#   numeric (per column): mean, std, min, max, first, last (non-null), last-lag1 (month-on-month change),
#                         last-mean, last-first, mean of the last 3 statements
#   categorical:          count, nunique, first, last
#   n_statements
# Columns are processed a chunk at a time straight from parquet so peak memory stays low.
# Outputs: train_features.parquet (with target, last_statement), test_features.parquet (with last_statement).

import os, json, time, gc
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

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


CAT = ['B_30', 'B_38', 'D_114', 'D_116', 'D_117', 'D_120', 'D_126', 'D_63', 'D_64', 'D_66', 'D_68']
CHUNK = 25


def hex_to_int64(s):
    u = int(s[-16:], 16)
    return u - (1 << 64) if u >= (1 << 63) else u


def read_cols(path, cols):
    df = pd.read_parquet(path, columns=['customer_ID', 'S_2'] + cols)
    for c in cols:
        if df[c].dtype == np.float16 or df[c].dtype == np.float64:
            df[c] = df[c].astype(np.float32)
    df['S_2'] = pd.to_datetime(df['S_2'])
    return df.sort_values(['customer_ID', 'S_2'], kind='stable').reset_index(drop=True)


def build(path):
    all_cols = [c for c in pq.ParquetFile(path).schema.names if c not in ('customer_ID', 'S_2', 'target')]
    num = [c for c in all_cols if c not in CAT]
    base = read_cols(path, [])
    g = base.groupby('customer_ID', sort=True)
    parts = [g.size().rename('n_statements').astype(np.int16), g['S_2'].max().rename('last_statement')]
    rev = g.cumcount(ascending=False).values  # 0 = latest statement, 1 = previous, ...
    del base, g
    gc.collect()

    for i in range(0, len(num), CHUNK):
        cols = num[i:i + CHUNK]
        df = read_cols(path, cols)
        g = df.groupby('customer_ID', sort=True)[cols]
        a = g.agg(['mean', 'std', 'min', 'max', 'first', 'last'])
        a.columns = [f'{c}_{s}' for c, s in a.columns]
        last_pos = df[rev == 0].set_index('customer_ID')[cols]
        lag1 = df[rev == 1].set_index('customer_ID')[cols].reindex(last_pos.index)
        last3 = df[rev <= 2].groupby('customer_ID', sort=True)[cols].mean()
        for c in cols:
            a[f'{c}_diff1'] = (last_pos[c] - lag1[c]).values
            a[f'{c}_last_minus_mean'] = a[f'{c}_last'] - a[f'{c}_mean']
            a[f'{c}_last_minus_first'] = a[f'{c}_last'] - a[f'{c}_first']
            a[f'{c}_mean_last3'] = last3[c].values
        parts.append(a.astype(np.float32))
        log(f"  numeric {i + len(cols)}/{len(num)} -> {sum(p.shape[1] if p.ndim == 2 else 1 for p in parts)} features")
        del df, g, a, last_pos, lag1, last3
        gc.collect()

    df = read_cols(path, CAT)
    g = df.groupby('customer_ID', sort=True)[CAT]
    a = g.agg(['count', 'nunique', 'first', 'last'])
    a.columns = [f'{c}_{s}' for c, s in a.columns]
    parts.append(a)
    del df, g
    gc.collect()
    out = pd.concat(parts, axis=1)
    log(f"{os.path.basename(path)}: {out.shape}, {out.memory_usage().sum() / 1e9:.2f} GB")
    return out


train = build(find('train.parquet'))
labels = pd.read_csv(find('train_labels.csv'))
if train.index.dtype != object:
    labels['customer_ID'] = labels['customer_ID'].map(hex_to_int64).astype(np.int64)
train['target'] = labels.set_index('customer_ID')['target'].reindex(train.index).values
assert train['target'].notna().mean() > 0.999, "label join failed"
train['target'] = train['target'].astype(np.int8)
train.to_parquet(f'{OUT}/train_features.parquet')
meta = dict(n_train=len(train), n_features=int(train.shape[1] - 2), default_rate=float(train['target'].mean()))
del train
gc.collect()

test = build(find('test.parquet'))
test.to_parquet(f'{OUT}/test_features.parquet')
meta['n_test'] = len(test)
meta['elapsed_s'] = round(time.time() - T0)
with open(f'{OUT}/p2_features_meta.json', 'w') as f:
    json.dump(meta, f, indent=2)
log(f"ALL DONE {meta}")
