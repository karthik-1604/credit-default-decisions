# Phase 11 -- score stability (business layer step 5, PSI only).
# Question: does the population the model scores later look like the population it was built on?
# Population Stability Index, PSI = sum over bins (actual% - expected%) * ln(actual% / expected%),
# bins = deciles of the TRAIN score (expected). Usual reading: < 0.10 stable, 0.10-0.25 watch, > 0.25 act.
#  A. Score PSI: train out-of-fold PD vs test PD, overall and by month of the customer's latest statement,
#     for p1 (first LightGBM) and p8 (best single). The blend is rank-based, so its scores are not on a PD scale
#     and are left out of PSI.
#  B. Characteristic stability: PSI of the latest-statement value of the strongest raw variables, same splits.
# Caveat: test PD is the mean of 5 fold models while train PD is one fold model per customer, so the test
# distribution is slightly smoother; this alone adds a little PSI.
# Outputs: p11_summary.json, p11_psi_by_month.csv, fig_psi_by_month.png

import os, json, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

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


NBINS = 10
EPS = 1e-6
FEATS = ['P_2', 'D_44', 'B_9', 'D_48', 'B_1', 'D_39', 'R_1', 'S_3', 'B_2', 'D_42']   # p1 top drivers first


def psi(expected, actual, edges):
    e = np.histogram(expected, edges)[0] / max(len(expected), 1)
    a = np.histogram(actual, edges)[0] / max(len(actual), 1)
    e, a = np.clip(e, EPS, None), np.clip(a, EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def edges_of(x):
    q = np.unique(np.nanquantile(x, np.linspace(0, 1, NBINS + 1)))
    q[0], q[-1] = -np.inf, np.inf
    return q


def month_of(s):
    s = pd.to_datetime(pd.Series(s))
    return (s.dt.year.astype(str) + '-' + s.dt.month.astype(str).str.zfill(2)).values


# ---------------- A. score PSI ----------------
tr = pd.read_parquet(find('oof_agg.parquet'))[['customer_ID', 'pd', 'last_statement']].rename(columns={'pd': 'p1'})
tr = tr.merge(pd.read_parquet(find('oof_p8.parquet'))[['customer_ID', 'pd']].rename(columns={'pd': 'p8'}), on='customer_ID')
te = pd.read_parquet(find('test_pred_agg.parquet'))[['customer_ID', 'pd', 'last_statement']].rename(columns={'pd': 'p1'})
te = te.merge(pd.read_parquet(find('test_p8.parquet'))[['customer_ID', 'pd']].rename(columns={'pd': 'p8'}), on='customer_ID')
log(f"train {len(tr)}, test {len(te)} customers after joins")
assert len(tr) > 458_000 and len(te) > 924_000, "join lost rows"
tr['month'], te['month'] = month_of(tr['last_statement']), month_of(te['last_statement'])
log(f"train months {tr['month'].value_counts().sort_index().to_dict()}")
log(f"test months {te['month'].value_counts().sort_index().to_dict()}")

rows = []
summary = dict(bins=NBINS, rule='PSI < 0.10 stable, 0.10-0.25 watch, > 0.25 act', score={}, features={})
for m in ['p1', 'p8']:
    ed = edges_of(tr[m].values)
    overall = psi(tr[m].values, te[m].values, ed)
    by_month = {}
    for mo, g in te.groupby('month'):
        if len(g) < 1000:
            continue
        v = psi(tr[m].values, g[m].values, ed)
        by_month[mo] = dict(n=int(len(g)), psi=v, mean_pd=float(g[m].mean()))
        rows.append(dict(kind='score', name=m, month=mo, n=int(len(g)), psi=v))
    summary['score'][m] = dict(train_mean_pd=float(tr[m].mean()), test_mean_pd=float(te[m].mean()),
                               psi_overall=overall, by_month=by_month)
    per_month = {k: round(v['psi'], 4) for k, v in by_month.items()}
    log(f"score {m}: PSI overall {overall:.4f}; by month {per_month}")

# ---------------- B. characteristic stability (latest-statement values) ----------------
def latest(name):
    cols = ['customer_ID', 'S_2'] + FEATS
    d = pd.read_parquet(find(name), columns=cols)
    d['S_2'] = pd.to_datetime(d['S_2'])
    d = d.sort_values(['customer_ID', 'S_2'], kind='stable').groupby('customer_ID', sort=False).tail(1)
    d['month'] = month_of(d['S_2'])
    return d


ftr, fte = latest('train.parquet'), latest('test.parquet')
log(f"latest statements: train {len(ftr)}, test {len(fte)}")
# Two views per variable: 'raw' = values as stored; 'model' = after the denoise floor(x*100)/100 that the
# p5/p8 feature pipeline applies. p11b found that R_1 still carries the original uniform noise (0-0.01) in train
# but is clean (exact 0.0 / 1.0) in test, so its raw PSI is a preprocessing mismatch, not population drift.
VIEWS = {'raw': lambda x: x, 'model': lambda x: np.floor(x * 100) / 100}


def with_nan(x_ref, x, ed):
    base = psi(x_ref[~np.isnan(x_ref)], x[~np.isnan(x)], ed)
    e_nan, a_nan = max(np.isnan(x_ref).mean(), EPS), max(np.isnan(x).mean(), EPS)
    return base + float((a_nan - e_nan) * np.log(a_nan / e_nan))


for f in FEATS:
    summary['features'][f] = dict(missing_train=float(ftr[f].isna().mean()), missing_test=float(fte[f].isna().mean()))
    for view, tf in VIEWS.items():
        a = tf(ftr[f].astype('float64').values)
        b = tf(fte[f].astype('float64').values)
        ed = edges_of(a[~np.isnan(a)])
        overall = with_nan(a, b, ed)
        by_month = {}
        for mo, g in fte.groupby('month'):
            if len(g) < 1000:
                continue
            v = with_nan(a, tf(g[f].astype('float64').values), ed)
            by_month[mo] = v
            rows.append(dict(kind=f'feature_{view}', name=f, month=mo, n=int(len(g)), psi=v))
        summary['features'][f][view] = dict(psi_overall=overall, by_month=by_month)
    log(f"feature {f}: PSI raw {summary['features'][f]['raw']['psi_overall']:.4f}, "
        f"model view {summary['features'][f]['model']['psi_overall']:.4f}")

pd.DataFrame(rows).to_csv(f'{OUT}/p11_psi_by_month.csv', index=False)

# ---------------- figure ----------------
plt.figure(figsize=(7, 4.2))
for m in ['p1', 'p8']:
    bm = summary['score'][m]['by_month']
    ks = sorted(bm)
    plt.plot(ks, [bm[k]['psi'] for k in ks], marker='o', label=f'score {m}')
top = sorted(summary['features'], key=lambda f: -summary['features'][f]['model']['psi_overall'])[:3]
for f in top:
    bm = summary['features'][f]['model']['by_month']
    ks = sorted(bm)
    plt.plot(ks, [bm[k] for k in ks], marker='.', ls='--', label=f'{f} (latest value, as the model sees it)')
plt.axhline(0.10, c='orange', lw=0.8, ls=':'); plt.axhline(0.25, c='red', lw=0.8, ls=':')
plt.xlabel('Month of latest statement (test)'); plt.ylabel('PSI vs train')
plt.title('Population stability: train vs later months')
plt.xticks(rotation=45); plt.legend(fontsize=8); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig(f'{OUT}/fig_psi_by_month.png', dpi=150); plt.close()

summary['elapsed_s'] = round(time.time() - T0)
with open(f'{OUT}/p11_summary.json', 'w') as f:
    json.dump(summary, f, indent=2)
log(f"ALL DONE in {summary['elapsed_s']} s")
