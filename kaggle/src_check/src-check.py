# Check -- src/cdd reproduces p10 and p11 exactly.
# Recomputes every number in p10_summary.json (business layer, bootstrap included) and p11_summary.json
# (score and characteristic PSI) with the functions in src/cdd, then compares them with the summaries
# the original kernels wrote. Passes only if every value matches (relative tolerance 1e-9).
# src/cdd is attached as a private Kaggle dataset (cdd-src), uploaded from this repository.
# Outputs: src_check.json

import os, sys, json, time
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
NEED = {'__init__.py', 'metric.py', 'business.py', 'stability.py'}


def load_cdd():
    """Copy src/cdd from the cdd-src dataset (a folder, flat files or a zip) to /tmp/cddpkg/cdd."""
    import shutil, zipfile
    print("cdd-src files:", sorted(p for ps in FILES.values() for p in ps if 'cdd-src' in p), flush=True)
    homes = [os.path.dirname(p) for p in FILES.get('metric.py', [])]
    homes = [h for h in homes if NEED <= set(os.listdir(h))]
    if not homes and 'cdd.zip' in FILES:
        with zipfile.ZipFile(FILES['cdd.zip'][0]) as z:
            z.extractall('/tmp/cddzip')
        homes = [r for r, _, fs in os.walk('/tmp/cddzip') if NEED <= set(fs)]
    assert homes, "cdd-src dataset not attached or incomplete"
    dest = '/tmp/cddpkg/cdd'
    os.makedirs(dest, exist_ok=True)
    for fn in os.listdir(homes[0]):
        if fn.endswith('.py'):
            shutil.copy(os.path.join(homes[0], fn), dest)
    sys.path.insert(0, '/tmp/cddpkg')
    return homes[0]


SRC = load_cdd()
from cdd import business as bz, stability as st   # noqa: E402

log(f"cdd loaded from {SRC}")


def find(name):
    return FILES[name][0]


# ================= p10 through cdd =================
OOF = {'lgb': 'oof_agg.parquet', 'xgb': 'oof_xgb.parquet', 'cat': 'oof_cat.parquet',
       'lgb5': 'oof_p5.parquet', 'lgb8': 'oof_p8.parquet'}
BLEND_W = {'lgb': 0.05, 'xgb': 0.1, 'cat': 0.2, 'lgb5': 0.2, 'lgb8': 0.45}
RATIOS = [5, 10, 15, 20, 30, 45, 60]
B = 300
G, L, PER, GRID = bz.G, bz.L, bz.PER, bz.GRID

df = None
for name, fn in OOF.items():
    d = pd.read_parquet(find(fn))[['customer_ID', 'target', 'pd']].rename(columns={'pd': name})
    df = d if df is None else df.merge(d.drop(columns='target'), on='customer_ID', how='inner')
df['blend9'] = sum(w * bz.rank01(df[n].values) for n, w in BLEND_W.items())
MODELS = {'p1 LightGBM (first model)': 'lgb', 'p8 LightGBM (best single)': 'lgb8', 'p9 blend (5 models)': 'blend9'}
y = df['target'].values.astype(int)
w = bz.sample_weights(y)
W = w.sum()

s10 = dict(assumptions=dict(neg_weight=bz.NEG_WEIGHT, profit_per_good=G, loss_per_default=L,
                            loss_profit_ratio=L / G, per=PER, note='illustrative unit economics, not company figures'),
           sample_default_rate=float(y.mean()), population_default_rate=float((w * y).sum() / W), models={})
C, P = {}, {}
for label, col in MODELS.items():
    c = bz.curves(df[col].values, y, w)
    p = bz.profit_per(c, G, L)
    C[label], P[label] = c, p
    t = bz.table(c)
    t.insert(0, 'model', label)
    t.insert(1, 'grid', GRID)
    t['profit_per_100k'] = p
    k = int(np.argmax(p))
    sens = {}
    for r in RATIOS:
        pr = bz.profit_per(c, G, G * r)
        kr = int(np.argmax(pr))
        sens[str(r)] = dict(best_decline_rate=float(t['decline_rate'].iloc[kr]), profit_per_100k=float(pr[kr]),
                            profit_no_model=float(pr[0]))
    s10['models'][label] = dict(best=t.iloc[k].to_dict(), profit_no_model_per_100k=float(p[0]),
                                uplift_vs_no_model_per_100k=float(p[k] - p[0]), sensitivity=sens)
A, Bm = 'p1 LightGBM (first model)', 'p8 LightGBM (best single)'
kB = int(np.argmax(P[Bm]))
tA, tB = bz.table(C[A]), bz.table(C[Bm])
fixed = dict(decline_rate=float(GRID[kB]),
             extra_defaulters_caught_per_100k=float((C[Bm]['dec_bad'][kB] - C[A]['dec_bad'][kB]) * PER / C[A]['Wt']),
             fewer_good_declined_per_100k=float(tA['good_declined_per_100k'].iloc[kB] - tB['good_declined_per_100k'].iloc[kB]),
             profit_diff_per_100k=float(P[Bm][kB] - P[A][kB]))
rng = np.random.default_rng(7)
n = len(df)
sA, sB = df[MODELS[A]].values, df[MODELS[Bm]].values
diffs_opt, diffs_fix = [], []
for b in range(B):
    ix = rng.integers(0, n, n)
    pA = bz.profit_per(bz.curves(sA[ix], y[ix], w[ix]), G, L)
    pB = bz.profit_per(bz.curves(sB[ix], y[ix], w[ix]), G, L)
    diffs_opt.append(pB.max() - pA.max())
    diffs_fix.append(pB[kB] - pA[kB])
ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]   # noqa: E731
s10['better_model'] = dict(compare=f'{Bm} minus {A}', fixed_cutoff=fixed,
                           profit_diff_at_optima_per_100k=float(P[Bm].max() - P[A].max()),
                           ci95_diff_at_optima=ci(diffs_opt), ci95_diff_fixed_cutoff=ci(diffs_fix),
                           share_bootstrap_positive=float(np.mean(np.array(diffs_opt) > 0)), B=B)
s10['note_blend'] = 'p9 blend weights were tuned on these same OOF predictions, so its numbers are slightly optimistic'
log("p10 recomputed")

# ================= p11 through cdd =================
FEATS = ['P_2', 'D_44', 'B_9', 'D_48', 'B_1', 'D_39', 'R_1', 'S_3', 'B_2', 'D_42']
tr = pd.read_parquet(find('oof_agg.parquet'))[['customer_ID', 'pd', 'last_statement']].rename(columns={'pd': 'p1'})
tr = tr.merge(pd.read_parquet(find('oof_p8.parquet'))[['customer_ID', 'pd']].rename(columns={'pd': 'p8'}), on='customer_ID')
te = pd.read_parquet(find('test_pred_agg.parquet'))[['customer_ID', 'pd', 'last_statement']].rename(columns={'pd': 'p1'})
te = te.merge(pd.read_parquet(find('test_p8.parquet'))[['customer_ID', 'pd']].rename(columns={'pd': 'p8'}), on='customer_ID')
tr['month'], te['month'] = st.month_of(tr['last_statement']), st.month_of(te['last_statement'])
s11 = dict(bins=st.NBINS, rule='PSI < 0.10 stable, 0.10-0.25 watch, > 0.25 act', score={}, features={})
for m in ['p1', 'p8']:
    ed = st.edges_of(tr[m].values)
    by_month = {}
    for mo, g in te.groupby('month'):
        if len(g) < 1000:
            continue
        by_month[mo] = dict(n=int(len(g)), psi=st.psi(tr[m].values, g[m].values, ed), mean_pd=float(g[m].mean()))
    s11['score'][m] = dict(train_mean_pd=float(tr[m].mean()), test_mean_pd=float(te[m].mean()),
                           psi_overall=st.psi(tr[m].values, te[m].values, ed), by_month=by_month)


def latest(name):
    d = pd.read_parquet(find(name), columns=['customer_ID', 'S_2'] + FEATS)
    d['S_2'] = pd.to_datetime(d['S_2'])
    d = d.sort_values(['customer_ID', 'S_2'], kind='stable').groupby('customer_ID', sort=False).tail(1)
    d['month'] = st.month_of(d['S_2'])
    return d


ftr, fte = latest('train.parquet'), latest('test.parquet')
VIEWS = {'raw': lambda x: x, 'model': st.denoise}
for f in FEATS:
    s11['features'][f] = dict(missing_train=float(ftr[f].isna().mean()), missing_test=float(fte[f].isna().mean()))
    for view, tf in VIEWS.items():
        a = tf(ftr[f].astype('float64').values)
        b = tf(fte[f].astype('float64').values)
        ed = st.edges_of(a[~np.isnan(a)])
        by_month = {}
        for mo, g in fte.groupby('month'):
            if len(g) < 1000:
                continue
            by_month[mo] = st.with_nan(a, tf(g[f].astype('float64').values), ed)
        s11['features'][f][view] = dict(psi_overall=st.with_nan(a, b, ed), by_month=by_month)
log("p11 recomputed")

# ================= compare =================
mismatches, checked = [], [0]


def compare(old, new, path):
    if isinstance(old, dict):
        old = {k: v for k, v in old.items() if k != 'elapsed_s'}
        if set(old) != set(new):
            mismatches.append(f"{path}: keys {sorted(set(old) ^ set(new))}")
        for k in set(old) & set(new):
            compare(old[k], new[k], f"{path}.{k}")
    elif isinstance(old, list):
        if len(old) != len(new):
            mismatches.append(f"{path}: length {len(old)} vs {len(new)}")
        for i, (a, b) in enumerate(zip(old, new)):
            compare(a, b, f"{path}[{i}]")
    elif isinstance(old, str):
        checked[0] += 1
        if old != new:
            mismatches.append(f"{path}: {old!r} vs {new!r}")
    else:
        checked[0] += 1
        a, b = float(old), float(new)
        both_nan = np.isnan(a) and np.isnan(b)
        if not both_nan and not np.isclose(a, b, rtol=1e-9, atol=1e-12):
            mismatches.append(f"{path}: {a!r} vs {b!r}")


rec10 = json.load(open(find('p10_summary.json')))
rec11 = json.load(open(find('p11_summary.json')))
# round-trip the new summaries through JSON so types match what the original kernels wrote
compare(rec10, json.loads(json.dumps(s10, default=float)), 'p10')
compare(rec11, json.loads(json.dumps(s11)), 'p11')
result = dict(values_checked=checked[0], mismatches=mismatches, passed=not mismatches,
              p8_best_decline=s10['models'][Bm]['best']['decline_rate'],
              p8_profit_per_100k=s10['models'][Bm]['best']['profit_per_100k'],
              p8_score_psi_overall=s11['score']['p8']['psi_overall'], elapsed_s=round(time.time() - T0))
with open(f'{OUT}/src_check.json', 'w') as fh:
    json.dump(result, fh, indent=2)
for line in mismatches[:50]:
    log(f"MISMATCH {line}")
log(f"checked {checked[0]} values, {len(mismatches)} mismatches -> {'PASS' if not mismatches else 'FAIL'}")
assert not mismatches, "src/cdd does not reproduce the recorded results"
