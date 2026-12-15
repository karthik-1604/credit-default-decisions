# Phase 12b -- the same reason codes as p12, on the p5 model (p8 without the stacked statement-risk series).
# p12 found that for 99.9% of p8 declines the top reason is the stacked p7 score ("statement risk history"),
# which tells an applicant nothing. p5 uses only features built from the customer's own statements, so its
# reasons name real variables. Everything else is unchanged from p12; the original p12 header follows.
#
# A lender that declines someone has to say why. This phase explains the p5 decisions on the test customers,
# who stand in for new applicants:
#  1. Cutoff: the p5 profit-maximising decline rate (the p10 method on p5's out-of-fold scores),
#     turned into a PD threshold on the out-of-fold scores. Test customers at or above it are "declined".
#  2. Features: the p5 features are rebuilt (same code as p5) for a random sample of declined and approved
#     test customers. Month-ranks need the whole test split, so the full test file is loaded first.
#     Check: the 5 saved p5 fold models must reproduce the recorded test PD of every sampled customer.
#  3. SHAP: LightGBM's exact TreeSHAP (pred_contrib), averaged over the 5 fold models, in log-odds.
#     Contributions are summed over all features derived from one raw variable (P_2_raw_mean, P_2_diff_last,
#     ... -> P_2), so a reason names a variable, not one of 7,289 engineered columns.
#  4. Reason codes: the 3 variables that pushed each declined applicant's score up the most.
# Variable groups follow the competition's data description (D delinquency, S spend, P payment, B balance,
# R risk); the variables themselves are anonymised, so a reason reads "P_2 (payment)", not a plain sentence.
# Outputs: p12_summary.json, p12_reason_codes.csv (sample), p12_variable_reasons.csv, fig_reason_codes.png (p5)

import os, sys, json, time, gc
import numpy as np
import pandas as pd
import lightgbm as lgb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

T0 = time.time()
OUT = '/kaggle/working'
N_DECLINED, N_APPROVED, SEED = 5000, 5000, 7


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
from cdd import business as bz   # noqa: E402


def find(name):
    return FILES[name][0]


# ------------------------------------------------------------------ feature code, unchanged from p5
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


# ------------------------------------------------------------------ 1. cutoff -> PD threshold
oof = pd.read_parquet(find('oof_p5.parquet'))
y = oof['target'].values.astype(int)
score = oof['pd'].values
w = bz.sample_weights(y)
c = bz.curves(score, y, w)
k = int(np.argmax(bz.profit_per(c)))
order = np.argsort(-score, kind='mergesort')
cw = np.cumsum(w[order])
last_declined = int(np.searchsorted(cw, bz.GRID[k] * c['Wt'], side='right') - 1)
threshold = float(score[order][last_declined])
log(f"p5 best decline rate {c['dec_w'][k] / c['Wt']:.4f} (grid {bz.GRID[k]}); PD threshold {threshold:.4f}")

test_pd = pd.read_parquet(find('test_p5.parquet')).set_index('customer_ID')['pd']
declined = test_pd.index[test_pd.values >= threshold]
approved = test_pd.index[test_pd.values < threshold]
log(f"test: {len(declined)} at or above the threshold ({len(declined) / len(test_pd):.3f} unweighted), "
    f"{len(approved)} below")
rng = np.random.default_rng(SEED)
pick_d = rng.choice(declined.values, size=min(N_DECLINED, len(declined)), replace=False)
pick_a = rng.choice(approved.values, size=min(N_APPROVED, len(approved)), replace=False)
chosen = np.union1d(pick_d, pick_a)

# ------------------------------------------------------------------ 2. rebuild p5 features for the sample
lev_src = pd.read_parquet(find('train.parquet'), columns=CAT)   # one-hot levels come from train, as in p5
levels = {}
for col in CAT:
    v = lev_src[col].values
    u = [x.item() if hasattr(x, 'item') else x for x in np.unique(v[~pd.isna(v)])]
    levels[col] = u + (['nan'] if pd.isna(v).any() else [])
del lev_src
gc.collect()
log(f"one-hot levels: { {col: len(v) for col, v in levels.items()} }")

df, M, num, starts = load_raw('test.parquet')
mask = np.isin(df['customer_ID'].values, chosen)
F = chunk_features(df[mask], M[mask], num, levels)
del df, M
gc.collect()
names = list(F.columns)
X = F.values.astype(np.float32)
log(f"sample features: {X.shape}")

models = [lgb.Booster(model_file=find(f'model_p5_f{f}.txt')) for f in range(5)]
assert all(m.num_feature() == len(names) for m in models), "feature count differs from the p5 models"
pred = np.mean([m.predict(X) for m in models], axis=0)
recorded = test_pd.reindex(F.index).values
max_diff = float(np.max(np.abs(pred - recorded)))
log(f"reproduced test PD for {len(pred)} customers: max abs diff {max_diff:.2e}")
assert max_diff < 1e-5, "rebuilt features do not reproduce the recorded p5 predictions"

# ------------------------------------------------------------------ 3. SHAP (TreeSHAP), grouped by raw variable
contrib = np.zeros((len(X), len(names) + 1))
for m in models:
    cm = m.predict(X, pred_contrib=True)
    raw_score = m.predict(X, raw_score=True)
    assert np.allclose(cm.sum(axis=1), raw_score, atol=1e-6), "SHAP values do not add up to the raw score"
    contrib += cm / len(models)
log("SHAP values computed and additive")


def base_variable(name):
    if name in SERIES:
        return 'statement risk history'
    if name == 'n_statements':
        return 'number of statements'
    if '=' in name:
        return name.split('=')[0]
    return '_'.join(name.split('_')[:2])


GROUPS = {'P': 'payment', 'D': 'delinquency', 'B': 'balance', 'S': 'spend', 'R': 'risk'}


def group_of(var):
    if var == 'statement risk history':
        return 'statement history'
    return GROUPS.get(var.split('_')[0], 'other')


bases = np.array([base_variable(n) for n in names])
variables = sorted(set(bases))
V = pd.DataFrame({v: contrib[:, :-1][:, bases == v].sum(axis=1) for v in variables}, index=F.index)

# ------------------------------------------------------------------ 4. reason codes for the declined sample
D = V.loc[np.isin(V.index, pick_d)]
top = np.argsort(-D.values, axis=1)[:, :3]
latest_col = {v: f'{v}_raw_last' for v in variables if f'{v}_raw_last' in F.columns}
if 's0' in F.columns:
    latest_col['statement risk history'] = 's0'
latest_col['number of statements'] = 'n_statements'
approved_median = {v: float(np.nanmedian(F.loc[np.isin(F.index, pick_a), col].values)) for v, col in latest_col.items()}

rows = []
for i, cust in enumerate(D.index):
    row = contrib[F.index.get_loc(cust)]
    r = dict(customer_ID=cust, pd=float(test_pd[cust]), log_odds_above_average=float(row[:-1].sum()))
    for j in range(3):
        v = D.columns[top[i, j]]
        val = D.iat[i, top[i, j]]
        r[f'reason{j + 1}'] = v if val > 0 else ''
        r[f'group{j + 1}'] = group_of(v) if val > 0 else ''
        r[f'contribution{j + 1}'] = float(val)
        col = latest_col.get(v)
        r[f'latest_value{j + 1}'] = float(F.at[cust, col]) if col else np.nan
        r[f'approved_median{j + 1}'] = approved_median.get(v, np.nan)
    rows.append(r)
R = pd.DataFrame(rows)
R.to_csv(f'{OUT}/p12_reason_codes.csv', index=False)

pos = D.clip(lower=0)
in_top3 = pd.Series(0.0, index=variables)
for j in range(3):
    in_top3 = in_top3.add(R[f'reason{j + 1}'].value_counts().reindex(variables).fillna(0), fill_value=0)
var_table = pd.DataFrame({
    'group': [group_of(v) for v in variables],
    'share_reason1': R['reason1'].value_counts().reindex(variables).fillna(0).values / len(R),
    'share_in_top3': in_top3.reindex(variables).values / len(R),
    'mean_contribution_declined': D.mean().reindex(variables).values,
    'mean_contribution_approved': V.loc[np.isin(V.index, pick_a)].mean().reindex(variables).values,
    'median_latest_declined': [float(np.nanmedian(F.loc[np.isin(F.index, pick_d), latest_col[v]].values))
                               if v in latest_col else np.nan for v in variables],
    'median_latest_approved': [approved_median.get(v, np.nan) for v in variables],
}, index=pd.Index(variables, name='variable')).sort_values('share_in_top3', ascending=False)
var_table.to_csv(f'{OUT}/p12_variable_reasons.csv')
group_reason1 = R['group1'].value_counts(normalize=True).to_dict()
top3_share = float((np.sort(pos.values, axis=1)[:, ::-1][:, :3].sum(axis=1) / np.maximum(pos.values.sum(axis=1), 1e-12)).mean())
log(f"top reasons (share of declined with the variable in its top 3):\n{var_table.head(12)[['group', 'share_in_top3', 'share_reason1']]}")
log(f"reason 1 by group {group_reason1}; top 3 reasons carry {top3_share:.3f} of the upward push on average")

# ------------------------------------------------------------------ figure
COLOURS = {'payment': '#257de0', 'delinquency': '#f47230', 'balance': '#00b894', 'spend': '#f2a600',
           'risk': '#ee7fac', 'statement history': '#008a17', 'other': '#8c8c8c'}   # validated default palette, fixed order
show = var_table.head(12).iloc[::-1]
fig, ax = plt.subplots(figsize=(7.5, 4.8))
ax.barh(range(len(show)), show['share_in_top3'] * 100, height=0.72,
        color=[COLOURS[g] for g in show['group']], edgecolor='white', linewidth=2)
for i, v in enumerate(show['share_in_top3'] * 100):
    ax.text(v + 0.8, i, f'{v:.0f}%', va='center', fontsize=9, color='#3d3d3d')
ax.set_yticks(range(len(show)))
ax.set_yticklabels(show.index, fontsize=9, color='#3d3d3d')
ax.set_xlabel('Declined applicants with this variable among their 3 reasons (%)', color='#3d3d3d')
ax.set_title('Why applicants are declined: top reason variables (p5 model, SHAP)', fontsize=11, color='#1f1f1f')
ax.grid(axis='x', alpha=0.25)
ax.set_axisbelow(True)
for s in ['top', 'right']:
    ax.spines[s].set_visible(False)
used = [g for g in COLOURS if g in set(show['group'])]
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=COLOURS[g]) for g in used], labels=used,
          loc='lower right', fontsize=8, frameon=False, title='variable group', title_fontsize=8)
ax.set_xlim(0, max(show['share_in_top3'] * 100) * 1.15)
plt.tight_layout()
plt.savefig(f'{OUT}/fig_reason_codes.png', dpi=150)
plt.close()

summary = dict(
    threshold_pd=threshold, best_decline_rate_reweighted=float(c['dec_w'][k] / c['Wt']),
    test_customers=int(len(test_pd)), test_at_or_above_threshold=int(len(declined)),
    test_share_at_or_above_threshold_unweighted=float(len(declined) / len(test_pd)),
    sample_declined=int(len(pick_d)), sample_approved=int(len(pick_a)), n_features=len(names),
    n_variables=len(variables), reproduce_max_abs_diff=max_diff,
    top3_share_of_upward_push=top3_share, reason1_by_group=group_reason1,
    top_variables=var_table.head(15).reset_index().to_dict(orient='records'),
    note='SHAP in log-odds, averaged over the 5 p5 fold models; variables are anonymised in the source data',
    elapsed_s=round(time.time() - T0))
with open(f'{OUT}/p12_summary.json', 'w') as fh:
    json.dump(summary, fh, indent=2, default=float)
log(f"ALL DONE in {summary['elapsed_s']} s")
