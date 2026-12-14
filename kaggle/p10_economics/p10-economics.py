# Phase 10 -- business layer: from default scores to an approve/decline decision and a profit figure.
# Uses only out-of-fold predictions already produced (no training). Steps:
#  1. Undo the competition's sampling: non-defaulters were kept at 5%, so each one stands for 20 real customers
#     (the official metric uses the same x20 weight). All rates below are on this re-weighted population.
#  2. Cutoff table: decline the riskiest d% of applicants; approval rate, bad rate among approved,
#     share of defaulters caught, good customers wrongly declined (per 100,000 applicants).
#  3. Profit curve under ILLUSTRATIVE unit economics (not company figures): profit G per good approved
#     customer, loss L per approved defaulter. Optimal cutoff, and how it moves with the loss/profit ratio.
#  4. Value of a better model: p1 (first LightGBM) vs p8 (best single model) vs p9 blend, at each model's
#     optimal cutoff and at a fixed approval rate; bootstrap CI for the profit difference p8 - p1.
# Outputs: p10_summary.json, p10_cutoffs.csv, fig_profit_curve.png, fig_capture.png, fig_sensitivity.png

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


# ---------------- assumptions (illustrative; stated in the README) ----------------
NEG_WEIGHT = 20          # competition kept 5% of non-defaulters
G = 200.0                # profit per approved good customer per year (illustrative)
L = 3000.0               # loss per approved defaulter (illustrative)
PER = 100_000            # report counts per 100,000 applicants
RATIOS = [5, 10, 15, 20, 30, 45, 60]   # loss/profit ratios for the sensitivity check
GRID = np.round(np.arange(0, 0.5001, 0.001), 3)   # decline fractions
B = 300                  # bootstrap resamples
BLEND_W = {'lgb': 0.05, 'xgb': 0.1, 'cat': 0.2, 'lgb5': 0.2, 'lgb8': 0.45}   # from p9_summary.json

OOF = {'lgb': 'oof_agg.parquet', 'xgb': 'oof_xgb.parquet', 'cat': 'oof_cat.parquet',
       'lgb5': 'oof_p5.parquet', 'lgb8': 'oof_p8.parquet'}

df = None
for name, fn in OOF.items():
    d = pd.read_parquet(find(fn))[['customer_ID', 'target', 'pd']].rename(columns={'pd': name})
    df = d if df is None else df.merge(d.drop(columns='target'), on='customer_ID', how='inner')
log(f"rows after join: {len(df)}")
assert len(df) > 458_000, "OOF join lost rows"


def rank01(x):
    return pd.Series(x).rank(method='average').values / len(x)


df['blend9'] = sum(w * rank01(df[n].values) for n, w in BLEND_W.items())
MODELS = {'p1 LightGBM (first model)': 'lgb', 'p8 LightGBM (best single)': 'lgb8', 'p9 blend (5 models)': 'blend9'}

y = df['target'].values.astype(int)
w = np.where(y == 0, NEG_WEIGHT, 1).astype(float)
W = w.sum()
pop_default_rate = float((w * y).sum() / W)
log(f"sample default rate {y.mean():.4f}; re-weighted population default rate {pop_default_rate:.4f}")


def curves(score, yy, ww):
    """Cumulative goods/bads declined as the decline fraction grows (riskiest first)."""
    order = np.argsort(-score, kind='mergesort')
    ys, ws = yy[order], ww[order]
    cw = np.cumsum(ws)
    cbad = np.cumsum(ws * ys)
    cgood = cw - cbad
    Wt, bads, goods = cw[-1], cbad[-1], cgood[-1]
    idx = np.searchsorted(cw, GRID * Wt, side='right') - 1
    dec_bad = np.where(idx >= 0, cbad[np.clip(idx, 0, None)], 0.0)
    dec_good = np.where(idx >= 0, cgood[np.clip(idx, 0, None)], 0.0)
    dec_w = np.where(idx >= 0, cw[np.clip(idx, 0, None)], 0.0)
    return dict(Wt=Wt, bads=bads, goods=goods, dec_bad=dec_bad, dec_good=dec_good, dec_w=dec_w)


def profit_per(c, g, l):
    app_good = c['goods'] - c['dec_good']
    app_bad = c['bads'] - c['dec_bad']
    return (g * app_good - l * app_bad) * PER / c['Wt']


def table(c):
    app_w = c['Wt'] - c['dec_w']
    app_bad = c['bads'] - c['dec_bad']
    return pd.DataFrame({
        'decline_rate': c['dec_w'] / c['Wt'],
        'approval_rate': app_w / c['Wt'],
        'bad_rate_approved': np.where(app_w > 0, app_bad / np.maximum(app_w, 1e-9), np.nan),
        'defaulters_caught_share': c['dec_bad'] / c['bads'],
        'good_declined_per_100k': c['dec_good'] * PER / c['Wt'],
        'bad_approved_per_100k': app_bad * PER / c['Wt'],
    })


summary = dict(assumptions=dict(neg_weight=NEG_WEIGHT, profit_per_good=G, loss_per_default=L,
                                loss_profit_ratio=L / G, per=PER, note='illustrative unit economics, not company figures'),
               sample_default_rate=float(y.mean()), population_default_rate=pop_default_rate,
               models={})
C, P, rows = {}, {}, []
for label, col in MODELS.items():
    c = curves(df[col].values, y, w)
    C[label] = c
    p = profit_per(c, G, L)
    P[label] = p
    t = table(c)
    t.insert(0, 'model', label)
    t.insert(1, 'grid', GRID)
    t['profit_per_100k'] = p
    rows.append(t)
    k = int(np.argmax(p))
    best = t.iloc[k].to_dict()
    no_model = float(p[0])
    sens = {}
    for r in RATIOS:
        pr = profit_per(c, G, G * r)
        kr = int(np.argmax(pr))
        sens[str(r)] = dict(best_decline_rate=float(t['decline_rate'].iloc[kr]), profit_per_100k=float(pr[kr]),
                            profit_no_model=float(pr[0]))
    summary['models'][label] = dict(best=best, profit_no_model_per_100k=no_model,
                                    uplift_vs_no_model_per_100k=float(p[k] - no_model), sensitivity=sens)
    log(f"{label}: best decline {best['decline_rate']:.3f}, approve {best['approval_rate']:.3f}, "
        f"bad rate approved {best['bad_rate_approved']:.4f}, caught {best['defaulters_caught_share']:.3f}, "
        f"profit/100k {best['profit_per_100k']:,.0f} (approve-all {no_model:,.0f})")

cut = pd.concat(rows, ignore_index=True)
cut[np.isclose((cut['grid'] * 1000) % 5, 0)].to_csv(f'{OUT}/p10_cutoffs.csv', index=False)

# ---------------- step 4: value of a better model ----------------
A, Bm = 'p1 LightGBM (first model)', 'p8 LightGBM (best single)'
kB = int(np.argmax(P[Bm]))
d_fix = GRID[kB]                                   # p8's optimal decline rate, applied to both models
tA, tB = table(C[A]), table(C[Bm])
fixed = dict(decline_rate=float(d_fix),
             extra_defaulters_caught_per_100k=float((C[Bm]['dec_bad'][kB] - C[A]['dec_bad'][kB]) * PER / C[A]['Wt']),
             fewer_good_declined_per_100k=float(tA['good_declined_per_100k'].iloc[kB] - tB['good_declined_per_100k'].iloc[kB]),
             profit_diff_per_100k=float(P[Bm][kB] - P[A][kB]))
opt_diff = float(P[Bm].max() - P[A].max())
log(f"fixed decline {d_fix:.3f}: p8 catches {fixed['extra_defaulters_caught_per_100k']:.1f} more defaulters/100k, "
    f"profit diff {fixed['profit_diff_per_100k']:,.0f}/100k; diff at each optimum {opt_diff:,.0f}/100k")

rng = np.random.default_rng(7)
n = len(df)
sA, sB = df[MODELS[A]].values, df[MODELS[Bm]].values
diffs_opt, diffs_fix = [], []
for b in range(B):
    ix = rng.integers(0, n, n)
    cA, cB = curves(sA[ix], y[ix], w[ix]), curves(sB[ix], y[ix], w[ix])
    pA, pB = profit_per(cA, G, L), profit_per(cB, G, L)
    diffs_opt.append(pB.max() - pA.max())
    diffs_fix.append(pB[kB] - pA[kB])
    if (b + 1) % 50 == 0:
        log(f"  bootstrap {b + 1}/{B}")
ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
summary['better_model'] = dict(compare=f'{Bm} minus {A}', fixed_cutoff=fixed,
                               profit_diff_at_optima_per_100k=opt_diff,
                               ci95_diff_at_optima=ci(diffs_opt), ci95_diff_fixed_cutoff=ci(diffs_fix),
                               share_bootstrap_positive=float(np.mean(np.array(diffs_opt) > 0)), B=B)
summary['note_blend'] = 'p9 blend weights were tuned on these same OOF predictions, so its numbers are slightly optimistic'

# ---------------- figures ----------------
plt.figure(figsize=(7, 4.2))
for label in MODELS:
    plt.plot(GRID * 100, P[label] / 1e6, label=label)
k = int(np.argmax(P[Bm]))
plt.axvline(GRID[k] * 100, ls='--', c='grey', lw=0.8)
plt.xlim(0, 20)
plt.xlabel('Applicants declined, riskiest first (%)')
plt.ylabel(f'Profit per {PER:,} applicants ($M)')
plt.title(f'Profit vs cutoff (illustrative: +USD {G:.0f} per good, -USD {L:,.0f} per default)')
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig(f'{OUT}/fig_profit_curve.png', dpi=150); plt.close()

plt.figure(figsize=(7, 4.2))
for label in MODELS:
    t = table(C[label])
    plt.plot(t['decline_rate'] * 100, t['defaulters_caught_share'] * 100, label=label)
plt.plot([0, 50], [0, 50], ls=':', c='grey', label='random')
plt.xlabel('Applicants declined (%)'); plt.ylabel('Defaulters caught (%)')
plt.title('Share of defaulters caught vs share declined')
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig(f'{OUT}/fig_capture.png', dpi=150); plt.close()

plt.figure(figsize=(7, 4.2))
for label in MODELS:
    s = summary['models'][label]['sensitivity']
    plt.plot(RATIOS, [s[str(r)]['best_decline_rate'] * 100 for r in RATIOS], marker='o', label=label)
plt.xlabel('Loss per default / profit per good customer'); plt.ylabel('Profit-maximising decline rate (%)')
plt.title('How the best cutoff moves with the unit economics')
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig(f'{OUT}/fig_sensitivity.png', dpi=150); plt.close()

summary['elapsed_s'] = round(time.time() - T0)
with open(f'{OUT}/p10_summary.json', 'w') as f:
    json.dump(summary, f, indent=2, default=float)
log(f"ALL DONE in {summary['elapsed_s']} s")
