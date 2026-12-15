# Phase 13 -- calibration: can the predicted PD be read as a probability of default?
# The cutoff in p10 only needs the ranking. Pricing, provisions and expected loss need the PD itself.
#  1. On the training sample (as the models were trained): reliability by decile, Brier score, ECE.
#  2. On the re-weighted population (non-defaulters x20): the raw PD is far too high, because the model
#     learned the sample's 25.9% default rate, not the population's 1.72%.
#  3. Prior-shift correction, odds / 20 (src/cdd/calibration.py), with no refitting: reliability, Brier, ECE again.
# Uses out-of-fold predictions only (no training). Outputs: p13_summary.json, p13_reliability.csv,
# fig_calibration.png

import os, sys, json, time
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
NEED = {'__init__.py', 'metric.py', 'business.py', 'stability.py', 'calibration.py'}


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
from cdd import calibration as cal   # noqa: E402
from cdd.business import sample_weights   # noqa: E402


def find(name):
    return FILES[name][0]


MODELS = {'p1': 'oof_agg.parquet', 'p8': 'oof_p8.parquet'}
summary, rows, curves_p8 = dict(neg_weight=20, bins=10), [], {}
for m, oof_fn in MODELS.items():
    o = pd.read_parquet(find(oof_fn))
    y, p = o['target'].values.astype(int), o['pd'].values
    w = sample_weights(y)
    q = cal.to_population_pd(p)
    views = {'sample, raw PD': (p, None), 'population, raw PD': (p, w), 'population, prior-shifted PD': (q, w)}
    res = dict(sample_default_rate=float(y.mean()), population_default_rate=float((w * y).sum() / w.sum()),
               mean_pd_population_raw=float((w * p).sum() / w.sum()), mean_pd_population_shifted=float((w * q).sum() / w.sum()))
    for view, (pp, ww) in views.items():
        r = cal.reliability(pp, y, ww)
        res[view] = dict(brier=cal.brier(pp, y, ww), ece=cal.ece(pp, y, ww),
                         max_bin_gap=float(np.max(np.abs(r['mean_predicted'] - r['observed_rate']))))
        for b, row in r.iterrows():
            rows.append(dict(model=m, view=view, bin=int(b), **{k: float(v) for k, v in row.items()}))
        if m == 'p8' and ww is not None:
            curves_p8[view] = cal.reliability(pp, y, ww, nbins=20)
        log(f"{m} {view}: Brier {res[view]['brier']:.5f}, ECE {res[view]['ece']:.5f}, worst bin gap {res[view]['max_bin_gap']:.4f}")
    summary[m] = res
pd.DataFrame(rows).to_csv(f'{OUT}/p13_reliability.csv', index=False)

# ---------------- figure: p8 on the population, before and after the prior shift ----------------
fig, ax = plt.subplots(figsize=(6.2, 5.2))
lims = [3e-4, 1.0]
ax.plot(lims, lims, ls='--', lw=1, c='#8c8c8c', label='perfect calibration')
for (view, r), colour, label in zip(curves_p8.items(), ['#257de0', '#f47230'],
                                    ['raw PD (learned on the 25.9% sample)', 'after prior shift (odds / 20)']):
    ax.plot(r['mean_predicted'], r['observed_rate'], marker='o', ms=5, lw=2, c=colour, label=label)
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlim(*lims); ax.set_ylim(*lims)
ax.set_xlabel('Mean predicted PD (20 equal-weight bins)', color='#3d3d3d')
ax.set_ylabel('Observed default rate (re-weighted population)', color='#3d3d3d')
ax.set_title('p8 calibration on the real population', fontsize=11, color='#1f1f1f')
ax.grid(alpha=0.25, which='both'); ax.set_axisbelow(True)
for s in ['top', 'right']:
    ax.spines[s].set_visible(False)
ax.legend(fontsize=8, frameon=False, loc='upper left')
plt.tight_layout()
plt.savefig(f'{OUT}/fig_calibration.png', dpi=150)
plt.close()

summary['elapsed_s'] = round(time.time() - T0)
with open(f'{OUT}/p13_summary.json', 'w') as fh:
    json.dump(summary, fh, indent=2)
log(f"ALL DONE in {summary['elapsed_s']} s")
