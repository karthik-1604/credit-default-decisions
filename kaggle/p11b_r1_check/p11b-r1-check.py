# p11b -- diagnose the R_1 PSI of 9.68 in p11 (expected: a binning or encoding artifact, not real drift).
import os, json
import numpy as np, pandas as pd
FILES = {}
for root, _, files in os.walk('/kaggle/input'):
    for fn in files:
        FILES.setdefault(fn, []).append(os.path.join(root, fn))
find = lambda n: FILES[n][0]
out = {}
for split in ['train', 'test']:
    d = pd.read_parquet(find(f'{split}.parquet'), columns=['customer_ID', 'S_2', 'R_1'])
    d['S_2'] = pd.to_datetime(d['S_2'])
    last = d.sort_values(['customer_ID', 'S_2'], kind='stable').groupby('customer_ID', sort=False).tail(1)
    v = last['R_1']
    out[split] = dict(dtype=str(v.dtype), n=int(len(v)), nunique=int(v.nunique()),
                      quantiles={str(q): float(np.nanquantile(v.astype('float64'), q)) for q in np.linspace(0, 1, 11).round(1)},
                      top_values={str(k): int(c) for k, c in v.value_counts(dropna=False).head(12).items()},
                      all_rows_dtype=str(d['R_1'].dtype), all_rows_min=float(d['R_1'].min()), all_rows_max=float(d['R_1'].max()))
    print(split, json.dumps(out[split], indent=1), flush=True)
json.dump(out, open('/kaggle/working/p11b_r1.json', 'w'), indent=2)
