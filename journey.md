# Build log

**2026-12-12**
- Picked the 2022 Kaggle credit card default competition. It has enough data (5.5M statements) to make the
  modelling real, plus a metric that rewards ranking risky customers first.
- p1, baseline LightGBM: latest statement only gives 0.7881; 13 month summaries give 0.7915.
  - Late submission: 0.80280 private.
- p2: built a shared feature table (1,815 features) for the other model types.

**2026-12-13**
- p3: XGBoost and CatBoost on GPU (0.7946, 0.7938).
- p4: rank blend with weights searched on out of fold predictions: 0.7968, private 0.80541.
- p5: reimplemented the 1st place feature recipe from its write up. Same LightGBM settings, so the gain is the features.
  - 0.7935, private 0.80505.
- p6: blend with p5: private 0.80634.
- p7 started: a statement level model, to give each customer a risk score per past statement.

**2026-12-14**
- p7 done: the latest statement alone scores 0.7894.
- p8: p5 plus the statement risk history: 0.7959, private 0.80671. A single model now beats the earlier blend.
- p9: five model blend: 0.7986, private 0.80743.
- p10, business layer:
  - re-weighted to the true 1.72% default rate;
  - the best cutoff declines 6.4% and adds about 21% profit under illustrative economics;
  - the better model adds $34K per 100k applicants (bootstrap CI above zero).
- p11, stability: scores are stable (PSI 0.03 after 19 months) and D_42 is the input to watch.
- p11b: R_1's PSI of 9.68 turned out to be a train/test preprocessing mismatch in the parquet copy, not drift.
  The denoising step already neutralises it.

**2026-12-15**
- Moved the metric, business layer and PSI into `src/cdd` with unit tests on GitHub Actions. A Kaggle check
  recomputed all 217 values in the p10 and p11 summaries with it: every one matches.
- p12, reason codes on p8: the stacked statement risk score is the top reason for 99.9% of declines. The most
  accurate model gives the least useful reasons.
- p12b, the same on p5 (no stacked score): P_2 (payment) leads for 93% of declines and the other reasons spread
  over risk, delinquency and balance variables. Cost: 0.0017 private leaderboard score.
- p13, calibration: PDs are calibrated on the sample but far too high for the real population. Dividing the odds
  by 20 brings every bin onto the diagonal with no refitting.
