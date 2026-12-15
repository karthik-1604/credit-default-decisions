# Credit default decisions: from a default model to an approve/decline policy

A credit card default model built step by step on 5.5 million monthly statements from 458,913 customers, then
turned into a business decision: which applicants to decline, what that is worth, and whether the model stays
stable over time.

Data: the public Kaggle competition [American Express Default Prediction (2022)](https://www.kaggle.com/competitions/amex-default-prediction).
The data is not included in this repository. All runs were Kaggle kernels; every script here is the exact
script that produced the numbers below.

## Results at a glance

| Step | What changed | Out of fold score | Private leaderboard |
|---|---|---|---|
| p1 | LightGBM on 13 month summary features (919) | 0.7915 | 0.80280 |
| p4 | Rank blend of LightGBM + XGBoost + CatBoost | 0.7968 | 0.80541 |
| p5 | Richer features (~7,300) from the 1st place write up, same LightGBM settings | 0.7935 | 0.80505 |
| p6 | Blend of p4 models + p5 | 0.7975 | 0.80634 |
| p8 | p5 + a statement level risk history (stacked from p7) | 0.7959 | 0.80671 |
| **p9** | **Rank blend of 5 models** | **0.7986** | **0.80743** |

Scores use the competition metric (mean of normalised Gini and the share of defaulters caught in the riskiest 4%).
Leaderboard numbers are **late submissions** made after the competition closed, so they are not a ranking.
For reference, the winning private score was 0.80977.

**Business layer** (illustrative unit economics, not real company figures: +$200 per approved good customer,
−$3,000 per approved defaulter), using the p8 model, per 100,000 applicants:

- The training data keeps only 5% of non-defaulters. After re-weighting, the **real default rate is 1.72%, not 25.9%**.
- **Best cutoff: decline the riskiest 6.4%.** This catches 77.8% of defaulters and cuts the default rate among
  approved customers from 1.72% to 0.41%.
- **Profit** is $17.50M, against $14.51M for approving everyone (**+$2.99M, +21%**).
- **A better model is worth real money, but less than having a model at all.** p8 vs p1 adds **$34.2K**,
  95% bootstrap CI [$23.1K, $45.8K], positive in 300 of 300 resamples.
- **The best cutoff is a business choice.** It moves from 2.5% to 14.4% declined as the loss/profit ratio goes
  from 5 to 60.

![Profit vs cutoff](results/p10/fig_profit_curve.png)

**Stability.** Training customers' latest statements are from March 2018; test customers' are from April 2019
and October 2019.

- **Score PSI** for p8 is 0.003 and 0.034 (stable). The better model drifts less than p1 (0.074).
- **D_42 is the one input to watch:** PSI 0.17 in October 2019, and it is 87% to 90% missing.
- **One input, R_1, showed a PSI of 9.68. It was not drift.**
  - In the parquet copy of the data, R_1 still carries the competition's anonymising noise (values 0 to 0.01)
    in train but was cleaned to exact values in test.
  - The denoising step used from p5 on (floor(x*100)/100) maps both to the same values; after it, R_1's PSI is 0.0002.
  - A huge PSI that is identical across months points to a data pipeline problem, not a population change.

![PSI by month](results/p11/fig_psi_by_month.png)

**Reason codes for declined applicants.** A lender has to tell a declined applicant why. SHAP values (LightGBM's
exact TreeSHAP, averaged over the 5 fold models) were summed per raw variable for 5,000 declined test customers.

- **The best model cannot give useful reasons.** In p8, the top reason for 99.9% of declines is the stacked
  statement risk score from p7. It adds +4.07 log-odds on average; the strongest raw variable adds +0.17.
  "Another model scored you high" explains nothing to an applicant.
- **p5, the same model without the stacked score, can.** P_2 (payment) is the first reason for 93% of declines
  (median latest value 0.31 for declined against 0.78 for approved). R_1, D_39, B_4 and B_3 each appear in about
  a quarter of the top three reasons.
- **The trade-off is explicit:** p5 gives up 0.0017 of private leaderboard score (0.80505 against 0.80671) for
  reasons that name the customer's own data. Both decline about the same share (6.5% and 6.4%).
- In both runs the rebuilt features reproduce the recorded predictions exactly, and the SHAP values add up to the
  model's raw score for every customer.
- The variables are anonymised in the source data, so a reason reads "P_2 (payment)", not a sentence.

![Reason codes, p5](results/p12b/fig_reason_codes.png)

**Calibration.** The cutoff only needs the ranking, but expected loss and pricing need the PD itself.

- On the training sample the PDs are well calibrated (p8: ECE 0.002).
- On the real population they overstate risk badly (ECE 0.083; in the riskiest bins by up to 51 points),
  because the model learned the sample's 25.9% default rate.
- **Dividing the odds by 20 (the sampling ratio) fixes it with no refitting:** ECE 0.0004, mean PD 1.74% against
  the observed 1.72%, every bin on the diagonal.

![Calibration](results/p13/fig_calibration.png)

## What each step does and why

- **p1 `kaggle/p1_baseline`.** Two LightGBM models with 5 customer level folds (seed 42, used in every step):
  - latest statement only (188 features, 0.7881);
  - 13 month summaries (919 features, 0.7915).
  History helps, but the latest month carries most of the signal.
- **p2 `kaggle/p2_features`.** A shared feature table (1,815 features: summaries, month on month changes,
  last minus mean, last 3 months).
- **p3 `kaggle/p3_gbdt_gpu`.** XGBoost and CatBoost on GPU (0.7946, 0.7938). Different algorithms make different
  errors, which a blend can use.
- **p4 `kaggle/p4_blend`.** Rank blend with weights searched on out of fold predictions. The metric only depends
  on order, so ranks put every model on the same scale.
- **p5 `kaggle/p5_winner_feats`.** Ideas from the 1st place write up, reimplemented from its description (their
  code has no licence, so none is copied):
  - denoising;
  - rank within a customer's history and within a month;
  - last 3 and last 6 statement windows;
  - one hot categories.
  LightGBM settings stay the same as p1, so the change is attributable to the features.
- **p7 `kaggle/p7_series_oof`.** A statement level model: one row per statement, labelled with the customer's
  outcome, predicted out of fold with the same customer folds. This gives every customer a risk score for each
  past statement. The latest statement alone scores 0.7894.
- **p8 `kaggle/p8_series_lgb`.** p5 plus those 14 statement risk features, nothing else changed:
  +0.0024 out of fold and +0.0017 on the private leaderboard.
  - Because the folds match, no customer's stacked feature comes from a model that saw that customer's label.
- **p9 `kaggle/p9_blend`.** Five model rank blend. p8 gets the largest weight (0.45). Weights were tuned on out of
  fold predictions, so the blend's out of fold score is slightly optimistic; its leaderboard score is not.
- **p10 `kaggle/p10_economics`.** Re-weighting to the true default rate, cutoff table, profit curve, sensitivity
  to the loss/profit ratio, and a bootstrap for the value of a better model.
- **p11 `kaggle/p11_stability`, p11b `kaggle/p11b_r1_check`.** PSI of scores and of the 10 strongest inputs, by
  month, on raw values and as the model sees them; plus the check that explained R_1.
- **p12 `kaggle/p12_reason_codes`, p12b `kaggle/p12b_reason_codes_p5`.** Reason codes for declined test
  customers from p8 and from p5. The features are rebuilt with the training code for a sample of 10,000 customers
  and must reproduce the recorded predictions before any SHAP value is computed.
- **p13 `kaggle/p13_calibration`.** Reliability, Brier score and ECE on the sample and on the re-weighted
  population, before and after the prior-shift correction.
- **Shared code `src/cdd`.** The metric, the business layer, PSI and calibration, which the phase scripts had
  carried inline, now live in one tested package. `kaggle/src_check` recomputes every value in the p10 and p11
  summaries with it: all 217 match. The phase scripts stay as they ran.

## Repository layout

```
kaggle/<step>/        one folder per Kaggle kernel: the script that ran + kernel-metadata.json (its inputs)
results/<step>/       what each kernel wrote: summaries, per fold scores, cutoff table, charts
src/cdd/              metric, business layer, stability (PSI) and calibration, as a package
tests/                unit tests, run by GitHub Actions on every push
journey.md            build log, day by day
requirements.txt      packages (standard Kaggle Python image)
```

## Reproduce

Each folder under `kaggle/` is one Kaggle kernel (`kernel-metadata.json` lists its inputs).

- **Inputs:** the competition data and the public parquet conversion
  [raddar/amex-data-integer-dtypes-parquet-format](https://www.kaggle.com/datasets/raddar/amex-data-integer-dtypes-parquet-format).
- **Run order:** p1 → p2 → p3 → p4 → p5 → p6 → p7 → p8 → p9 → p10 → p11, then p12, p12b, p13 and src_check.
- **Shared code on Kaggle:** p12, p12b, p13 and src_check import `src/cdd`, attached as a private Kaggle dataset
  made from this repository's `src/cdd` folder.
- **Hardware:** a Kaggle CPU session works for everything except p3, which needs a GPU.
- **Tests:** `pip install -e ".[test]"`, then `pytest`.
- **Outputs:** `results/` holds the summaries, per fold scores, cutoff table and charts each kernel wrote.
  Per customer reason codes are not included, because they carry the competition's customer IDs.

## Limitations

- The unit economics are illustrative. In practice, profit per account and loss given default come from finance.
- PDs are calibrated to the population only through the known sampling ratio (odds / 20). A real portfolio
  would recalibrate on its own recent outcomes.
- No fairness analysis is possible: the data has no demographic variables.
- Reason codes name anonymised variables. A real adverse action notice maps each variable to a plain statement.

## Credits

- Feature and stacking ideas: the 1st place solution write up of this competition (jxzly).
- Parquet conversion of the data: raddar.
- All modelling, the business layer, the stability analysis, the reason codes and the calibration are my own
  implementation.
