# N9: main results at three post-clearance audit rates

Simulated data only. Made by `summarize_n9.py` from the run logs; every number below is copied from a log line.
Seeds, sample sizes and code are those of the archived scripts. Only the intercept of the post-clearance audit probability changes.

## Settings

| | Archived | 5% | 2% |
|---|---|---|---|
| Intercept of the audit probability | -1.200 | -3.440 | -4.412 |
| Audit rate, all declarations (realistic regime) | 29.62% | 5.00% | 2.00% |
| Audit rate inside the blind band | 45.44% | 9.29% | 3.82% |
| Audit rate outside the band | 24.90% | 3.72% | 1.46% |
| Audit rate in the two regimes without a band | 24.90% | 3.72% | 1.46% |

Rates are population values from numerical integration of the audit probability.

## Identification ladder (Table 2 of the manuscript): percent bias against the realised mean, N = 60,000, 12 seeds

| | Archived | 5% | 2% |
|---|---|---|---|
| Benign: design estimator (+/- 1.96 SD/sqrt(12)) | +1.3 (+/- 3.2) | -2.4 (+/- 10.9) | +6.0 (+/- 29.9) |
| Confounded: design estimator (+/- 1.96 SD/sqrt(12)) | -0.9 (+/- 2.4) | -7.5 (+/- 8.9) | -7.6 (+/- 21.6) |
| Realistic: design estimator (+/- 1.96 SD/sqrt(12)) | +2.1 (+/- 1.4) | +0.5 (+/- 4.6) | +0.6 (+/- 12.3) |
| Benign: clearance IPW | +5.8 | +5.8 | +5.8 |
| Benign: clearance AIPW | -0.2 | -0.2 | -0.2 |
| Confounded: clearance IPW | +35.8 | +35.8 | +35.8 |
| Confounded: clearance AIPW | +30.4 | +30.4 | +30.4 |
| Realistic: clearance IPW | -50.7 | -50.7 | -50.7 |
| Realistic: clearance AIPW | -52.2 | -52.2 | -52.2 |
| Realistic: breakdown value on the clearance arm, median [min-max] | 1.65[1.55-1.85] | 1.65[1.55-1.85] | 1.65[1.55-1.85] |
| Realistic: assumption-free lower bound | -29% | -68% | -77% |

The clearance-arm columns do not depend on the post-clearance audit rate (same seeds, same clearance draws), so they are the same in all three columns.

## Targeting: share of recoverable duty captured at an audit capacity of 5% of declarations

| | Archived | 5% | 2% |
|---|---|---|---|
| Clearance-trained score, 50 seeds | 44.6% | 44.6% | 44.6% |
| Post-clearance-trained score, 50 seeds | 60.9% | 55.9% | 55.1% |
| Uplift, mean of ratios (+/- 1.96 SD/sqrt(50)) | +38.6 (+/- 5.4) | +27.1 (+/- 4.8) | +25.3 (+/- 5.0) |
| Uplift, ratio of means | +36.3 | +25.2 | +23.4 |
| Benign regime (control): uplift, mean of ratios | +1.4 (+/- 2.7) | +1.3 (+/- 2.9) | -0.8 (+/- 5.3) |
| Uplift at capacity 1% | +54.9 (+/- 6.9) | +41.7 (+/- 6.8) | +27.7 (+/- 8.2) |
| Uplift at capacity 2% | +48.7 (+/- 5.2) | +35.7 (+/- 5.2) | +27.7 (+/- 5.8) |
| Uplift at capacity 5% | +38.6 (+/- 5.4) | +27.1 (+/- 4.8) | +25.3 (+/- 5.0) |
| Uplift at capacity 10% | +31.6 (+/- 4.2) | +21.3 (+/- 4.1) | +21.3 (+/- 3.9) |
| Uplift at capacity 20% | +26.0 (+/- 3.7) | +16.3 (+/- 3.6) | +16.7 (+/- 3.6) |
| Evaluation on inspected declarations only, selection-robust policy: field minus oracle, points | -16.2 (+/- 1.8) | -13.2 (+/- 2.1) | -12.2 (+/- 2.3) |

## Conformal coverage by stratum (nominal 90%), N = 40,000, 40/30/30 split, 8 seeds

| | Archived | 5% | 2% |
|---|---|---|---|
| Marginal interval, clearance arm: all declarations | 93.4 | 93.7 | 93.2 |
| Marginal interval, clearance arm: blind band | 84.8 | 87.1 | 87.7 |
| Weighted marginal interval, post-clearance arm: blind band | 78.9 | 80.5 | 82.4 |
| Calibration within strata, post-clearance arm: blind band | 93.6 | 95.1 | 95.7 |
| Calibration within strata, post-clearance arm: outside the band | 94.6 | 95.6 | 93.8 |
| Band calibration points, post-clearance arm (mean) | 1266 | 256 | 110 |
| Band calibration points, clearance arm (mean) | 0 | 0 | 0 |
| Adaptive intervals (6 seeds): blind band | 94.6% | 91.8% | 94.5% |
| Adaptive intervals (6 seeds): outside the band | 96.3% | 92.5% | 93.8% |
| Share of duty in the deferred set when the widest 10% are deferred | 76.7% | 70.0% | 69.8% |
| Share of duty in the deferred set when the widest 30% are deferred | 92.0% | 87.6% | 88.1% |

## Allocation check (Proposition 6)

From the variant of `paper1_prop6_verify.py`, which audits the band at one flat rate b. Targets as archived: standard error of the band mean at most 0.15, over-coverage at most 0.05, nominal 90%. The variant fixes the seed of the reference model; the archived script does not, and its numbers change a little from run to run (`N0/prop6_not_seeded_evidence.txt`). The standard errors are Monte Carlo estimates from 200 replicates (about 5% relative error each).

- Band share 0.229; band size 13760 of 60,000; minimum rate for precision b_prec = 0.0751; for conformal informativeness b_conf = 0.0014; minimum band audit rate b* = 0.0751 (1.72% of all declarations).

| Band audit rate b | Where it comes from | Standard error of the band mean | Target 0.15 met | Over-coverage | Target 0.05 met | Both |
|---|---|---|---|---|---|---|
| 0.0376 | multiple of b* (archived table) | 0.2052 | FAIL | +0.001 | OK | False |
| 0.0382 | band rate at the 2% setting | 0.2205 | FAIL | +0.002 | OK | False |
| 0.0751 | multiple of b* (archived table) | 0.1561 | FAIL | +0.001 | OK | False |
| 0.0929 | band rate at the 5% setting | 0.1326 | OK | +0.001 | OK | True |
| 0.1127 | multiple of b* (archived table) | 0.1222 | OK | +0.000 | OK | True |
| 0.1502 | multiple of b* (archived table) | 0.1084 | OK | +0.001 | OK | True |
| 0.4544 | band rate at the archived setting | 0.0708 | OK | +0.001 | OK | True |

