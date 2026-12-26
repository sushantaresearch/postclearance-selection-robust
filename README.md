# Protecting Customs Revenue with Scarce Audit Capacity: Selection-Robust Targeting of Post-Clearance Undervaluation under Label Bias

Reproducibility package, version 1.1.0, for the paper of the same title (sole author: Sushanta Paul).

The paper treats customs audit targeting as estimation and decision-making under selective labels. Clearance-stage inspection is selective, is confounded, and never reaches a band of declarations. Post-clearance audit can reach every declaration, with probabilities that the administration sets. The code estimates the recoverable duty from that second arm, bounds it when the assumptions fail, compares targeting rules, attaches prediction intervals, and sizes the minimum audit rate.

**Data.** Everything is simulated, except one test on two public files of synthetic customs declarations made by others. Those files are not in this package; `revision/N6/DATA_SOURCES.md` gives their addresses, versions and checksums. No administrative, confidential or personal data are used.

**What is new in version 1.1.0.** The folder `revision/` holds the scripts, results and logs of the analyses added in the revised paper, the rebuilt scripts for three results that version 1.0.2 did not contain (the double-robustness table, the nuisance-learner table and the inference check), a seeded version of the allocation check, and the scripts that draw the figures. The nine scripts in the main folder are unchanged. `scipy` is now pinned as well.

## Which script gives which result

Table and figure numbers are those of the revised paper. S: Supplementary Material.

| Result | Script | Output |
|---|---|---|
| Section 5.1, operating points; Table 5; Figure 2 | `paper1_backbone.py` | `revision/N0/logs/paper1_backbone.py.log` |
| Section 5.2, the naive inspected mean split into its two sources | `revision/N17/run_n17.py` | `revision/N17/results/n17_summary.csv` |
| Section 5.2, sharp breakdown values on the clearance arm | `revision/N8/run_n8.py` | `revision/N8/results/n8_summary_clearance_arm.csv` |
| Table 6, double robustness | `revision/N1/n1_table3_double_robustness.py` | `revision/N1/results/n1_table3_summary.csv` |
| Section 5.2, inference check with 30 seeds | `revision/N1/n1_inference_check.py` | `revision/N1/results/n1_inference_summary.csv` |
| Table 7, sample size | `paper1_consistency.py`; coverage of the population mean: `revision/N1/n1x_table4_population_coverage.py` | `revision/N1/results/n1x_table4_summary.csv` |
| Table 8, nuisance learners | `revision/N1/n1_table5_nuisance_learners.py` | `revision/N1/results/n1_table5_summary.csv` |
| Section 5.3, policy value | `paper1_policy.py` | `revision/N0/logs/paper1_policy.py.log` |
| Section 5.3, evaluation with the selected declarations held fixed | `revision/N14/run_n14.py`, part B | `revision/N14/results/n14_summary_AB.csv` |
| Section 5.4; Figures 3 and 4 | `paper1_coverage.py`; weighted intervals: `revision/N16/run_n16.py` | `revision/N0/logs/paper1_coverage.py.log`, `revision/N16/results/n16_summary.csv` |
| Section 5.5, Table 9, lower audit rates | `revision/N9/run_n9.py`, `revision/N9/summarize_n9.py`; standard errors with unequal probabilities: `revision/N14/run_n14.py`, part C | `revision/N9/N9_summary.csv`, `revision/N14/results/n14_summary_CDEGH.csv` |
| Table 10, sample size at lower audit rates | `revision/N11/run_n11.py` | `revision/N11/results/n11_summary.csv` |
| Section 6.1, Figure 5, overlap | `paper1_coverage.py` | `revision/N0/logs/paper1_coverage.py.log` |
| Table 11, ignorability | `paper1_ignorability.py`; sharp intervals: `revision/N8/run_n8.py` | `revision/N8/results/n8_summary_design_arm.csv` |
| Table 12, duty share of the band | `paper1_adverse_grid.py` | `revision/N0/logs/paper1_adverse_grid.py.log` |
| Table 13, size of the band | `paper1_bandsize.py` | `revision/N0/logs/paper1_bandsize.py.log` |
| Table 14; Tables S2 to S5 | `revision/N2/run_n2.py` (cap), `N3/run_n3.py` (audit rate), `N4/run_n4.py` (form of the generator), `N5/run_n5.py` (folds, split) | `results/` of each folder |
| Table 15; Tables S7 to S9, eight audit cycles | `revision/N7/run_n7.py`, `revision/N10/run_n10.py` | `results/` of each folder |
| Section 6.4, low-rate stress | `revision/N9/run_n9.py`; `revision/N9/extra_stress_counts.py` | `revision/N9/logs/rate05/`, `revision/N9/extra_stress_counts.csv` |
| Section 6.9, Table 16; Tables S13 and S14, two public files | `revision/N6/run_n6.py`; weighted coverage and fixed-file standard error: `revision/N16/run_n16.py`; bands from the training half: `revision/N15/run_n15.py` | `results/` of each folder |
| Section 4.5, Table S6, allocation check | `revision/N9/code_variants/paper1_prop6_verify.py` (seeded); `paper1_prop6_verify.py` (first version, not seeded) | `revision/N9/logs/prop6_seeded_with_band_rates/` |
| Table S10, sensitivity intervals at fixed strength | `revision/N8/run_n8.py` | `revision/N8/results/n8_summary_design_arm.csv` |
| Tables S11 and S12, conformal layer | `revision/N12/run_n12.py`; weighted columns of Table S11: `revision/N16/run_n16.py` | `revision/N12/results/n12_summary.csv`, `revision/N16/results/n16_summary.csv` |
| Proposition 3(iii) and Proposition 6(ii) in the population; odds ratios under the leak; factors of the Student interval; check of the breakdown search | `revision/N14/run_n14.py`, parts D to H | `revision/N14/results/` |
| Section S2, lower bound of the audit probability; calibration share in the allocation rule | `revision/N13/run_n13.py` | `revision/N13/results/n13_summary.csv` |
| Figure S1, feature attribution | `paper1_attribution.py` | `revision/N0/logs/paper1_attribution.py.log` |
| Figure 1 | `revision/figures/make_fig_pipeline.py` | drawn without data |
| Figures 2 to 5 and S1 | `revision/figures/make_result_figures.py` | reads the logs and results listed above |

## Sizes and seeds

`i` and `r` count from zero. "Data" is the seed of the simulated data set, "split" the seed that shuffles it. Cross-fitting uses five shuffled folds with fold seed `i`; every learner has `random_state=0`.

| Result | Declarations | Number | Seeds |
|---|---|---|---|
| Operating points (Table 3) | 60,000 | 4 | data 1000+i |
| Table 5 | 60,000 | 12 | data 3000+i |
| Table 6 | 40,000 | 8 | data 7000+i |
| Table 7 and Table 10 | 5,000 to 80,000 | 20 | data 3000+i |
| Table 8 | 40,000 | 8 | data 3000+i |
| Inference check | 40,000 | 30 | data 7000+i |
| Uplift (Section 5.3, Table 9) | 60,000 | 50 | data 4000+i, split 10+i, halves |
| Evaluation on inspected declarations only | 60,000 | 50 | data 5000+i, split 20+i, halves |
| Coverage, absolute residual | 40,000 | 8 | data 9000+i, split 100+i, 40/30/30 |
| Coverage, adaptive intervals; deferral | 40,000 | 6 | the first six of the line above |
| Stress: overlap | 20,000 | 6 | data 7000+i, split 50+i |
| Stress: sample size | 2,000 to 40,000 | 8 | data 7000+i, split 50+i |
| Stress: mislabeled band | 40,000 | 6 | data 7000+i, flips 50+i, split 70+i |
| Table 11, and Table S10 | 60,000 | 12 | data 7000+i |
| Table 12 | 60,000 | 12 | see the script; split 10+i |
| Table 13 | 60,000 | 10 | data 7000+i, split 10+i |
| Tables S2 to S5 | 60,000; 40,000 for coverage | 12; 8 for coverage | as Table 5, the uplift and the coverage |
| Eight cycles | 60,000 per cycle | 12 | data 50000+100r+t (t = 0: first training sample, not used again), draws 60000+100r+t |
| Two public files | the whole file | 12 | arms 80000+r, folds r, halves 10+r, conformal split 100+r |

Ties in a score are broken by the order of the declarations.

## Run it

CPython 3.12.13 was used; 3.11 or newer is needed. CPU only.

```bash
pip install -r requirements.txt
python paper1_backbone.py                      # each of the nine scripts runs alone and prints its results
python -u revision/N12/run_n12.py revision     # the added analyses take the folder "revision" as argument
python revision/figures/make_result_figures.py revision <output folder>
```

`revision/README.md` says how each added analysis is run. Every random draw is seeded, with one exception: `paper1_prop6_verify.py` of the first version leaves the seed of one reference model open, so its last digits change from run to run; use the seeded version. With the pinned packages the printed numbers come back to the digits shown. On other versions the third or fourth digit can move.

## Read this with the results

- The simulated post-clearance audit rate of the main setting (29.6 percent) is far above any rate that we found reported. The targeting gain is about 40 percent there and about a quarter at audit rates of two to five percent.
- On the two public files the estimate and the intervals hold. The targeting gain appears in only one of the two files at the higher rate and in neither at a rate of five percent.
- With an estimated audit probability the estimator fails in small samples at low audit rates (Table 10). Use the known probabilities.
- The sensitivity interval of `paper1_ignorability.py` is the weight-tilt interval. It is valid but wider than necessary. The sharp interval of `revision/N8` covers strong hidden selection only at larger values of the sensitivity parameter.
- The function `cf_reg` falls back to the mean of all audited duties when a training fold holds 20 audited declarations or fewer. That mean includes the fold left out, so the fallback should not be relied on. It does not act in the reported runs (`revision/N13`, part C).
- The function `wq` leaves out the weight that the weighted conformal quantile gives to the new declaration. `revision/lib/test_point_quantile.py` holds the full version, and the paper reports the weighted intervals of `revision/N16`.
- In `paper1_coverage.py` the line "Mondrian, clearance arm" prints an overall coverage of about 74 percent. It counts the missing interval of the band as a miss and is not used in the paper.
- Under mislabeling of the band the intervals of `paper1_coverage.py` become narrower, not wider (Table S12).

## Use of AI

The code was written with the help of AI tools (Anthropic Claude and OpenAI ChatGPT), and a draft of the revised paper and part of the code were reviewed by further AI tools. The paper's declaration says how. The author is responsible for it.

## License

Code: MIT License (`LICENSE`). Results files, logs and tables: CC BY 4.0 (`LICENSE-DATA.md`).

## Citation

Paul, S. (2026). *Protecting Customs Revenue with Scarce Audit Capacity: Selection-Robust Targeting of Post-Clearance Undervaluation under Label Bias: Reproducibility Package* (Version 1.1.0) [Software]. Zenodo. https://doi.org/10.5281/zenodo.25637570

All versions from 1.1.0 on: https://doi.org/10.5281/zenodo.25637569. Versions 1.0.1 and 1.0.2: https://doi.org/10.5281/zenodo.20941356.
