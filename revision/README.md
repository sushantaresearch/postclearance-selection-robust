# Analyses of the revised paper

Each folder holds a script, `results/` (one line per seed in `*_units.jsonl`, summaries as `.csv`), `logs/` (the printed summary) and the versions of the packages used (`environment*.json`).

| Folder | What it does |
|---|---|
| `lib/` | Shared code. `test_lib_equivalence.py` checks it against the nine scripts of version 1.0.2 |
| `code_archived_c7950af/` | The nine scripts of version 1.0.2, unchanged. Some of the runs read them |
| `N0/` | Printed output of the nine scripts, run again in the pinned environment |
| `N1/` | Tables 6, 7 and 8 and the inference check. The cells that first made Tables 6 and 8 and the inference check were not kept; these scripts were rebuilt and give the printed numbers |
| `N2/` to `N5/` | Cap on duty; audit rate; form of the generator; folds and conformal split |
| `N6/` | Test on two public files (see `N6/DATA_SOURCES.md`) |
| `N7/`, `N10/` | Eight audit cycles; the band rule of Proposition 6 |
| `N8/` | Weight-tilt and sharp sensitivity intervals |
| `N9/` | Main results at audit rates of 5 and 2 percent; seeded allocation check |
| `N11/` | Sample size at low audit rates, with estimated and with known audit probability |
| `N12/` | Weights, quantile and width of the conformal intervals |
| `N13/` | Smallest audit probabilities of the generator; calibration share in the allocation rule; a check that a fallback of the library never acts |
| `N14/` | Checks after an outside review: weight of the new declaration, inspected-only evaluation with fixed selections, the allocation rule with unequal probabilities, Proposition 3(iii) in the population, odds ratios under the leak, the search for the breakdown value |
| `N15/` | The test on the public files with bands chosen on the training half, without the band indicator, and with equal numbers of labels |
| `N16/` | The weighted intervals of N12 and N6 with the weight of the new declaration; a standard error for a fixed file |
| `N17/` | The error of the naive inspected mean split into its two sources; generator only, no model |
| `figures/` | Scripts that draw the figures |

## Run

From the main folder of the package, with `OMP_NUM_THREADS` set to the number of CPUs or fewer:

```bash
python -u revision/N1/n1_table3_double_robustness.py revision
python -u revision/N1/n1_table5_nuisance_learners.py revision
python -u revision/N1/n1_inference_check.py revision 7000
python -u revision/N1/n1x_table4_population_coverage.py revision
python -u revision/N2/run_n2.py revision        # N3, N4, N5, N7, N8, N11, N12, N13, N14 and N17 in the same way
python revision/N9/make_variants.py revision && python -u revision/N9/run_n9.py revision && python revision/N9/summarize_n9.py revision
python -u revision/N10/run_n10.py revision      # needs the results of N7
python -u revision/N6/run_n6.py revision <folder with the two public files>      # N16 and N15 in the same way; N16 needs the results of N6 and N12
python revision/N9/extra_stress_counts.py revision
```

A script skips the work that its results file already holds. To compute a result again from zero, delete its `results/*_units.jsonl` first (for N9 its `logs/`).

The interval behind "+/-" is 1.96 standard deviations over seeds, computed with the number of seeds as divisor, divided by the square root of the number of seeds.
