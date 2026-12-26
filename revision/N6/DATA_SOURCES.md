# The two public files used in N6

The files are not distributed here. Download them from their makers and check the SHA-256.

| | File A | File B |
|---|---|---|
| File | `synthetic-imports-declarations.csv` | `df_syn_eng.csv` |
| Repository | https://github.com/Roytsai27/Dual-Attentive-Tree-aware-Embedding | https://github.com/Seondong/Customs-Declaration-Datasets |
| Commit | 5c540d6 | 20c10f1 |
| Made by | Kim et al. (2020), with the DATE system | Jeong et al. (2022) |
| Declarations | 100,000 | 54,000 |
| Outcome used | extra revenue (column `revenue`) | fraud label (0 or 1); the file has no amount |
| SHA-256 | `e89c97727f2193f328759cfbc9c4a9ad1a93886c1bd6d3af8e5eded2afee67c6` | `cb6984e165994f7c92958113b9a3c86a5f5f6891ad23192fc23f39301b537767` |

Both files are synthetic: their makers generated them from real declarations with a generative network. The licenses of the files are those of the two repositories.

The two audit arms are imposed on the files by `run_n6.py`. The test is therefore not a validation on real audit data.

## The three blind bands

- Neutral: six-digit tariff lines in the order of a hash of their code, up to 23 percent of declarations.
- Lines: six-digit lines with at least 50 declarations in the order of their mean outcome, highest first, up to 23 percent.
- Chapters: the same rule with two-digit chapters. This band was added while the first run was going, after it was seen that in file A only 73 of 1,721 lines have 50 declarations and that these lines carry little duty, so the band of lines holds less than its share. Rates, seeds, learners and checks were not changed. All three bands are reported.

`extra_check_fresh_draws.py` was written after the results had been seen. It shows that the common sign of the small errors at the 5 percent rate comes from shared audit draws.
