# Campaign duration and overlap-based competition on Kiva

**H. Hamam** · Software v1.0.0 · MIT

A campaign that stays open longer can encounter more distinct competitors. This analysis separates projects open on the launch date (A) from later arrivals (N). Total overlap is K = A + N. The notebook includes a population counterexample, a calendar reconstruction, a repayment coding check and two simulation experiments.

## Reproduce the analysis

1. Download `kiva_loans.csv` from [Kiva on Kaggle](https://www.kaggle.com/datasets/kiva/data-science-for-good-kiva-crowdfunding). Keep it in the working directory or set KIVA_PATH to its path. The input file remains subject to its original terms.
2. In a clean Python 3.11 or 3.12 environment, run `python -m pip install -r requirements.txt`.
3. Run `python reproduce.py` or execute all cells of `Hamam_Kiva_Overlap_v3.ipynb` in order. Both use the same code and seed 18122026. The notebook version identifies the analysis revision. The software version identifies the release.
4. Compare generated files in `kiva_results/` with the archived outputs at the repository root. Last digits can vary across numerical libraries and rounding can affect individual simulated draws.

Expected input SHA-256: `b20efc20de600b27608d69fe07e728b00a075c3db29849e146b717098f778d92`.

## Reference results

Among 549,130 funded loans the within-sector and posting-month correlation of log duration with K was 0.717, compared with 0.036 for A. Regressions use 546,078 loans. These are descriptive comparisons. The public extract lacks the original image measures and unsuccessful campaign histories needed to assess image-specific hypotheses.

| File | Contents |
|---|---|
| results.json | Sample counts, population coefficients, correlations and regressions |
| repayment.csv | Irregular versus monthly or bullet coding |
| permutations.csv | 20 within-cell duration permutations |
| calibrated_null.csv | 20 simulations excluding rival effects from the duration equation |
| null_summary.csv | Simulation means and ranges |
| run_output.txt | Executed analysis transcript |

The measurement question follows [Li et al. (2026)](https://doi.org/10.1016/j.ijinfomgt.2026.103106). The independent calculations use public data. Cite this software separately from the input dataset.
