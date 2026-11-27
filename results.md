# SDPO DNA Reproduction: Results

Seed-averaged evaluation results from `average_seeds_summary.json` (seeds 0, 1, 2), compared with the values
reported in the paper. This summary is logged in MLflow as run `dna_25112026151856` in the `SDPO` experiment.

## Summary vs. paper

| Metric | Direction | Mean ± std | Paper | Δ vs. paper | Δ (%) | Seeds above paper | Result |
|---|:---:|---:|---:|---:|---:|:---:|:---:|
| Pred-Activity, median (`pred_activity_median`) | ↑ | 5.766 ± 0.281 | 6.300 | −0.534 | −8.47% | 0 / 3 | Below paper |
| ATAC accuracy, % (`atac_acc_percent`) | ↑ | 96.51 ± 1.35 | 94.80 | +1.71 | +1.80% | 3 / 3 | Above paper |
| 3-mer correlation (`kmer3_corr`) | ↑ | 0.9279 ± 0.0097 | 0.9000 | +0.0279 | +3.10% | 3 / 3 | Above paper |
| Approx. log-likelihood, median (`app_log_lik_median`) | ↑ | −255.99 ± 2.91 | −246.00 | −9.99 | −4.06% | 0 / 3 | Below paper |

## Per-seed results

| Metric | Seed 0 | Seed 1 | Seed 2 | Min | Max | Range | Best seed |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `pred_activity_median` | 5.815 | **6.084** | 5.401 | 5.401 | 6.084 | 0.683 | 1 |
| `atac_acc_percent` | 96.25 | **98.28** | 95.00 | 95.00 | 98.28 | 3.28 | 1 |
| `kmer3_corr` | 0.9314 | 0.9147 | **0.9376** | 0.9147 | 0.9376 | 0.0229 | 2 |
| `app_log_lik_median` | −257.70 | **−251.89** | −258.37 | −258.37 | −251.89 | 6.48 | 1 |

## Spread across seeds

| Metric | Population std (ddof 0) | Sample std (ddof 1) | Coefficient of variation | Gap to paper, in population stds |
|---|---:|---:|---:|---:|
| `pred_activity_median` | 0.281 | 0.344 | 4.87% | −1.90 |
| `atac_acc_percent` | 1.352 | 1.656 | 1.40% | +1.26 |
| `kmer3_corr` | 0.0097 | 0.0119 | 1.04% | +2.88 |
| `app_log_lik_median` | 2.909 | 3.563 | 1.14% | −3.43 |

## Notes

- **Higher is better** for all four metrics (↑).
- **Aggregation:** the mean and std come from the three per-seed values. The std in the summary file and in the
  tables above is the population std (ddof 0). The sample std is shown for comparison.
- **Δ (%):** (mean − paper) / |paper|.
- **Gap to paper:** (mean − paper) / population std. With only three seeds, read it as a rough guide, not a
  significance test.
- **Seed 1** gives the best value on three of the four metrics; seed 2 gives the best 3-mer correlation.
- **Against the paper:** the reproduction is above the paper on ATAC accuracy and 3-mer correlation for every
  seed. It is below the paper on median Pred-Activity and median log-likelihood for every seed.
