# Experiments

Status: plan. The only experiment run is the data audit. The Stage-1/2 harness (`scripts/run_baselines.py`) exists and passes tests on synthetic data; no real-data baseline numbers exist yet. Every experiment below should be runnable from one command and regenerate its table.

## 1. Splits (synergy)

Rows are (drug A, drug B, cell line). Pairs are unordered.

| Split | Held out | Purpose |
|---|---|---|
| Random-triplet | Random rows | Optimistic reference only; known to leak pair and drug information. |
| Leave-pair-out | Drug pairs (both drugs seen elsewhere) | New combination of known drugs. |
| Leave-drug-out | All pairs containing a held-out drug | New drug. Only 38 drugs exist, so folds are few and intervals wide. |
| Leave-cell-line-out | All rows of a held-out cell line | New cell line. |
| Leave-tissue-out (optional) | All cell lines of a tissue | Larger cell-line shift. |

Grouped cross-validation with repeated seeds. Every split generator has a test asserting disjointness on the held-out axis.

## 2. Splits (toxicity)

HODDI pairs, grouped by drug: leave-drug-out is the main setting. A pair-level split is reported as the optimistic reference. A separate application test scores the O'Neil pairs that have HODDI co-reports (69 of 583).

## 3. Metrics

- Synergy: Pearson, Spearman, RMSE.
- Toxicity: per-code AUROC and AUPR plus macro average; codes with too few positives in a fold are reported as undefined, not zero.
- Calibration: ECE and reliability diagram (toxicity); empirical interval coverage and width (synergy).
- Uncertainty on every metric: resampling over drugs and over cell lines (not over rows, which understates variance), plus seed variance.

## 4. Baselines (RQ6)

1. Pair-mean and cell-line-mean predictors.
2. Gradient boosting on ECFP fingerprints plus expression PCA.
3. Plain MLP on the same features.
4. For toxicity: per-code prevalence, and logistic regression / gradient boosting on ECFP of the pair pooled symmetrically.

## 5. Modality ablations (RQ1)

Full-factorial over the four modalities (16 settings, 15 non-trivial). Each ablation is paired with a **negative control**: the modality's embedding is replaced by a shuffled version across drugs (or cell lines). A modality only counts as informative if the real embedding beats its shuffled control on held-out data.

## 6. Shared vs separate encoders (RQ4)

Same encoders, same parameter and compute budget, trained (a) jointly with masked losses, (b) separately per task. Compare on both tasks' held-out splits.

## 7. Similarity stratification

Bin test examples by maximum Tanimoto similarity (ECFP) of each test drug to the training drugs. Report error per bin to show whether apparent generalisation is nearest-neighbour lookup.

## 8. Calibration under shift (RQ5)

Deep ensembles and split-conformal intervals for synergy; temperature scaling and ensembles for toxicity. Calibrate on a validation split drawn with the same shift type as the test split, and also on a random split, to quantify the damage when calibration data does not match the shift.

## 9. Reporting rules

- Report negative results.
- No test-set tuning; hyperparameters chosen on validation folds only.
- State the matching level (14-char or full InChIKey) used for any cross-dataset claim.
- Do not call HODDI-derived outputs "toxicity" without the caveat that they are spontaneous-report associations.

## 10. Order of work

Follows the stage table in the README. A stage that fails its exit criterion triggers a design revision in `DESIGN.md`, not a silent change.
