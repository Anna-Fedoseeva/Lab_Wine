# Lab 4 — Wine Model Validator

## Method
- Split is stratified using only the target column; feature rows are streamed from CSV.
- StandardScaler is fitted with `partial_fit` on training chunks only.
- Full mode materializes the training feature matrix; chunk mode performs two CSV passes, retains sufficient statistics, one chunk and a bounded distance reservoir (4096 values per class).
- Reject if confidence is below `0.55` or predicted-class Mahalanobis distance exceeds the training percentile `99.5`.
- Chunk size: `32` rows.

## Results

 mode  rejection_precision  rejection_recall  false_rejection_rate  roc_auc  peak_rss_delta_mb  clean_accuracy  clean_false_rejection_rate  shift_rejection_rate  outlier_rejection_rate  elapsed_sec  train_feature_rows_materialized
 full             0.972973               1.0              0.055556      1.0           2.312500        0.972222                    0.055556                   1.0                     1.0     0.040389                              113
chunk             0.972973               1.0              0.055556      1.0           1.835938        0.972222                    0.055556                   1.0                     1.0     0.046053                                0

## Declared acceptance criteria
- Clean false rejection rate <= `0.10`: `PASS`.
- OOD rejection recall >= `0.90`: `PASS`.
- Shift rejection rate: `1.0000`.
- Extreme-value rejection rate: `1.0000`.
- Every injected shift/outlier sample is expected to be rejected; per-row expected and actual verdicts are in `validator_negative.log`.

Full-vs-chunk maximum absolute parameter difference: `8.881784197e-15` (tolerance 1e-6).
Chunk mode training feature rows materialized simultaneously: `0`.
Validator parameters SHA-256: `222d3996acbe6ed795ba3ec9895969688fb1a3603566ba7f4c0385d19e38055c`.

## MLflow
- Full run: `09a4bc71cfcd4c34a2e1891db00d91ad`
- Chunk run: `06028449d53640158cf4233f8d152ad1`

## Artifacts
`validator_metrics.csv`, `memory_compare.csv`, `validator_params.npz`, `validator_params.sha256`, `validator_negative.log`.
