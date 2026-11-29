# Lab 4 — Wine Model Validator

## Goal
Assess applicability of inputs and prediction reliability using a class-conditional Mahalanobis distance and model confidence gate.

## Method
- Training-only standardized features are used to calculate per-class means and regularized covariance matrices.
- Reject if maximum model confidence is below `0.55` or class Mahalanobis distance exceeds the training percentile threshold (`99.5`).
- Full mode uses all training rows; chunk mode uses streaming sufficient statistics and a second pass for thresholds.
- Negative controls: shifted features and injected extreme feature values.

## Results

 mode  rejection_precision  rejection_recall  false_rejection_rate  roc_auc  clean_accuracy  clean_false_rejection_rate  shift_rejection_rate  outlier_rejection_rate
 full             0.780822          0.791667              0.444444 0.805748        0.972222                    0.444444                   1.0                0.583333
chunk             0.780822          0.791667              0.444444 0.805748        0.972222                    0.444444                   1.0                0.583333

Full-vs-chunk maximum absolute difference: `1.90425453184e-12` (tolerance 1e-6).

Validator parameters SHA-256: `fa1e9bea1d23fa85e16bb24a9d9b60ca9a06c34f8957e8f0612b8981f1a33252`.

## Artifacts
`validator_metrics.csv`, `memory_compare.csv`, `validator_params.npz`, `validator_params.sha256`, `validator_negative.log`.
