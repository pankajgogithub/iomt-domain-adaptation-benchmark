# Metric definitions and interpretation

## Average Precision

The experiment output column named `pr_auc` is a historical name. For binary
experiments, the implementation computes scikit-learn's
`average_precision_score(y_true, y_prob[:, 1])`. It should therefore be
interpreted as **Average Precision (AP)**, not as trapezoidal area under a
precision-recall curve.

The stored result files retain the `pr_auc` name so previously generated
artifacts remain reproducible. Future outputs may add an `average_precision`
alias, but existing CSV files should not be silently renamed.

## Interpretation boundary

The CICIoMT2024 target population used by the 10-row within-file windowing
protocol contains approximately 97.3752% attack windows. This makes the
positive-class prevalence a high reference level for AP. Reported AP values
near one should not be described as perfect classification, especially when
macro-F1 or MCC is lower.

Macro-F1, balanced accuracy, and MCC are the primary decision metrics. The
target test partition is held out from fitting and model selection, but the
chronological split remains within files; therefore, these results are not
file-held-out or independent-site validation.
