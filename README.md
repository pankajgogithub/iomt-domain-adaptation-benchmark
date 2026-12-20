# IoMT intrusion-detection experiment package

This package implements the leakage-aware experiments requested for the
IoMT manuscript: shared 44-feature alignment, temporal splitting, train-only
scaling and SMOTE, classical baselines, FNN, CS-GTA, DISFIDA, cross-domain
evaluation, the 0.1% target-domain extension, CICIoMT2024 benchmarking, and
quantitative SHAP/LIME auditing.

## Install dependencies

From PowerShell in this directory, install CPU PyTorch first and then the
remaining packages:

```powershell
& ".venv\Scripts\python.exe" -m pip install --index-url https://download.pytorch.org/whl/cpu torch
& ".venv\Scripts\python.exe" -m pip install -r requirements.txt
```

## Run a smoke test

The smoke test uses 20 rows per source CSV and one seed. It verifies the real
local datasets without claiming publication results.

```powershell
& ".venv\Scripts\python.exe" src\q1_iomt_pipeline\run_experiments.py `
  --data-dir-ciciomt2024 "D:\Reserch Work\IoT\research_implementation\data\raw\CICIoMT2024-Kaggle" `
  --data-dir-uia-iot "D:\Reserch Work\IoT\research_implementation\data\raw\UIA-IOT-IDS-v2" `
  --max-rows-per-file 20 --seeds 42-42 --epochs 1 `
  --skip-neural --skip-xai --output results\q1_iomt_smoke_real
```

## Full experiment

Remove `--max-rows-per-file`, `--skip-neural`, and `--skip-xai`, and use the
default `--seeds 42-51`. The full run requires PyTorch for FNN and CS-GTA;
without PyTorch the script records that neural models were excluded when
`--skip-neural` is supplied. SHAP, LIME, XGBoost, and imbalanced-learn are
optional and have documented fallbacks where possible.

Outputs include `results.csv`, `results_summary.csv` with bootstrap 95% CIs,
`wilcoxon_p_values.csv`, `friedman_nemenyi.csv`, an aggregated CICIoMT2024
confusion matrix, and (when enabled) `xai_results.csv`.

Example full command:

```powershell
& ".venv\Scripts\python.exe" src\q1_iomt_pipeline\run_experiments.py `
  --data-dir-ciciomt2024 "D:\Reserch Work\IoT\research_implementation\data\raw\CICIoMT2024-Kaggle" `
  --data-dir-uia-iot "D:\Reserch Work\IoT\research_implementation\data\raw\UIA-IOT-IDS-v2" `
  --seeds 42-51 --epochs 40 --output results\q1_iomt_full
```

## Important methodological note

CICIoMT2024 CSV files are flow-level records. The default ten-row window is
therefore a documented within-file flow-row window proxy with mean aggregation,
not a reconstructed packet window. Splits are chronological and non-overlapping
within each source file; SMOTE is applied only to the training fold. The
metadata records these limitations so they are not reported as packet-level
evidence.

## Metric definition

The historical `pr_auc` output column is computed with scikit-learn's
`average_precision_score` and should be interpreted as Average Precision (AP),
not trapezoidal PR-AUC. See [`METRIC_DEFINITIONS.md`](METRIC_DEFINITIONS.md)
for the class-prevalence baseline and interpretation limits.

## Cross-domain baseline iteration

The source-only cross-domain result is retained as a negative-control baseline
to expose domain shift between UIA-IOT-IDS v2 and CICIoMT2024. The adapted
baseline uses separate unsupervised quantile maps for source and target
training features, then adds a small stratified labeled calibration set from
target training rows only. Target test rows remain untouched.

```powershell
$py = "C:\Program Files\WindowsApps\OpenAI.CodexPrimaryRuntime.v26-1130-87-0_26.1130.87.0_x64__3k8sg7r9htsxt\dependencies\python\python.exe"
$env:PYTHONPATH = (Join-Path (Get-Location) ".runtime_packages")

& $py -S -u src\q1_iomt_pipeline\run_experiments.py `
  --data-dir-ciciomt2024 "D:\Reserch Work\IoT\research_implementation\data\raw\CICIoMT2024-Kaggle" `
  --data-dir-uia-iot "D:\Reserch Work\IoT\research_implementation\data\raw\UIA-IOT-IDS-v2" `
  --seeds 42-51 --epochs 40 `
  --cross-domain-scaling source_minmax `
  --only-target-calibration `
  --target-calibration-fractions 0.01,0.05 `
  --classical-trees 10 --max-source-train-per-class 10000 `
  --skip-neural --skip-xai `
  --target-calibration-models random_forest `
  --output results\q1_iomt_target_calibration_full_cap10k_trees10_rf10_checkpointed
```

This is a semi-supervised adaptation result, not zero-shot external
validation. Report the calibration fraction, labeled target rows, untouched
target-test metrics, confidence intervals, and comparison with the source-only
negative control. The source-training cap is applied per class before SMOTE to
control imbalance and compute cost; it never changes validation or test rows.
`domain_quantile` remains available as a separate transductive alignment
ablation and should not be mixed into the strict source-only scaling result.

The ten-seed RF run produced target-test macro-F1 means of 0.9442 (1%
calibration) and 0.9539 (5% calibration); the corresponding bootstrap 95%
intervals were [0.9423, 0.9461] and [0.9525, 0.9553].

## DRIFT-CCRA adaptation method

`drift_ccra` implements Drift-Routed, Class-Conditional Residual Adaptation.
It estimates feature drift from source-training and target-training features,
uses target-training labels only to estimate class-conditional residual
prototypes, and applies those residuals through a confidence gate on top of a
source-feature RF path. Target-test labels are never used for routing,
calibration, or model selection.

```powershell
& $py -S -u src\q1_iomt_pipeline\run_experiments.py `
  --data-dir-ciciomt2024 "D:\Reserch Work\IoT\research_implementation\data\raw\CICIoMT2024-Kaggle" `
  --data-dir-uia-iot "D:\Reserch Work\IoT\research_implementation\data\raw\UIA-IOT-IDS-v2" `
  --seeds 42-51 --only-target-calibration `
  --target-calibration-fractions 0.01,0.05 `
  --target-calibration-models random_forest,coral_rf,drift_ccra `
  --classical-trees 10 --max-source-train-per-class 10000 `
  --skip-neural --skip-xai `
  --output results\q1_iomt_drift_ccra_coral_full_cap10k_trees10_10seeds
```

The full-corpus ten-seed comparison is stored in
`results\q1_iomt_drift_ccra_coral_full_cap10k_trees10_10seeds`. DRIFT-CCRA
improved macro-F1 over RF by 0.0057 at 1% calibration and 0.0051 at 5%; paired
Wilcoxon p-values were 0.00195 for both comparisons. MCC improved in all ten
seeds at both budgets. CORAL-RF did not improve over RF. Balanced accuracy was
statistically unchanged for DRIFT-CCRA, so the method should be described as
improving balanced F1/MCC trade-offs rather than as improving every metric.

## Complete domain-adaptation comparison matrix

The six-method matrix uses UIA-IOT-IDS v2 as source and CICIoMT2024 as target,
the same chronological split for every method, source-minimum/max scaling,
10,000 source-training rows per class, 10 RF trees where applicable, untouched
target test rows, and ten seeds (42--51). MMD, DANN, and CDAN use the CPU
PyTorch adapter implementations in `models.py`; their exploratory comparison
was run for five epochs and must be tuned with a matched compute budget before
being presented as a final neural-baseline claim.

Reproduction command for the six-method matrix:

```powershell
$py = "C:\Program Files\WindowsApps\OpenAI.CodexPrimaryRuntime.v26-1130-87-0_26.1130.87.0_x64__3k8sg7r9htsxt\dependencies\python\python.exe"
$project = (Get-Location).Path
$env:PYTHONPATH = "$project\src;$project\.runtime_packages;$project\.venv\Lib\site-packages"

& $py -S -u src\q1_iomt_pipeline\run_experiments.py `
  --data-dir-ciciomt2024 "$project\data\raw\CICIoMT2024-Kaggle" `
  --data-dir-uia-iot "$project\data\raw\UIA-IOT-IDS-v2" `
  --seeds 42-51 --epochs 5 --skip-neural --skip-xai `
  --cross-domain-scaling source_minmax --only-target-calibration `
  --target-calibration-fractions 0.01,0.05 `
  --target-calibration-models random_forest,coral_rf,mmd,dann,cdan,drift_ccra `
  --classical-trees 10 --max-source-train-per-class 10000 `
  --output results\q1_iomt_full_da_matrix_cap10k_trees10_epochs5_10seeds
```

The completed matrix is in
`results\q1_iomt_full_da_matrix_cap10k_trees10_epochs5_10seeds`. Mean target-test
macro-F1 (ten-seed bootstrap 95% CI) was:

| Method | 1% target labels | 5% target labels |
|---|---:|---:|
| RF | 0.9442 [0.9423, 0.9461] | 0.9539 [0.9525, 0.9553] |
| CORAL-RF | 0.9436 [0.9411, 0.9458] | 0.9517 [0.9507, 0.9528] |
| MMD | 0.8968 [0.8949, 0.8986] | 0.8990 [0.8981, 0.8998] |
| DANN | 0.8862 [0.8771, 0.8936] | 0.8922 [0.8856, 0.8980] |
| CDAN | 0.8951 [0.8923, 0.8978] | 0.8955 [0.8910, 0.8994] |
| DRIFT-CCRA | **0.9499 [0.9474, 0.9528]** | **0.9589 [0.9577, 0.9602]** |

DRIFT-CCRA exceeded the RF baseline in all ten paired seeds for macro-F1 at
both budgets: mean differences were +0.00567 and +0.00505, with Wilcoxon
`p=0.00195` for both. The omnibus Friedman tests across all six methods were
significant at both budgets (`p=1.55e-8` and `p=2.58e-8`). Complete paired
Wilcoxon output is written to `target_calibration_pairwise_wilcoxon.csv`, and
the omnibus results to `target_calibration_friedman.csv`.

These results establish a useful baseline matrix, not automatic Q1 acceptance.
The neural baselines require a second, compute-matched tuning run with a
pre-registered epoch/search budget, early stopping based only on target
calibration data, and an ablation of the DRIFT-CCRA routing and residual terms.

## Full pasted architecture: DRIFT-CCRA v2

`drift_ccra_v2` implements the architectural rationale described in the
manuscript draft. It is separate from the original RF residual prototype so
the earlier results remain reproducible. The v2 model contains:

- variance-ratio routing into stable and drifting feature pathways;
- a stable-path conditional domain discriminator with gradient reversal;
- a drifting-path residual MLP, with the corrected drifting representation
  fused with the stable representation;
- entropy-gated target pseudo-labels for conditional alignment; and
- an optional labeled target anchor. A zero target fraction is genuine
  unsupervised adaptation; non-zero fractions activate the anchor loss.

Run the architecture across the intended label budgets as follows:

```powershell
$py = "C:\Program Files\WindowsApps\OpenAI.CodexPrimaryRuntime.v26-1130-87-0_26.1130.87.0_x64__3k8sg7r9htsxt\dependencies\python\python.exe"
$project = (Get-Location).Path
$env:PYTHONPATH = "$project\src;$project\.runtime_packages;$project\.venv\Lib\site-packages"

& $py -S -u src\q1_iomt_pipeline\run_experiments.py `
  --data-dir-ciciomt2024 "$project\data\raw\CICIoMT2024-Kaggle" `
  --data-dir-uia-iot "$project\data\raw\UIA-IOT-IDS-v2" `
  --seeds 42-51 --epochs 40 --skip-neural --skip-xai `
  --cross-domain-scaling source_minmax --only-target-calibration `
  --target-calibration-fractions 0,0.001,0.01,0.05 `
  --target-calibration-models drift_ccra_v2 `
  --max-source-train-per-class 10000 `
  --output results\q1_iomt_drift_ccra_v2_full
```

Each v2 result records the stable/drifting feature counts, target confidence
gate fraction, and target anchor rows. The current implementation is binary
IoMT intrusion detection because the cross-domain split maps labels to benign
versus attack; a six-class version requires class-preserving source/target
label harmonization before it can support the six-class claims in the draft.
