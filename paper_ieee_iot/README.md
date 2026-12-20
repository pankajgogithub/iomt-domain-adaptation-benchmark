# IEEE IoT Journal paper package

This folder contains the corrected LaTeX manuscript and figures for the
UIA-IOT-IDS v2 to CICIoMT2024 transfer study. It follows the IEEE IoT Journal
double-column `IEEEtran` format. The journal guidance limits the abstract to
150--250 words and states that manuscripts over eight pages incur mandatory
over-length charges; the final submission must still be checked against the
current venue instructions.

## Files

- `manuscript_ieee_iot.tex` — corrected manuscript draft.
- `generate_paper_assets.py` — deterministic consolidation and figure-source generator.
- `verified_v2_10seed.csv` — deduplicated v2 records for seeds 42--51.
- `verified_v2_10seed_summary.csv` — v2 means and 95% normal-approximation intervals.
- `classical_matrix_summary.csv` — metrics and bootstrap intervals from the six-method matrix.
- `classical_baseline_macro_f1.csv` — plotting data for the six-method macro-F1 graph.
- `drift_vs_rf_paired_macro_f1.csv` — paired differences and Wilcoxon results.
- `figures/*.tex` — TikZ/PGFPlots figures included by the manuscript.

## Rebuild the verified assets

From `research_implementation`:

```powershell
$py = "C:\Program Files\WindowsApps\OpenAI.CodexPrimaryRuntime.v26-1130-87-0_26.1130.87.0_x64__3k8sg7r9htsxt\dependencies\python\python.exe"
& $py -S paper_ieee_iot\generate_paper_assets.py
```

The v2 consolidation reads the archived checkpoint for seeds 42--43 and the
resume CSV for seeds 44--51. It removes byte-identical duplicate records by
`(seed, calibration_fraction)` and therefore produces 40 rows.

## Compile

If `tectonic` has the required IEEEtran, TikZ, and PGFPlots packages available:

```powershell
Set-Location "D:\Reserch Work\IoT\research_implementation\paper_ieee_iot"
tectonic manuscript_ieee_iot.tex
```

Otherwise, open `manuscript_ieee_iot.tex` in Overleaf and select the IEEE
journal template. IEEE's official template selector and IoT Journal guidance
should be checked immediately before submission.

## Corrections applied

1. Classical `drift_ccra` and neural `drift_ccra_v2` are separated throughout.
2. Ten-row windows are described as within-file flow-row proxies, not packets.
3. Balanced accuracy, MCC, and PR-AUC are reported where present in the local
   result files; they are not incorrectly marked as unrecorded.
4. The zero-label v2 result is described as poor, not as proof that all
   unsupervised adaptation fails.
5. The v2 10-seed provenance and duplicate-record handling are stated.
6. The five-epoch neural baseline matrix is explicitly marked as not
   compute-matched to the 40-epoch v2 run.
7. Missing ablations, reverse transfer, external testing, calibration error,
   and hardware measurements remain explicit limitations.
