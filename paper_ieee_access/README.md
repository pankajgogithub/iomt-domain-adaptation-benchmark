# IEEE Access benchmark manuscript package

Public reproducibility repository: https://github.com/pankajgogithub/iomt-domain-adaptation-benchmark

This folder contains the current 11-page IEEEtran manuscript draft for:

**On the Limits and Efficiency of Domain Adaptation for Tabular IoMT Intrusion Detection Under Sparse Target Labels**

## Main files

- `manuscript_ieee_access.tex` and `manuscript_ieee_access.pdf` — local author
  copies of the manuscript source and compiled PDF; these are not published
  in the GitHub repository.
- `figures/*.tex` — reproducible TikZ/PGFPlots pipeline, curves, baselines, paired gain, and metric graphs.
- `*_summary.csv` and `*_macro_f1.csv` — numerical inputs used by the tables and graphs.
- `generate_paper_assets.py` — deterministic asset regeneration script.

## Compile

From `research_implementation`:

```powershell
$py = "C:\Program Files\WindowsApps\OpenAI.CodexPrimaryRuntime.v26-1130-87-0_x64__3k8sg7r9htsxt\dependencies\python\python.exe"
& $py -S paper_ieee_access\generate_paper_assets.py
Set-Location paper_ieee_access
tectonic manuscript_ieee_access.tex
```

The checked PDF compiles successfully to 11 letter-size IEEEtran pages. Tectonic may emit underfull-box warnings; there are no unresolved citation or reference warnings in the compiled log.

## Evidence boundary

The paper is an empirical benchmark, not a claim of universal architectural novelty. It keeps the classical residual adapter, archived neural label-budget curve, and compute-matched neural benchmark separate. It explicitly reports the missing component ablations, target-only controls, calibration, hardware latency, reverse neural transfer, and independent-site evaluation as follow-up requirements.

Before submission, confirm the author metadata, IEEE Access template/version, current reference metadata, and any required data/code availability statement.
