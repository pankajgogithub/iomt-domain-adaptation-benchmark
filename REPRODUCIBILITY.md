# Reproducibility package

Repository: <https://github.com/pankajgogithub/iomt-domain-adaptation-benchmark>

This repository contains the source code, configuration files, verified result
artifacts, manuscript source, figure source, and paper-generation instructions
for the IoMT cross-domain benchmark.

## What is included

- `src/` — data loading, model, experiment, and audit code.
- `configs/` and `requirements.txt` — configuration and dependency ranges.
- `results/` — the verified forward matrix, reverse-direction check, and
  archived v2 calibration artifacts used by the manuscript.
- `paper_ieee_access/` — bibliography, figures, CSV inputs, and manuscript
  audit files. The manuscript PDF and LaTeX source are intentionally kept
  locally by the author and are not published in this repository.
- `data/README.md` and `data/source_registry.json` — dataset provenance and
  expected local data layout.
- `METRIC_DEFINITIONS.md` — exact meaning of the historical `pr_auc` field and
  its interpretation boundary.

## Dataset policy

Raw datasets and downloaded archives are intentionally excluded. UIA-IOT-IDS v2
and CICIoMT2024 must be obtained from their official or documented hosts and
placed under `data/raw/` according to the paths described in `data/README.md`.
This avoids redistributing externally hosted data and keeps the repository
within practical GitHub size limits.

Local virtual environments, runtime packages, caches, wheels, and unrelated
intermediate outputs are also excluded.

## Rebuild the paper

From the repository root, install the dependencies in `requirements.txt`, make
the two datasets available under `data/raw/`, and run:

```powershell
python -m pip install -r requirements.txt
python paper_ieee_access\generate_paper_assets.py
Set-Location paper_ieee_access
tectonic manuscript_ieee_access.tex
```

The committed CSV and JSON artifacts are the audit trail for the reported
tables and figures. The manuscript separates the classical matrix, the
four-model 40-epoch neural benchmark, the archived v2 calibration curve, and
the reverse-direction check; these packages should not be pooled.
