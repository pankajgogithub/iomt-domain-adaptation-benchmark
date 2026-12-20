# Manuscript audit

## Verified claims retained

- Transfer direction: UIA-IOT-IDS v2 to CICIoMT2024.
- Binary benign/attack task with 44 shared features.
- Ten-row, stride-ten within-file flow-row proxy windows with mean aggregation.
- Source-training min--max scaling, 10,000 source rows per class, and untouched target test.
- Classical six-method matrix: 120 rows, six models, two target-label budgets, ten seeds.
- Classical `drift_ccra` macro-F1: 0.9499 at 1% and 0.9589 at 5%.
- Classical random-forest macro-F1: 0.9442 at 1% and 0.9539 at 5%.
- Paired `drift_ccra` minus random-forest macro-F1: +0.0056746 and +0.0050503; Wilcoxon p=0.001953125 at both budgets; 10/10 paired wins.
- Completed compute-matched neural benchmark: 80 rows, four models, ten seeds, 40 epochs, 1% and 5% target calibration, source-minmax scaling, and mini-batched target-anchor updates.
- Matched neural macro-F1 at 1%: MMD 0.8993, DANN 0.8940, CDAN 0.8925, and `drift_ccra_v2` 0.9014. At 5%: MMD 0.8848, DANN 0.9095, CDAN 0.9137, and v2 0.9074.
- Matched v2 is significantly above MMD, DANN, and CDAN at 1% under the paired tests (p=0.019531, 0.001953, and 0.001953); at 5%, it is not significantly different from CDAN or MMD (p=0.556641 and 0.375000).
- Reverse classical transfer (CICIoMT2024 -> UIA-IOT-IDS v2) yields `drift_ccra` 0.9953/0.9975 versus RF 0.9944/0.9969 at 1%/5%, but the paired p-values are 0.322266 and 0.105469.
- Consolidated v2: 40 unique rows, ten seeds, four budgets. Macro-F1 means are 0.3118, 0.9282, 0.9514, and 0.9514 at 0%, 0.1%, 1%, and 5%.

## Exploratory architecture audit: DAG-FRB

- Implemented a separate dynamic class-conditional anchor-guided soft-routing candidate (DAG-FRB), rather than silently changing the reported v2 model.
- Evaluated 20 rows with the same source/target direction, source-min--max scaling, 10,000 source rows per class, 40 epochs, untouched target test, ten seeds (42--51), and 1%/5% target calibration budgets.
- DAG-FRB macro-F1 means were 0.9003 at 1% and 0.9118 at 5%, compared with 0.9014 and 0.9074 for static `drift_ccra_v2` in the matched benchmark.
- Paired DAG-FRB minus static-v2 differences were -0.001108 (exact Wilcoxon p=0.232421875) at 1% and +0.004389 (p=0.6953125) at 5%; neither is significant.
- DAG-FRB is therefore rejected as a publishable architectural improvement. No novelty or superiority claim is made from this exploratory variant; its results are retained as a negative result for auditability.

## Corrections made to the pasted NotebookLM draft

1. `drift_ccra` and `drift_ccra_v2` are separate implementations and are no
   longer presented as one continuous model.
2. The draft's “10-packet window” wording is replaced with “10 flow rows,
   stride 10, mean aggregation,” matching the loader metadata.
3. Balanced accuracy, MCC, and PR-AUC are included for v2 because they are in
   the archived checkpoint and resume CSV. They are no longer called
   unrecorded.
4. “Unsupervised domain adaptation fails completely” is replaced with the
   narrower, evidence-supported statement that the zero-label v2 run performs
   poorly.
5. The classical matrix's five-epoch neural baselines are explicitly marked as
   not compute-matched to the 40-epoch v2 run. The new 80-row matched neural
   benchmark is stored separately and is the primary neural head-to-head result.
6. The v2 ten-seed provenance is documented: archived checkpoint records for
   seeds 42--43 plus the resume CSV for seeds 44--51, deduplicated by
   seed/fraction.
7. The entropy gate is described accurately: the implementation uses the hard
   gate when confident target examples exist and falls back to an unmasked
   target loss for an empty gate.
8. The paper does not claim firstness, universal superiority, zero-shot
   success, hardware readiness, or component-level causality.
9. The dynamic routing modification was implemented and tested, but excluded
   from the main method because it did not significantly improve static v2 at
   either calibration budget.

## Still required before submission

- Confirm author affiliation and final author list.
- Verify the exact UIA-IOT-IDS v2 dataset citation against the repository's
  downloaded dataset record.
- Run the remaining routing, residual, entropy-gate, and target-anchor
  ablations with a pre-registered tuning budget. The compute-matched neural
  benchmark is complete, and DAG-FRB is documented as a rejected candidate.
- Add reverse transfer, an independent external test contract, calibration
  error, and edge-device latency/memory measurements if deployment claims are
  intended.
- Perform the final IEEE LaTeX Analyzer/PDF check and keep the manuscript under
  the venue's current length rules.
