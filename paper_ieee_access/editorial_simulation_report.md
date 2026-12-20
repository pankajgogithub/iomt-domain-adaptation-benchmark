# IEEE Access editorial simulation

## Simulated decision

**Major revision, bordering on reject if the evidence boundaries are not enforced.**

Both independent audits converged on the same assessment. The manuscript contains a defensible empirical benchmark, but it does not yet justify a claim of architectural novelty, universal domain-adaptation superiority, edge readiness, or external-site generalization.

## Strengths recognized by both audits

- UIA-IOT-IDS v2 to CICIoMT2024 is a clearly specified transfer direction.
- Source-training-only scaling and an untouched target-test partition are stated explicitly.
- Ten seeds, target-label budgets, confidence intervals, paired tests, and reverse classical transfer are reported.
- The negative zero-label result and reverse-direction result are retained rather than hidden.
- The four-model 40-epoch neural comparison is separated from the exploratory five-epoch classical matrix.
- The paper now has 35 peer-reviewed papers plus one dataset record, with an explicit quartile caveat.

## Major revision items applied

1. Meta-editorial language was rewritten as direct scholarly prose.
2. “Compute-matched” was restricted to the four-model neural comparison; the five-epoch classical matrix is explicitly not pooled with it.
3. Novelty wording now states that the mechanisms are a synthesis and that component-level causal claims require ablations.
4. The failed T-DBMA pilot is described as a bounded development result, not evidence of a CDAN superiority claim.
5. The discussion now distinguishes measured performance from deployment readiness.
6. An AI-use acknowledgement was added, consistent with the current IEEE Access submission guidance.

## Essential revisions before submission

- Add the authors' real IEEE biographies; these cannot be generated safely from the available project files.
- Verify every recent DOI, publication status, and Scopus/JCR quartile using the institution's current database access. Quartile is not asserted in the manuscript because it varies by database, category, and year.
- If the paper claims that a component causes an improvement, run the planned component ablations. Without them, retain benchmark framing.
- Add target-only controls, calibration/error-risk metrics, and hardware cost measurements only if the paper is to make deployment or resource-efficiency claims.

## Optional strengthening experiments

Reverse-direction neural transfer, leave-one-file/device evaluation, 0.1% and 10% budgets, 20-seed replication, reliability diagrams, Brier score, and inference-memory profiling.

## Final reviewer-facing position

The safest submission category is an empirical Research Article or benchmark-oriented Applied Research paper. The central claim should be: under a leakage-controlled UIA-IOT-IDS v2 to CICIoMT2024 contract, target-label budget and transfer direction materially change the relative performance of classical and neural adaptation methods. Stronger claims remain future tests, not current findings.
