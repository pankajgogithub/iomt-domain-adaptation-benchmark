# Domain-adaptation literature review for IoMT IDS

## Scope and conclusion

This review was prepared on 13 December 2026 for the UIA-IOT-IDS-v2 to
CICIoMT2024 transfer setting. It distinguishes algorithmic novelty from an
evaluation contribution. The current evidence supports DRIFT-CCRA as a
testable candidate method, but not as an automatically original invention:
recent IoT/IoMT papers already combine drift analysis, few-shot target labels,
feature selection, adversarial alignment, and leakage-aware evaluation.

The defensible claim is therefore narrower: DRIFT-CCRA contributes a
drift-gated, class-conditional residual correction that preserves a validated
source-feature classifier, and it is evaluated under a fixed target-label
budget with untouched target testing. A formal novelty claim still requires a
database-level search in IEEE Xplore, Scopus, Web of Science, ACM DL, and
Google Scholar using the final method name and equations.

## Established adaptation families

### Marginal and moment alignment

CORAL aligns second-order source and target statistics. It is simple,
label-free, and an appropriate classical baseline for tabular traffic. MMD
aligns kernel mean embeddings and is commonly used as a discrepancy loss. The
IoT literature explicitly treats CORAL and MMD as classical alignment
baselines, including under leakage-aware cross-protocol evaluation.

### Adversarial alignment

DANN uses a gradient-reversal domain discriminator to learn features that are
predictive for the source task but difficult to distinguish by domain. The
original formulation uses labeled source data and unlabeled target data:
[Ganin et al., JMLR 2016](https://jmlr.csail.mit.edu/papers/v17/15-239.html).

CDAN conditions the domain discriminator on feature/class-prediction
interactions and adds entropy conditioning, addressing the multimodal failure
mode of unconditional adversarial alignment:
[Long et al., NeurIPS 2018](https://proceedings.neurips.cc/paper/2018/hash/ab88b15733f543179858600245108dd8-Abstract.html).

JAN aligns joint distributions across layers using JMMD:
[Long et al., ICML 2017](https://proceedings.mlr.press/v70/long17a.html).
JAN is relevant as a stronger joint-distribution comparator, although it is
not yet implemented in this package.

### Few-shot and conditional adaptation

Target calibration, pseudo-labeling, prototype alignment, class-conditional
MMD, and target-only fine-tuning all use target information beyond pure UDA.
They must be evaluated under an explicit label budget and must never use
target-test labels for training, model selection, thresholding, or feature
alignment.

## IoT/IoMT-specific novelty audit

Recent work means the following claims are not sufficient by themselves:

| Possible claim | Novelty risk | Required distinction |
|---|---|---|
| “We perform cross-domain IoT IDS” | High | Use multiple source-target directions and a fixed shift protocol. |
| “We use CORAL/MMD/DANN” | None | These are established baselines, not the contribution. |
| “We use few-shot target labels” | High | Compare exact label budgets and target-only controls. |
| “We use drift-aware features” | High | Recent IoT/IoMT work already reports drift-aware selection and few-shot adaptation. |
| “We use leakage-safe repeated testing” | Medium/high | Recent IoT HDA benchmarks already use fixed contracts and 20-seed testing. |
| “We route stable and drifting features into residual correction paths” | Candidate | Define the routing equation, ablate each gate, and compare against conditional alignment. |

A recent cross-protocol IoT study compares CORAL, MMD, and DANN and reports
that adversarial methods can be seed-sensitive and non-monotonic under strict
capture-wise evaluation:
[Jin, Sensors 2026](https://www.mdpi.com/1424-8220/26/4/1184).

A recent heterogeneous IoT benchmark uses representation contracts, CORAL and
target-only anchors, few-shot target ratios, and twenty-seed paired tests:
[Closed-set HDA benchmark](https://pmc.ncbi.nlm.nih.gov/articles/PMC13259081/).

A 2026 multi-source study proposes MMD-weighted source ensembles rather than
explicit feature alignment, so “MMD for IoT transfer” is also not a new claim:
[MMD-weighted IoT ensemble](https://www.nature.com/articles/s41598-026-75843-z).

Most importantly, a recent IoT-to-IoMT study reports drift-aware feature
selection and few-shot adaptation with CORAL comparison:
[DEA-IDS](https://www.mdpi.com/1424-8220/26/19/6200).
DRIFT-CCRA must therefore be positioned as residual correction and
class-conditional routing, not simply as “drift-aware few-shot adaptation.”

## DRIFT-CCRA distinction

The implemented method has four testable components:

1. Estimate a soft feature drift gate from source-training and target-training
   standardized mean shifts.
2. Estimate class-conditional target residual prototypes from labeled target
   calibration rows only.
3. Apply the residual correction to the target input through a confidence gate.
4. Preserve the original source-feature RF path and blend the adapted
   prediction conservatively, reducing negative transfer.

The method is not claimed to align all domains globally. Its hypothesis is
that high-drift variables should be corrected conditionally while the source
classifier's stable path should remain intact. The hypothesis is falsifiable:
if global alignment, target calibration, or the residual gate performs as well
or better, DRIFT-CCRA has no algorithmic advantage.

## Required comparison matrix

All methods must use identical chronological within-file splits, feature
harmonization, source-only scaling, class cap, target-label budgets, seeds,
and untouched target-test rows.

| ID | Method | Information used | Role |
|---|---|---|---|
| B0 | Source-only RF | Labeled source | Zero-shot negative control |
| B1 | Target-only RF | Same target label budget | Label-budget anchor |
| B2 | Target-calibrated RF | Labeled source + target calibration | Current practical baseline |
| B3 | CORAL-RF | Unlabeled target + calibration | Second-order alignment |
| B4 | MMD adapter | Unlabeled target + calibration | Kernel mean alignment |
| B5 | DANN | Unlabeled target + calibration | Unconditional adversarial alignment |
| B6 | CDAN | Unlabeled target + calibration | Conditional adversarial alignment |
| B7 | DRIFT-CCRA | Unlabeled target + calibration | Proposed method |
| B8 | Oracle target RF | All target-training labels | Upper-bound reference, never model selection |

Use label budgets 0%, 0.1%, 1%, 5%, and 10%, with at least ten seeds. Primary
metrics are macro-F1, MCC, balanced accuracy, PR-AUC, attack recall, benign
false-positive rate, expected calibration error, and inference latency.
Report paired seed differences against B2 and B3, bootstrap confidence
intervals, Wilcoxon p-values, and an ablation table:

- no drift gate;
- global rather than class-conditional residuals;
- no confidence weighting;
- no target calibration;
- no residual correction;
- no CORAL/MMD/adversarial alignment;
- reverse transfer direction.

## Current implementation status

Implemented and smoke-tested:

- RF baseline;
- CORAL-RF;
- MMD neural adapter;
- DANN neural adapter with gradient reversal;
- CDAN neural adapter with feature/prediction conditioning;
- DRIFT-CCRA;
- checkpointed target-calibration evaluation and paired comparison output.

The current runtime uses the CPU PyTorch package from the project virtual
environment when its site-packages directory is included in `PYTHONPATH`.
Neural results must record device, epochs, adaptation-row cap, and seed.

## DRIFT-CCRA v2 implementation status

The manuscript architecture is implemented as `drift_ccra_v2`, alongside the
original RF residual prototype. The v2 implementation includes the following
components:

1. A variance-ratio router partitions the harmonized feature vector into
   stable and drifting subsets using
   `|mu_source - mu_target| / (sigma_source + sigma_target + epsilon)`.
2. The stable pathway is encoded separately and aligned with a conditional
   domain discriminator through a gradient-reversal layer.
3. The drifting pathway passes through a residual MLP, and the corrected
   drifting representation is fused with the stable representation.
4. Target pseudo-label entropy produces a confidence gate. Only confident
   target examples contribute to the target side of the conditional domain
   loss.
5. A labeled target calibration set contributes an anchor classification loss.
   With a zero calibration fraction, the adapter performs genuine
   unsupervised adaptation; with non-zero fractions, it is explicitly
   semi-supervised.

The code records routing counts, confidence-gate fractions, target-anchor
rows, device, and training history. The current cross-domain task is binary
because `make_cross_domain_split` maps labels to benign versus attack. The
six-class claims in the draft require a separate class-preserving transfer
protocol and should not be inferred from the current binary experiment.

## Completed six-method matrix

The full UIA-IOT-IDS v2 to CICIoMT2024 target-calibration matrix completed with
120 rows: six methods, two target-label budgets (1% and 5%), and ten seeds
(42--51). The run used the real datasets, 44 shared features, chronological
within-file windows, source-minimum/max scaling, a 10,000-per-class source cap,
10 RF trees, and five CPU epochs for the neural adapters. The generated
artifacts are in
`results/q1_iomt_full_da_matrix_cap10k_trees10_epochs5_10seeds`.

The macro-F1 means were:

| Method | 1% target labels | 5% target labels |
|---|---:|---:|
| RF | 0.9442 | 0.9539 |
| CORAL-RF | 0.9436 | 0.9517 |
| MMD | 0.8968 | 0.8990 |
| DANN | 0.8862 | 0.8922 |
| CDAN | 0.8951 | 0.8955 |
| DRIFT-CCRA | **0.9499** | **0.9589** |

DRIFT-CCRA improved over RF in all ten paired seeds for macro-F1, with mean
paired differences of +0.00567 and +0.00505 and Wilcoxon p=0.00195 at the 1%
and 5% budgets respectively. The six-method Friedman tests were significant at
both budgets (p=1.55e-8 and p=2.58e-8). These are evidence for a promising
candidate method, not proof of publication-level novelty or universal
superiority: the neural baselines need a compute-matched tuning run, and the
method still needs routing/residual ablations, reverse transfer direction,
additional target budgets, calibration/latency metrics, and an independent
external test contract.
