# Evidence review used for the IEEE Access benchmark draft

SciSpace review thread: `01a2914e-18d2-7442-a13d-3277dbbee5f0`.

The review identified the strongest defensible gap as the lack of a peer-reviewed study that compares DANN, DAN/MMD, CDAN, CORAL, and Random Forest across explicit target-label budgets on shared flow features under leakage-controlled splits while also reporting calibration and latency. This is a benchmark gap, not proof that the current paper is algorithmically first.

Closest verified studies:

- Günay and Yagci, **DEA-IDS**, *Sensors*, 2026, DOI: [10.3390/s26196200](https://doi.org/10.3390/s26196200). Few-shot CICIoT2023-to-CICIoMT2024 transfer; one source-target pair.
- Chizari et al., **Closed-set heterogeneous domain adaptation for IoT intrusion detection**, *Sensors*, 2026, DOI: [10.3390/s26113610](https://doi.org/10.3390/s26113610). Anchor-based budget comparison; Edge-IIoTset rather than IoMT.
- Jin, **Cross-protocol domain gap in IoT intrusion and anomaly detection**, *Sensors*, 2026, DOI: [10.3390/s26041184](https://doi.org/10.3390/s26041184). Reports seed sensitivity and capture-wise degradation for adversarial adaptation.
- Elangovan et al., cross-domain ML intrusion-detection evaluation, *Future Internet*, 2026, DOI: [10.3390/fi18040194](https://doi.org/10.3390/fi18040194).
- Martínez González et al., **Cross-domain generalization strategies for IoT cyberattack detection using flow-based features**, *Internet of Things*, 2026, DOI: [10.1016/j.iot.2026.102044](https://doi.org/10.1016/j.iot.2026.102044).

Method references verified in the review include DANN (Ganin et al., 2016), CORAL (Sun, Feng, and Saenko, 2016), and Random Forest (Breiman, 2001). DAN and CDAN publisher metadata should be checked once more before final submission.

The manuscript uses this review to justify the benchmark framing only. It does not use the review to claim that the current method is novel, edge-ready, calibrated, or externally validated.
