# Threat model & methodology

## What this is
A classifier and evaluation harness for volumetric/application-layer attack
detection, built around imbalance-aware metrics, flash-crowd discrimination, and
drift detection.

## What this is not
- **Not a mitigation system.** It classifies windows; blackholing, scrubbing, and
  rate limiting are someone else's job. It never takes action.
- **Not trained on real traffic.** The bundled simulator demonstrates the method.
  Real deployment requires your own labelled windows, and the numbers will differ.

## Trust boundaries
- **Feature extraction is upstream and trusted.** The classifier consumes aggregated
  window features; if your aggregation is wrong or gameable, so is the output.
- **No network, no packet handling.** This operates on numeric feature vectors.
- **Labels are the trust base.** In particular, mislabelling flash crowds as attacks
  in training teaches the model to block your own launch traffic.

## Limits, stated plainly
- **Synthetic performance is not real performance.** 100% precision/recall on the
  simulator says the pipeline and metrics work, nothing more. Real traffic has
  messier boundaries and label noise.
- **Adaptive adversaries.** An attacker who shapes traffic to look human-completed
  (real sessions, diverse paths, normal packet sizes) at low rate is the hard case
  and will evade a feature-based classifier. This raises cost; it does not prevent.
- **Drift detection is a mean-shift heuristic.** It catches volume/shape growth. It
  will not catch a distribution change that preserves feature means, and it cannot
  tell legitimate growth from a slow-ramp attack — it only says "retrain".
- **Window aggregation hides sub-window bursts.** Short high-intensity attacks
  inside an otherwise normal window may be averaged away; window size is a real
  tuning decision left to the operator.
- **Single-model, linear.** Deliberately simple and inspectable; a production system
  would ensemble and add temporal context.

## Non-goals
- Attack mitigation or traffic engineering.
- Distinguishing attack *type* (this is binary attack/not-attack).
- Real-time performance guarantees.

## Reporting
A flash-crowd shape this classifier flags as an attack is the most valuable bug —
report to **gabejar@usa.com** with the feature vector.
