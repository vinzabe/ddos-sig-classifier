# 2. Never lead with accuracy; report PR-AUC against the random baseline

Date: 2026-08-24
Status: Accepted

## Context
Attack windows are ~1% of traffic. A classifier that always predicts "not an
attack" therefore scores ~99% accuracy while catching nothing. Any write-up that
leads with accuracy on this problem is either uninformed or misleading.

## Decision
- The headline metrics are precision, recall, and PR-AUC (average precision), which
  is the correct summary under heavy imbalance.
- PR-AUC is always printed **next to the random-classifier baseline** (the positive
  rate), because a PR-AUC of 0.05 is excellent when the baseline is 0.01 and
  worthless when it is 0.20.
- Accuracy is exposed only as `misleading_accuracy` (named to discourage use) and
  alongside `never_predict_attack_accuracy`, so the trap is a visible number rather
  than an assertion the reader must trust.
- ROC-AUC is deliberately not the headline: it is optimistic under extreme
  imbalance because the huge true-negative count dominates the false-positive rate.

## Consequences
- The verdict gates on recall and precision, never accuracy.
- `test_misleading_accuracy_is_high_for_a_useless_model` pins the demonstration: a
  never-flag model scores 0.99 accuracy and 0.0 recall in the same assertion.
- Class weighting is on by default and derived from the observed positive rate,
  with `--no-balance` retained specifically to show the failure it prevents.
