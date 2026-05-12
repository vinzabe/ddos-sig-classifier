# Security Policy

## Reporting a Vulnerability

Report privately to **g@abejar.net**. Do not open a public issue.

## Scope

`ddos-sig-classifier` is a defensive DDoS detection layer that
operates on already-collected NetFlow-style records. It:

- extracts numeric features over a `FlowWindow` (rate, src-IP
  entropy, syn-only ratio, amplification ratio, …);
- runs curated signature rules for SYN flood, generic UDP
  amplification, DNS amplification, HTTP flood, Slowloris and ICMP
  flood;
- fuses signature hits with a logistic-regression `MLClassifier` to
  produce a single `AttackVerdict` (`benign / suspicious / attack`).

It does **not** craft, send, replay, or capture any network traffic
itself. The bundled synthetic flow generators exist solely so the
detector can be unit-tested without pcap dependencies. Integrators
are expected to plug the `HybridClassifier.evaluate(window)` call
into their own NetFlow / sFlow / IPFIX collection pipeline.

## Out of Scope

- Bypasses of any one signature: signatures are layered with the ML
  classifier; a bypass of a single threshold is expected. A bypass
  of all signatures **and** the ML for a non-trivially-rare attack
  is in scope.
- Findings that require modifying the citation guard in
  `AttackExplainer` (the LLM is constrained to mention only rule_ids,
  attack labels and feature names that appear in the verdict).
- The synthetic generators in `ddos_sig.flows` — they are not
  attack tooling; their packet sizes and timings are deliberately
  bare-minimum to exercise the feature extractor.
