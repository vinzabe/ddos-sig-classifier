# ddos-sig-classifier

Hybrid (signatures + ML) DDoS classifier that operates on NetFlow-
style records.

The library has zero heavyweight dependencies — the ML classifier is
a pure-Python multinomial logistic regression. The LLM-backed
explainer is optional and falls back to a clear "[explainer
unavailable]" marker when no API is reachable.

## Layout

- `ddos_sig.flows` — `FlowRecord`, `FlowWindow`, and deterministic
  synthetic generators for `benign`, `syn_flood`,
  `udp_amplification`, `dns_amplification`, `http_flood`,
  `slowloris`, `icmp_flood`.
- `ddos_sig.features` — `FlowFeatureExtractor` and the canonical
  20-feature ordering in `FEATURE_NAMES`.
- `ddos_sig.signatures` — `SynFloodSignature`,
  `UdpAmplificationSignature`, `DnsAmplificationSignature`,
  `HttpFloodSignature`, `SlowlorisSignature`, `IcmpFloodSignature`,
  plus `default_signatures()`.
- `ddos_sig.classifier` — `MLClassifier`, `HybridClassifier`,
  `Verdict` (`benign / suspicious / attack`), `AttackVerdict`.
- `ddos_sig.explain` — `AttackExplainer` with a citation guard that
  rejects any sentence mentioning a rule_id, attack label or
  feature name not in the verdict.
- `ddos_sig.cli` — `ddos-sig demo`, `ddos-sig classify`, `ddos-sig
  train`.

## Quick start

```python
from ddos_sig import (
    HybridClassifier, MLClassifier, FlowFeatureExtractor,
    generate_synthetic,
)

ext = FlowFeatureExtractor()
KINDS = ("benign", "syn_flood", "udp_amplification", "http_flood",
         "slowloris", "dns_amplification", "icmp_flood")

# (Optional) train the bundled ML on synthetic windows.
feats, labels = [], []
for kind in KINDS:
    for s in range(15):
        w = generate_synthetic(kind=kind, n=80, seed=s)
        feats.append(ext.transform(w))
        labels.append(kind)
ml = MLClassifier(epochs=80).fit(feats, labels)

hyb = HybridClassifier(ml=ml)
verdict = hyb.evaluate(generate_synthetic(kind="syn_flood", n=120))
print(verdict.verdict, verdict.label, verdict.confidence)
# Verdict.ATTACK syn_flood 0.97
for hit in verdict.signature_hits:
    print(" ", hit.rule_id, hit.label, hit.evidence)
```

## CLI

```sh
python3 -m ddos_sig.cli demo --no-ml
python3 -m ddos_sig.cli classify --kind dns_amplification --format json
python3 -m ddos_sig.cli train --per-kind 20 --epochs 80
```

## LLM explainer

```python
from ddos_sig import AttackExplainer
from ddos_sig.llm_client import LLMClient

report = AttackExplainer(llm=LLMClient(timeout=180.0)).explain(verdict)
print(report.text)             # SOC-friendly explanation
print(report.rejected_sentences)  # anything that violated the guard
```

The guard rejects any sentence mentioning a `DDOS-...-NNN` rule id
that is not present in the verdict, or any underscore-bearing token
that is not a known feature name, attack label, or one of a small
allow-list of generic SOC terms (`rate_limit`, `syn_cookies`, …).

## Tests

```sh
pip install -r requirements.txt
python3 -m pytest tests/ -q              # 162 mocked tests
LLM_LIVE=1 python3 -m pytest tests/test_llm_live.py -q  # 5 live tests
```

## Scope and limits

This project is detection-only. It does not craft, send or replay
any network traffic and does not include a packet capture engine.
The synthetic generators in `ddos_sig.flows` are intentionally bare-
minimum representations of each attack family — enough to drive the
extractor and classifier under test, not enough to be useful as
offensive tooling. See `SECURITY.md` for details.
