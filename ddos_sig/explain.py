"""LLM-driven explanation of an :class:`AttackVerdict`.

The explainer:

- shows the LLM the structured verdict JSON;
- accepts only sentences that mention the verdict label, an actual
  rule_id from the hits, or a feature name from
  :data:`FEATURE_NAMES`. Anything else is rejected.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field

from .classifier import AttackVerdict
from .features import FEATURE_NAMES
from .llm_client import LLMClient


SYSTEM_PROMPT = (
    "You are a network-defense analyst. You will receive a JSON "
    "verdict for a flow window with: verdict, label, confidence, "
    "ml_label / ml_confidence, signature_hits (rule_id, label, "
    "evidence), and a feature_summary. Write 3-6 sentences explaining "
    "WHY this verdict was reached and what mitigation the SOC should "
    "apply. ONLY mention rule_ids, attack labels, and feature names "
    "that appear in the verdict. Do NOT invent rule ids, labels or "
    "feature names. Be concise and technical."
)

_RULE_RE = re.compile(r"DDOS-[A-Z]+-\d+", re.IGNORECASE)
_FEATURE_RE = re.compile(r"[a-z][a-z0-9_]+_[a-z0-9_]+", re.IGNORECASE)
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")

_KNOWN_LABELS: set[str] = {
    "benign", "syn_flood", "udp_amplification",
    "dns_amplification", "http_flood", "slowloris",
    "icmp_flood", "suspicious", "attack",
}


@dataclass
class ExplanationReport:
    text: str
    rejected_sentences: list[str] = field(default_factory=list)
    used_rules: list[str] = field(default_factory=list)
    used_labels: list[str] = field(default_factory=list)
    raw_response: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


class AttackExplainer:
    def __init__(self, llm: LLMClient | None = None, *,
                 system_prompt: str = SYSTEM_PROMPT) -> None:
        self._llm = llm
        self.system_prompt = system_prompt

    @property
    def llm(self) -> LLMClient:
        if self._llm is None:
            self._llm = LLMClient(timeout=180.0)
        return self._llm

    # ------------------------------------------------------- public
    def explain(self, verdict: AttackVerdict) -> ExplanationReport:
        if not isinstance(verdict, AttackVerdict):
            raise ValueError("verdict must be an AttackVerdict")
        rules = sorted({h.rule_id for h in verdict.signature_hits})
        labels = sorted(
            {verdict.label, verdict.verdict.value}
            | {h.label for h in verdict.signature_hits}
            | ({verdict.ml_label} if verdict.ml_label else set()))
        labels = [lbl for lbl in labels if lbl]
        payload = {
            "verdict": verdict.verdict.value,
            "label": verdict.label,
            "confidence": verdict.confidence,
            "ml_label": verdict.ml_label,
            "ml_confidence": verdict.ml_confidence,
            "signature_hits": [h.to_dict()
                               for h in verdict.signature_hits],
            "feature_summary": verdict.feature_summary,
            "reason": verdict.reason,
        }
        prompt = ("Verdict:\n```json\n"
                  + json.dumps(payload, indent=2, sort_keys=True)
                  + "\n```")
        try:
            raw = self.llm.chat_simple(
                prompt=prompt, system=self.system_prompt,
                max_tokens=400, temperature=0.2)
        except Exception as exc:
            return ExplanationReport(
                text=f"[explainer unavailable: {exc.__class__.__name__}]",
                used_rules=rules, used_labels=labels)
        cleaned, rejected = self._guard(raw, rules, labels)
        return ExplanationReport(
            text=cleaned, rejected_sentences=rejected,
            used_rules=rules, used_labels=labels, raw_response=raw)

    # -------------------------------------------------------- guard
    def _guard(self, raw: str, rules: list[str],
               labels: list[str]) -> tuple[str, list[str]]:
        if not raw:
            return "", []
        known_rules = {r.upper() for r in rules}
        # Allow any label from the verdict OR any of the *standard*
        # attack labels (so the LLM can say "this is not slowloris,
        # it's a SYN flood" without being rejected).
        known_labels = set(labels) | _KNOWN_LABELS
        known_features = set(FEATURE_NAMES)
        sentences = _SENT_SPLIT.split(raw.strip())
        kept, rejected = [], []
        for s in sentences:
            bad = False
            for m in _RULE_RE.finditer(s):
                if m.group(0).upper() not in known_rules:
                    bad = True
                    break
            if not bad:
                for m in _FEATURE_RE.finditer(s):
                    tok = m.group(0).lower()
                    if "_" not in tok:
                        continue
                    if tok in known_features:
                        continue
                    if tok in known_labels:
                        continue
                    if tok in _GENERIC_PASSTHROUGH:
                        continue
                    bad = True
                    break
            if bad:
                rejected.append(s)
            else:
                kept.append(s)
        text = " ".join(kept).strip()
        if not text:
            text = "[no grounded sentences produced]"
        return text, rejected


_GENERIC_PASSTHROUGH = {
    "feature_summary", "ml_label", "ml_confidence",
    "signature_hits", "rule_id", "src_ip", "dst_ip",
    "src_port", "dst_port", "rate_limit", "rate_limiting",
    "syn_cookies", "syn_proxy",
}
