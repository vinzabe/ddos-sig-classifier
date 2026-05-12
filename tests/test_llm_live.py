"""LLM_LIVE: 5 tests for AttackExplainer with the real API."""
from __future__ import annotations

import os
import re

import pytest

LIVE = os.environ.get("LLM_LIVE", "0") == "1"
pytestmark = pytest.mark.skipif(not LIVE, reason="LLM_LIVE not set")


class _LiveCache:
    _exp = None

    @classmethod
    def explain(cls):
        if cls._exp is None:
            from ddos_sig import (
                AttackExplainer, HybridClassifier,
                generate_synthetic)
            from ddos_sig.llm_client import LLMClient

            win = generate_synthetic(kind="syn_flood",
                                     n=120, seed=0)
            verdict = HybridClassifier().evaluate(win)
            llm = LLMClient(timeout=180.0)
            cls._exp = AttackExplainer(llm=llm).explain(verdict)
        return cls._exp


def test_live_explain_returns_text():
    exp = _LiveCache.explain()
    assert exp.text and exp.text != ""


def test_live_used_rules_contain_syn():
    exp = _LiveCache.explain()
    assert "DDOS-SYN-001" in exp.used_rules


def test_live_text_mentions_known_rule_or_attack():
    exp = _LiveCache.explain()
    low = exp.text.lower()
    assert ("ddos-syn-001" in low) or ("syn" in low)


def test_live_no_unknown_rule_in_text():
    exp = _LiveCache.explain()
    rules = {m.group(0).upper()
             for m in re.finditer(r"DDOS-[A-Z]+-\d+",
                                  exp.text, flags=re.IGNORECASE)}
    known = {r.upper() for r in exp.used_rules}
    assert rules.issubset(known)


def test_live_response_short_enough():
    exp = _LiveCache.explain()
    assert len(exp.text) < 4000
