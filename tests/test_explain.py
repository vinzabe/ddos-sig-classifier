"""AttackExplainer tests (mocked LLM)."""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from ddos_sig import (
    AttackExplainer,
    HybridClassifier,
    generate_synthetic,
)
from ddos_sig.explain import ExplanationReport, SYSTEM_PROMPT


def _verdict(kind: str = "syn_flood"):
    return HybridClassifier().evaluate(
        generate_synthetic(kind=kind, n=80, seed=0))


def test_rejects_non_verdict():
    with pytest.raises(ValueError):
        AttackExplainer(llm=MagicMock()).explain("oops")


def test_grounded_text_passes_through():
    v = _verdict()
    llm = MagicMock()
    llm.chat_simple.return_value = (
        "DDOS-SYN-001 fired with very high syn_only_ratio. "
        "The verdict is attack and operators should enable syn_cookies. "
        "Investigate top src_ip offenders.")
    rep = AttackExplainer(llm=llm).explain(v)
    assert "DDOS-SYN-001" in rep.text
    assert rep.rejected_sentences == []


def test_unknown_rule_sentence_rejected():
    v = _verdict()
    llm = MagicMock()
    llm.chat_simple.return_value = (
        "DDOS-XXX-999 also matched and is interesting. "
        "DDOS-SYN-001 was the primary trigger.")
    rep = AttackExplainer(llm=llm).explain(v)
    assert "DDOS-XXX-999" not in rep.text
    assert any("DDOS-XXX-999" in s for s in rep.rejected_sentences)


def test_unknown_feature_sentence_rejected():
    v = _verdict()
    llm = MagicMock()
    # syn_only_ratio is in FEATURE_NAMES (allowed); request_velocity_z
    # has an underscore but is not in FEATURE_NAMES (rejected).
    llm.chat_simple.return_value = (
        "request_velocity_z scored very high. "
        "syn_only_ratio was elevated.")
    rep = AttackExplainer(llm=llm).explain(v)
    assert "request_velocity_z" not in rep.text
    assert "syn_only_ratio" in rep.text


def test_passthrough_terms_not_rejected():
    v = _verdict()
    llm = MagicMock()
    llm.chat_simple.return_value = (
        "Apply rate_limit on the offending src_ip. "
        "Enable syn_cookies on the load balancer.")
    rep = AttackExplainer(llm=llm).explain(v)
    assert "rate_limit" in rep.text
    assert "syn_cookies" in rep.text


def test_used_rules_listed():
    v = _verdict()
    llm = MagicMock()
    llm.chat_simple.return_value = "DDOS-SYN-001 triggered."
    rep = AttackExplainer(llm=llm).explain(v)
    assert "DDOS-SYN-001" in rep.used_rules


def test_used_labels_includes_kind():
    v = _verdict("dns_amplification")
    llm = MagicMock()
    llm.chat_simple.return_value = "DDOS-DNSAMP-001 triggered."
    rep = AttackExplainer(llm=llm).explain(v)
    assert "dns_amplification" in rep.used_labels


def test_system_prompt_passed():
    v = _verdict()
    llm = MagicMock()
    llm.chat_simple.return_value = "DDOS-SYN-001 fired."
    AttackExplainer(llm=llm).explain(v)
    kwargs = llm.chat_simple.call_args.kwargs
    assert kwargs["system"] == SYSTEM_PROMPT
    assert "DDOS-SYN-001" in kwargs["prompt"]
    assert kwargs["max_tokens"] == 400


def test_llm_failure_returns_message():
    v = _verdict()
    llm = MagicMock()
    llm.chat_simple.side_effect = RuntimeError("oops")
    rep = AttackExplainer(llm=llm).explain(v)
    assert "explainer unavailable" in rep.text


def test_explanation_report_to_dict():
    rep = ExplanationReport(text="hi", used_rules=["DDOS-SYN-001"])
    d = rep.to_dict()
    assert d["text"] == "hi"
    assert d["used_rules"] == ["DDOS-SYN-001"]


def test_explainer_default_llm_lazy():
    ex = AttackExplainer()
    assert ex._llm is None


def test_empty_response_returns_marker():
    v = _verdict()
    llm = MagicMock()
    llm.chat_simple.return_value = ""
    rep = AttackExplainer(llm=llm).explain(v)
    assert rep.text == ""


def test_benign_verdict_explainer_runs():
    v = HybridClassifier().evaluate(
        generate_synthetic(kind="benign", n=40, seed=0))
    llm = MagicMock()
    llm.chat_simple.return_value = "The verdict is benign."
    rep = AttackExplainer(llm=llm).explain(v)
    assert isinstance(rep, ExplanationReport)


def test_explainer_rejects_made_up_attack_label_not_in_known_set():
    v = _verdict()
    llm = MagicMock()
    # 'banana_split' is not a known attack label OR feature.
    llm.chat_simple.return_value = (
        "DDOS-SYN-001 fired. The banana_split heuristic agrees.")
    rep = AttackExplainer(llm=llm).explain(v)
    assert "banana_split" not in rep.text


def test_known_label_passthrough_for_unrelated_attack():
    v = _verdict("syn_flood")
    llm = MagicMock()
    # 'icmp_flood' is in the standard label set even though no
    # icmp_flood signature fired here — should not be rejected.
    llm.chat_simple.return_value = (
        "This is not icmp_flood, it's a SYN flood.")
    rep = AttackExplainer(llm=llm).explain(v)
    assert "icmp_flood" in rep.text


def test_used_rules_sorted_unique():
    v = _verdict()
    llm = MagicMock()
    llm.chat_simple.return_value = "DDOS-SYN-001 fired."
    rep = AttackExplainer(llm=llm).explain(v)
    assert rep.used_rules == sorted(set(rep.used_rules))


def test_raw_response_preserved():
    v = _verdict()
    llm = MagicMock()
    llm.chat_simple.return_value = "DDOS-SYN-001 fired."
    rep = AttackExplainer(llm=llm).explain(v)
    assert rep.raw_response == "DDOS-SYN-001 fired."
