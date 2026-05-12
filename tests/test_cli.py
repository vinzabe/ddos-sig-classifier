"""CLI tests."""
from __future__ import annotations

import json

import pytest

from ddos_sig.cli import build_parser, main


def test_parser_demo():
    args = build_parser().parse_args(["demo", "--no-ml"])
    assert args.cmd == "demo"


def test_parser_classify_requires_kind():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["classify"])


def test_parser_train_defaults():
    args = build_parser().parse_args(["train"])
    assert args.per_kind == 20


def test_main_requires_subcommand():
    with pytest.raises(SystemExit):
        main([])


def test_main_demo_no_ml_text(capsys):
    rc = main(["demo", "--no-ml", "--n", "60"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "syn_flood" in out
    assert "DDOS-SYN-001" in out


def test_main_demo_no_ml_json(capsys):
    rc = main(["demo", "--no-ml", "--n", "60", "--format", "json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert isinstance(payload, list)
    assert any(d["label"] == "syn_flood" for d in payload)


def test_main_classify_syn_flood_text(capsys):
    rc = main(["classify", "--kind", "syn_flood", "--n", "60"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "syn_flood" in out
    assert "DDOS-SYN-001" in out


def test_main_classify_benign_text(capsys):
    rc = main(["classify", "--kind", "benign", "--n", "40"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "benign" in out


def test_main_classify_json(capsys):
    rc = main(["classify", "--kind", "icmp_flood", "--n", "40",
               "--format", "json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["label"] == "icmp_flood"


def test_main_classify_rejects_unknown_kind(capsys):
    with pytest.raises(SystemExit):
        main(["classify", "--kind", "totally-not-a-thing"])


def test_main_train_prints_accuracy(capsys):
    rc = main(["train", "--per-kind", "5", "--n", "40",
               "--epochs", "20"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "train_acc" in out


def test_main_demo_with_ml(capsys):
    rc = main(["demo", "--n", "40"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "syn_flood" in out
