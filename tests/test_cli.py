import json

import pytest

from ddossig.cli import EXIT_FAIL, EXIT_OK, main


def test_evaluate_passes(capsys):
    assert main(["evaluate", "--n", "3000"]) == EXIT_OK
    out = capsys.readouterr().out
    assert "PR-AUC" in out and "NEVER flags" in out


def test_evaluate_json_has_honest_metrics(capsys):
    main(["evaluate", "--n", "3000", "--json"])
    d = json.loads(capsys.readouterr().out)
    assert d["pr_auc"] > d["random_baseline_precision"]
    assert d["never_predict_attack_accuracy"] > 0.95
    assert "flash_crowd_false_positives" in d


def test_impossible_threshold_fails(capsys):
    assert main(["evaluate", "--n", "2000", "--min-recall", "1.01"]) == EXIT_FAIL


def test_drift_reports(capsys):
    main(["drift", "--n", "2000"])
    out = capsys.readouterr().out
    assert "drift vs training distribution" in out


def test_drift_json(capsys):
    main(["drift", "--n", "2000", "--json"])
    d = json.loads(capsys.readouterr().out)
    assert d["drift_after_4x_growth"] > d["drift_same_distribution"]


def test_version():
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0
