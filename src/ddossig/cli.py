"""CLI: train and evaluate on simulated traffic, with honest metrics.

Exit codes: 0 metrics meet thresholds, 2 below threshold (or drift detected),
1 error.
"""
from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .classifier import Classifier
from .metrics import baseline_precision, confusion, never_predict_attack_accuracy, pr_auc
from .simulate import drifted_dataset, make_dataset

EXIT_OK, EXIT_ERROR, EXIT_FAIL = 0, 1, 2


def _fit_and_eval(n: int, seed: int, balance: bool, threshold: float):  # type: ignore[no-untyped-def]
    X, y, kinds = make_dataset(n, seed=seed)
    cut = int(0.7 * len(X))
    clf = Classifier(balance_classes=balance).fit(X[:cut], y[:cut])
    scores = clf.score(X[cut:])
    preds = (scores >= threshold).astype(int)
    m = confusion(y[cut:], preds)
    return clf, m, pr_auc(y[cut:], scores), baseline_precision(y[cut:]), \
        X[cut:], y[cut:], kinds[cut:]


def cmd_evaluate(a: argparse.Namespace) -> int:
    clf, m, ap, base, Xte, yte, kinds = _fit_and_eval(
        a.n, a.seed, not a.no_balance, a.threshold)

    # how many flash-crowd windows were wrongly called attacks?
    flash_idx = [i for i, k in enumerate(kinds) if k == "flash"]
    flash_fp = 0
    if flash_idx:
        flash_preds = clf.predict(Xte[flash_idx], a.threshold)
        flash_fp = int(flash_preds.sum())

    never_acc = never_predict_attack_accuracy(yte)
    ok = (m.recall >= a.min_recall and m.precision >= a.min_precision)
    if a.json:
        print(json.dumps({
            "positive_rate": round(base, 5),
            "precision": round(m.precision, 4),
            "recall": round(m.recall, 4),
            "f1": round(m.f1, 4),
            "pr_auc": round(ap, 4),
            "random_baseline_precision": round(base, 5),
            "misleading_accuracy": round(m.misleading_accuracy, 5),
            "never_predict_attack_accuracy": round(never_acc, 5),
            "false_positive_rate": round(m.false_positive_rate, 5),
            "flash_crowd_windows": len(flash_idx),
            "flash_crowd_false_positives": flash_fp,
            "class_balancing": not a.no_balance,
            "passed": ok}, indent=2))
    else:
        print(f"attack windows: {base:.2%} of the test set "
              "(this is why accuracy is useless)\n")
        print(f"  precision  {m.precision:>7.1%}")
        print(f"  recall     {m.recall:>7.1%}")
        print(f"  PR-AUC     {ap:>7.3f}   (random baseline {base:.3f})")
        print(f"  FP rate    {m.false_positive_rate:>7.3%}")
        print(f"\n  our accuracy                {m.misleading_accuracy:.2%}")
        print(f"  a model that NEVER flags:   {never_acc:.2%}"
              "   ← why accuracy is not a metric here")
        print(f"\n  flash-crowd windows: {len(flash_idx)}, "
              f"wrongly flagged as attack: {flash_fp}")
        print(f"  class balancing: {'on' if not a.no_balance else 'OFF'}")
        print(f"\n  verdict: {'PASS' if ok else 'FAIL'}")
    return EXIT_OK if ok else EXIT_FAIL


def cmd_drift(a: argparse.Namespace) -> int:
    X, y, _ = make_dataset(a.n, seed=a.seed)
    clf = Classifier().fit(X, y)
    same = clf.drift_score(X)
    grown = clf.drift_score(drifted_dataset(1000, seed=a.seed + 1))
    drifted = clf.drifted(drifted_dataset(1000, seed=a.seed + 1),
                          threshold=a.threshold)
    if a.json:
        print(json.dumps({"drift_same_distribution": round(same, 4),
                          "drift_after_4x_growth": round(grown, 4),
                          "drifted": drifted}, indent=2))
    else:
        print(f"drift vs training distribution : {same:.3f}")
        print(f"drift after 4x legitimate growth: {grown:.3f}"
              f"  -> {'DRIFTED, retrain' if drifted else 'within tolerance'}")
    return EXIT_FAIL if drifted else EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ddossig", description=__doc__)
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("evaluate", help="train + evaluate with honest metrics")
    e.add_argument("--n", type=int, default=4000)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--threshold", type=float, default=0.5)
    e.add_argument("--min-recall", type=float, default=0.8)
    e.add_argument("--min-precision", type=float, default=0.5)
    e.add_argument("--no-balance", action="store_true",
                   help="disable class weighting (demonstrates the failure)")
    e.add_argument("--json", action="store_true")
    e.set_defaults(func=cmd_evaluate)

    d = sub.add_parser("drift", help="check concept drift against training data")
    d.add_argument("--n", type=int, default=3000)
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--threshold", type=float, default=1.0)
    d.add_argument("--json", action="store_true")
    d.set_defaults(func=cmd_drift)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        rc: int = args.func(args)
        return rc
    except (ValueError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
