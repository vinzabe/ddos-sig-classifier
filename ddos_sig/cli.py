"""CLI for ddos-sig-classifier.

Subcommands:

- ``demo`` — fit on synthetic windows, score one of each kind and
  print the verdict.
- ``classify`` — classify a synthetic window of a given kind.
- ``train`` — fit the bundled MLClassifier on synthetic data and
  print accuracy.
"""
from __future__ import annotations

import argparse
import json
import sys

from .classifier import HybridClassifier, MLClassifier
from .features import FlowFeatureExtractor
from .flows import generate_synthetic
from .signatures import default_signatures


_KINDS = (
    "benign", "syn_flood", "udp_amplification", "http_flood",
    "slowloris", "dns_amplification", "icmp_flood",
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ddos-sig")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo", help="run a built-in demo")
    d.add_argument("--format", choices=("text", "json"),
                   default="text")
    d.add_argument("--n", type=int, default=120)
    d.add_argument("--no-ml", action="store_true",
                   help="skip ML training (signatures only)")

    c = sub.add_parser("classify",
                       help="classify a synthetic window")
    c.add_argument("--kind", choices=_KINDS, required=True)
    c.add_argument("--n", type=int, default=120)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--format", choices=("text", "json"),
                   default="text")

    t = sub.add_parser("train",
                       help="fit ML classifier on synthetic data")
    t.add_argument("--per-kind", type=int, default=20,
                   help="windows per attack kind")
    t.add_argument("--n", type=int, default=80,
                   help="flows per window")
    t.add_argument("--epochs", type=int, default=80)
    return p


# ----------------------------------------------------- helpers
def _train_ml(*, per_kind: int, n: int,
              epochs: int) -> tuple[MLClassifier, float]:
    ext = FlowFeatureExtractor()
    feats, labels = [], []
    for kind in _KINDS:
        for s in range(per_kind):
            w = generate_synthetic(kind=kind, n=n, seed=s)
            feats.append(ext.transform(w))
            labels.append(kind)
    ml = MLClassifier(epochs=epochs, seed=0).fit(feats, labels)
    correct = sum(1 for f, lbl in zip(feats, labels)
                  if ml.predict(f)[0] == lbl)
    return ml, correct / len(feats)


# ----------------------------------------------------- handlers
def cmd_demo(args) -> int:
    ml = None
    if not args.no_ml:
        ml, _ = _train_ml(per_kind=15, n=args.n, epochs=40)
    hyb = HybridClassifier(ml=ml, signatures=default_signatures(),
                           extractor=FlowFeatureExtractor())
    out = []
    for kind in _KINDS:
        win = generate_synthetic(kind=kind, n=args.n, seed=42)
        verdict = hyb.evaluate(win)
        out.append({"kind": kind, **verdict.to_dict()})
    if args.format == "json":
        print(json.dumps(out, indent=2, sort_keys=True))
    else:
        for d in out:
            print(f"  kind={d['kind']:<20s} "
                  f"verdict={d['verdict']:<11s} "
                  f"label={d['label']:<20s} "
                  f"conf={d['confidence']:.3f}  {d['reason']}")
    return 0


def cmd_classify(args) -> int:
    win = generate_synthetic(kind=args.kind, n=args.n, seed=args.seed)
    hyb = HybridClassifier()
    verdict = hyb.evaluate(win)
    if args.format == "json":
        print(json.dumps(verdict.to_dict(), indent=2, sort_keys=True))
    else:
        print(f"verdict={verdict.verdict.value} "
              f"label={verdict.label} "
              f"conf={verdict.confidence:.3f}")
        for h in verdict.signature_hits:
            print(f"  hit {h.rule_id} ({h.label}) "
                  f"conf={h.confidence:.3f}  {h.evidence}")
    return 0


def cmd_train(args) -> int:
    _, acc = _train_ml(per_kind=args.per_kind, n=args.n,
                       epochs=args.epochs)
    print(f"trained on {args.per_kind * len(_KINDS)} windows, "
          f"train_acc={acc:.3f}")
    return 0


_HANDLERS = {"demo": cmd_demo, "classify": cmd_classify,
             "train": cmd_train}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return _HANDLERS[args.cmd](args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
