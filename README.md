# ddos-sig-classifier

**Volumetric attack classification that reports honest metrics — because accuracy is 98% for a model that never detects anything, and a flash crowd is not a DDoS.**

Two traps define this problem, and most treatments fall into both.

**Trap 1: accuracy is meaningless.** Attack windows are ~1% of traffic, so a classifier that always predicts "no attack" scores 98% accurate. This tool never leads with accuracy — and it prints the never-flag baseline next to its own so you can see the trap as a number:

```
$ ddossig evaluate
attack windows: 1.92% of the test set (this is why accuracy is useless)

  precision   100.0%
  recall      100.0%
  PR-AUC       1.000   (random baseline 0.019)
  FP rate     0.000%

  our accuracy                100.00%
  a model that NEVER flags:    98.08%   ← why accuracy is not a metric here

  flash-crowd windows: 69, wrongly flagged as attack: 0
```

**Trap 2: a flash crowd looks like an attack.** A product launch is high-volume from many sources. Block it and you take your own site down at the worst moment. So the simulated attacks deliberately **overlap the flash crowd's volume band** — 45% are low-rate application-layer attacks sitting inside normal traffic volume. If every attack were a 100× spike the problem would be trivial and the metrics would flatter the classifier instead of testing it (`test_attack_volume_overlaps_flash_crowd` enforces this).

## What separates attack from flash crowd

Volume is one signal among eight. A flash crowd is high-volume but *human-shaped*; an attack is high-volume and *degenerate*:

| Feature | Attack | Flash crowd |
|---|---|---|
| `session_completion_rate` | ~0.2 (never completes) | ~0.82 (real sessions) |
| `pkt_size_entropy` | ~0.25 (crafted, uniform) | ~0.72 (organic) |
| `path_entropy` | ~0.25 (one target) | ~0.64 (browsing) |
| `syn_ratio` | ~0.7 | ~0.14 |

## Class weighting, because the loss is 99% negatives

Without weighting, the loss is dominated by the negative class and the model learns to predict "no attack" always. The positive weight is derived from the observed rate, not hard-coded. `--no-balance` demonstrates the cost — recall drops (100% → 95.7% at seed 0), and `test_class_balancing_helps_recall` asserts the direction.

## Concept drift

"Normal" traffic in month six is not the normal you fitted on:

```
$ ddossig drift
drift vs training distribution : 0.183
drift after 4x legitimate growth: 0.980  -> DRIFTED, retrain
```

Two design corrections went into that number. Drift is measured against the **benign** subset — using the whole training set let attack windows' enormous variance shrink a real 4× shift to 0.15 "σ". And it aggregates by **max, not mean** across features, because averaging over eight features divides a large shift in one of them by eight and hides it.

## Quickstart (60 seconds)

```bash
git clone https://github.com/vinzabe/ddos-sig-classifier && cd ddos-sig-classifier
python -m pip install -e ".[dev]"

ddossig evaluate                        # honest metrics + flash-crowd FP count
ddossig evaluate --no-balance           # see what imbalance does
ddossig evaluate --json
ddossig drift                           # concept-drift check
```

Exit codes: `0` thresholds met, `2` below threshold or drift detected, `1` error.

> **On the numbers:** these come from a synthetic generator and demonstrate the *methodology* — imbalance-aware metrics, flash-crowd discrimination, drift detection. They are not a claim about real-world performance, which depends entirely on your traffic and labels.

## Development

```bash
python -m pip install -e ".[dev]"
pytest --cov=ddossig      # 29 tests, ~95% coverage
mypy --strict src/ddossig # clean (3.12 target for numpy stubs)
ruff check src tests      # clean
```

## License

MIT © vinzabe
