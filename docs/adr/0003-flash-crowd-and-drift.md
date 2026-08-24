# 3. Make the simulation hard, and measure drift against benign traffic

Date: 2026-08-24
Status: Accepted

## Context
Two ways this project could have quietly cheated, both caught during development.

**The simulation was too easy.** The first version gave attacks 48,000 pps against
500 pps normal, with disjoint entropy distributions. Every metric hit 100%,
`--no-balance` showed no difference, and the flash crowd was never confusable — the
simulation was flattering the classifier rather than testing it.

**Drift was measured against the wrong baseline.** Standardising by the whole
training set's std let attack windows' enormous variance shrink a genuine 4x growth
in normal traffic to 0.15 "sigma". Averaging the shift across eight features then
divided it by eight again.

## Decision
- Attacks are a MIX: ~45% low-rate application-layer attacks whose volume overlaps
  the flash-crowd band, plus loud volumetric floods. A test asserts the overlap
  exists, so nobody can quietly make the problem easy again.
- Flash-crowd windows are labelled benign and their false-positive count is a
  reported metric, not an afterthought.
- Drift is computed against the **benign** subset (the question is "has normal
  traffic changed"), aggregated by **max** across features, since drift in any one
  feature is drift.

## Consequences
- `--no-balance` now shows a real recall cost, so the class-weighting argument is
  demonstrated rather than claimed.
- Drift separates cleanly: ~0.18 on the training distribution vs ~0.98 after 4x
  growth.
- The README states plainly that synthetic numbers demonstrate methodology, not
  real-world performance.
