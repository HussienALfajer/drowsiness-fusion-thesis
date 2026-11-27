# PLAN-03 — Fusion approaches

**Work package 3, RQ2.** Several interchangeable ways to turn the feature
vector into one index.

## Interface

```python
@dataclass(frozen=True)
class FeatureVector:      # one evaluation time step
    t: float
    values: Mapping[str, float | None]     # raw feature values
    coverage: Mapping[str, float]          # 0..1 valid share in the window
    long_closure_warning: bool

@dataclass(frozen=True)
class FusionOutput:
    index: float | None                    # 0..100, None = not enough evidence
    contributions: Mapping[str, float]     # index points per feature, sum = index
    confidence: float                      # 0..1, approach-specific

class Fuser(Protocol):
    name: str
    def reset(self) -> None: ...
    def update(self, x: FeatureVector) -> FusionOutput: ...   # may hold state
```

Shared, separately configurable stages (so they can be studied on their own
in PLAN-04): **normalisation** (literature anchors as in the baseline;
personal z-score against the first N alert minutes; percentile rank),
**fusion rule** (below), **temporal smoothing** (none, EMA with τ, median),
**level mapping** (thresholds + hysteresis + optional long-closure override).

## Fusion rules (each in `src/drowsyfusion/fusion/`)

1. `WeightedLinearFuser` — the baseline: weighted mean with renormalisation
   and gates. **Must reproduce `FatigueScorer` exactly** on every cached
   recording (control test).
2. `WeightedGeometricFuser` / generalised power mean (p ∈ {−∞,…,1,…,+∞});
   p → +∞ is the max/OR rule, p → −∞ the min/AND rule. One family, so
   "how compensatory should fusion be" becomes one parameter.
3. `DecorrelatedFuser` — weights adjusted for redundancy: effective weights
   from the inverse feature correlation matrix (estimated leave-one-out),
   or PCA on standardised features with the first component as index.
4. `FuzzyFuser` — Mamdani inference, own implementation (no new
   dependency): triangular/trapezoidal sets low/medium/high per feature,
   a documented rule base from the literature, centroid defuzzification.
5. `BayesianFuser` — naive-Bayes posterior P(drowsy | features) with
   class-conditional likelihoods from literature anchors (prior mode) or
   fitted (data mode); index = 100 × posterior.
6. `EvidentialFuser` — Dempster–Shafer combination; ignorance mass from
   coverage, so missing evidence is represented explicitly instead of
   renormalised away. Reports conflict K.
7. `LogisticFuser` / `TreeEnsembleFuser` (supervised) — only enabled when a
   dataset with labels is available (PLAN-08). Leave-one-subject-out; the
   class refuses to score a subject it was trained on.

## Definition of Done

- [ ] All seven implemented behind the interface, configurable from JSON.
- [ ] Control test: `WeightedLinearFuser` == baseline on all recordings.
- [ ] Property tests for every fuser: output in [0,100] or None; monotone
      non-decreasing when any single sub-score increases (where the method
      claims monotonicity); contributions sum to the index; determinism.
- [ ] `python -m drowsyfusion fuse --recording seq_E_combined --fuser all`
      prints a per-fuser summary and writes a comparison plot.

## Verification

```
.venv/Scripts/python.exe -m drowsyfusion fuse --recording seq_E_combined --fuser all
.venv/Scripts/python.exe -m pytest
```

Commit: `PLAN-03: seven fusion approaches behind one interface`
