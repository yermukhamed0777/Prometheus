# Changelog

## 0.3.0 — 2026-12-28 — Phase 3 (applicability domains, conformal uncertainty, screening)

### Added
- [Nested grouped holdouts](docs/heldout_phase3.md) separate model fitting, calibration and scoring for all three learners.
- `src/prometheus_gap/uncertainty.py`: training-only applicability-domain
  tagger (`in_system`, dense/sparse, `unseen_chemsys`, `unseen_element`),
  split-conformal quantiles with an infinite-width guard, Mondrian and local
  normalization calibration, interval metrics and tree-spread adaptivity.
- `scripts/phase3_uncertainty.py`: deterministic coverage study for the random
  forest, MLP and hurdle learners across calibration strategies, coverage levels
  and chemical-system counts; summary in `docs/phase3_results.md` and figure in
  `docs/phase3_calibration.png`.
- `src/prometheus_gap/screen.py` and `prometheus-gap screen
  --train-csv ... --candidates-csv ...`: regime-aware ranking of candidate
  formulas with point and conformal interval windows.
- `docs/third-lab.md`, tests for the domain classifier, conformal formulas,
  local scaling and the screening CLI.

### Known limitations
- The original Phase 3 coverage study calibrates its quantiles and scores coverage on
  the same out-of-fold residuals, so near-nominal per-stratum Mondrian
  coverage follows from the conformal construction rather than an independent
  out-of-sample test. Width differences and the naive seen/unseen split remain
  the informative results. The study evaluates three learners (`forest`,
  `mlp`, `hurdle`); the package ships six prediction models.

### Fixed
- `prometheus-gap screen --candidates-csv ...` without `--train-csv` now falls
  back to the pinned dataset instead of raising
  `AttributeError: 'Namespace' object has no attribute 'data'`, and
  `python -m prometheus_gap.cli screen ...` now executes instead of exiting
  silently.
- Screening rejects non-exchangeable conformal fallbacks, marks uncalibrated
  candidates without pass flags or ranks, ranks passing candidates by
  acceptance, margin and width, clips nonnegative lower bounds by default, and
  shrinks grouped calibration folds for small external CSVs. The screening
  summary records `calibration_fit_fraction`.
- The leakage audit's no-other-training-system counter now reports the
  complement of the nearest-neighbour same-system share, with the complement
  identity asserted for both grouped protocols.

### Changed
- The reference reproduction workflow gates the single-seed Phase 3 coverage
  vector with `scripts/check_phase3.py` and `docs/phase3_reference.json`;
  figure caption widths and the `check_run.py` MAE count are derived from
  their inputs, and single-seed versus five-seed aggregate results are labelled
  consistently across the Phase 3 docs.
- Phase 3 documentation describes the coverage study as a three-model
  in-sample diagnostic and points to the disjoint held-out evaluation.
- CI smoke-checks `python -m prometheus_gap.cli screen --help`.

## 0.2.0 — Phase 2 (mechanism, neural/hurdle baselines, external CSV audit)

### Added
- `src/prometheus_gap/mechanism.py`: pre-registered cardinality buckets
  (`n_s = 1`, `2-4`, `5-15`, `>15`) with `comp` and `chemsys` MAE per bucket
  for all records and `Eg > 0` records; leave-top-k-systems-out concentration
  curve for `k = 0..25`; per-system leverage ledger for the row-weighted
  penalty. The contribution identity sums to the directly computed paired
  delta.
- `scripts/phase2_study.py`: five-seed Phase 2 study writing `mechanism.json`,
  `predictions.csv` and the standard `summary.json` (six models).
- Baselines `mlp` (`StandardScaler` + scikit-learn `MLPRegressor(64, 32)`,
  `max_iter=300`, no validation split inside training folds) and `hurdle`
  (`HurdleRegressor`: training-fold scaler, logistic `Eg > 0` classifier,
  random forest on positive training targets, majority-class fallback).
- `prometheus-gap audit --csv PATH --formula-col NAME --target-col NAME`
  (defaults `formula`, `target`) with per-line formula validation errors.
  Omitting `--csv` keeps the fingerprinted benchmark path unchanged.
- `docs/second-lab.md`, `docs/phase2_results.md`,
  `docs/phase2_mechanism.png`, `scripts/figure_phase2.py`.
- `scripts/regen_reference.py`: rebuilds `docs/reference.json` from a baseline
  run and records `_provenance`.
- Tests for singleton zero in-system neighbors, held-out target invariance for
  all six models, inside-fold hurdle scaling, single-class hurdle folds,
  external-CSV CLI validation and cardinality counts.

### Reference regeneration (transparent record)
`docs/reference.json` was regenerated on a clean v0.2.0 working tree
(Windows, Python 3.12.13, pymatgen 2026.10.24) so `_provenance` records the
actual Phase 2 code commit SHA and the file contains all six current models.
The previous values matched the old pinned Ubuntu environment (pymatgen
2026.5.4; e.g. `composition/all/forest = 0.421018`). Two effects account for
the difference. First, computed descriptors shift slightly between pymatgen
2026.5.4 and 2026.10.24 (to `0.421230`). Second, `chemistry.describe` now
accumulates with `math.fsum` and rounds fractions to 10 decimals so descriptor
floats are independent of BLAS/CPU reduction order; that changes the all-model
MAE surface by at most `1.780e-3 eV` (44 cells above `1e-6 eV`, forest/boosting
only), with final `composition/all/forest = 0.421418`. The initial regeneration
before the deterministic rewrite differed from the stale reference by up to
`2.559e-3 eV` in MAE and `5.193e-3 eV` in RMSE. `median` and `ridge` are
effectively unchanged. Aligning the reference CI pins to pymatgen 2026.10.24 /
pymatgen-core 2026.12.15 and using deterministic descriptors lets Ubuntu 24.04 /
Python 3.13.9 reproduce the new file bit-for-bit. The strict `1e-5 eV` tolerance
applies to all six models, including `mlp`, with no per-model exception.

### Preserved
- `prometheus-gap run`, `scripts/check_run.py`, the pinned checksum path and
  all Phase 1 study outputs remain compatible. `scripts/check_study.py`
  derives model columns from the predictions header, so four-model Phase 1 and
  six-model Phase 2 bundles both verify.

### Known limitations
- No external literature novelty claims are made; the MatFold full text is
  still required before such claims.
- The matched positive singleton bucket has only 58 rows (`δ = -0.152 eV`,
  noisy); see `docs/second-lab.md`.

## 0.1.0 — Phase 1 (generalization, weighting, leakage)

### Added
- `prometheus-gap study` (Phase 1B): five predeclared seeds
  (`18012019, 42, 101, 2024, 7777`) on both existing grouped protocols, with
  three weightings of the same out-of-fold predictions — `row`,
  `system_equal`, `inverse_log` — chemical-system cluster bootstrap 95%
  intervals for the paired `system` − `composition` change, model ranking
  stability, negative-prediction counts and system-size statistics.
- `src/prometheus_gap/analysis.py`: weighting definitions, weighted
  MAE/RMSE/R², cluster bootstrap and paired comparison. It never fits a model
  or changes a split.
- `src/prometheus_gap/leakage.py` and an additional `leakage` block in
  `prometheus-gap audit`: total-variation nearest-composition neighbours,
  strict subsystem/superset overlap per fold, label-conflict systems and
  rare-element support. All existing audit keys are unchanged.
- `scripts/check_study.py`: standard-library verifier that recomputes every
  weighted metric and paired delta from `predictions.csv`.
- `docs/phase1_findings.md`, `docs/phase1_literature.md`,
  `docs/phase1_math_guide.md`, `docs/professor_brief.md`, `docs/roadmap.md`.
- `prometheus-gap audit --out PATH` to save the audit JSON.
- `tests/test_analysis.py`, `tests/test_leakage.py` (weighting arithmetic,
  bootstrap determinism, synthetic near-duplicate solid solutions).

### Changed
- `dataset.fetch` sends an explicit `User-Agent` (`prometheus-gap/0.1`). The
  Materials Project archive returns HTTP 403 to Python's default agent; with
  the header the archive downloads and matches the pinned SHA-256.
- `prometheus-gap audit` also computes the Phase 1C leakage block.
- Estimated runtime of `prometheus-gap study --seeds 5`: about 7–8 minutes on
  one CPU core.

### Preserved
- `prometheus-gap run`, its `summary.json` and `predictions.csv` formats, the
  default seed `18012019`, and `scripts/check_run.py` are unchanged.
- Raw data and row-level predictions stay out of version control.

### Known limitations
- The reference environment (Python 3.13.9, pymatgen 2026.5.4) could not be
  installed on the development host because Windows Application Control
  blocked native DLLs. Metrics here differ from `docs/reference.json` by at
  most ~5e-3 eV for forest/boosting; median/ridge agree to <1e-9. See
  `docs/phase1_findings.md`.
- Only one CPU-friendly feature family and four fixed models are studied.
