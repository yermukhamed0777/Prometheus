# Changelog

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
