# Phase 3 results: applicability domains and conformal uncertainty

See [held-out coverage](heldout_phase3.md) for evaluation on separate test groups. The original analysis below reuses calibration residuals.

## Setup

Three base learners from the package are evaluated in this coverage study:
the random forest (`forest`), the scikit-learn `MLPRegressor` pipeline (`mlp`)
and the hurdle model (`hurdle`). The package ships six regressors for
prediction (the four Phase 0 baselines plus `mlp` and `hurdle` from Phase 2);
the other three are not part of the Phase 3 coverage table. Each learner uses
the same five grouped folds and the pinned 4,604-row Matbench
`matbench_expt_gap` dataset. Intervals are split-conformal: calibration
residuals come from out-of-fold predictions, and a held-out chemical system
is never used to fit either the model or its applicability-domain tagger.
Nominal coverage levels are `0.90` and `0.80`; calibration strategies are
`naive`, `chemsys`, `mondrian`, and — for the random forest only, because
tree spread is required — `local_naive`, `local_chemsys`, and
`local_mondrian`. Results are also stratified by the number of training
records in a chemical system (`n_s`).

Every quoted coverage or width below is identified by model, nominal level
(`alpha`), protocol, and seed. Unless a number is explicitly marked
**5-seed aggregate**, it is the single seed `18012019`. The checked-in figure,
`docs/phase3_calibration.png`, shows the random forest at nominal 90%: its
per-regime panels use the composition protocol and the 5-seed aggregate,
while the width-versus-coverage panel compares the composition and system
protocols. Every coverage cell in the figure is an in-sample diagnostic.
Raw per-row coverage and width tables are written to the untracked
`runs/phase3_uncertainty/` directory.

## Main findings

1. **The pooled marginal number is a rank identity, not validation.** For the
   forest at `alpha=0.10`, composition protocol, seed `18012019`, naive split
   conformal reports `0.9003` overall coverage, which is exactly
   `4145/4604 = ceil((n+1)(1-alpha))/n`. The Mondrian unseen-`chemsys` cell
   discussed below is likewise exactly `3023/3357` for the same settings.
   Quantiles and coverage are computed from the same out-of-fold residuals,
   so neither number is independent out-of-sample evidence that a future
   candidate reaches the 90% target.

2. **A single naive interval splits unevenly by applicability domain.** For
   the forest at `alpha=0.10`, composition protocol, seed `18012019`, naive
   coverage was `0.943` inside seen chemical systems (`1,246` rows) but
   `0.885` on unseen chemical systems (`3,357` rows). The 5-seed aggregate
   for the same model, alpha and protocol is `0.940` and `0.886` on an
   average `3,362.2` unseen rows. The single unseen-element row was missed
   (`n=1`; single-seed and 5-seed aggregate; treat that cell as anecdotal).
   Under the **system** protocol the same naive forest setting covered
   `0.891` of all `4,604` rows overall at seed `18012019` (`0.896`
   5-seed aggregate). Almost every system-protocol row is unseen by
   construction (`4,603` of `4,604` are `unseen_chemsys`), so the
   undercoverage appears there without a seen/unseen contrast.

3. **Regime-aware calibration changes width, and the in-sample cells sit near
   nominal.** For the forest at `alpha=0.10`, composition protocol, seed
   `18012019`, Mondrian calibration gives in-system coverage `0.902` on
   `1,246` rows with mean width `1.749 eV`, and unseen-`chemsys` coverage
   `0.901` on `3,357` rows with mean width `2.618 eV`. The 5-seed aggregate
   for the same settings is `0.902` / `1.834 eV` and `0.900` / `2.713 eV`
   for those two cells. Naive global intervals were `2.401 eV` wide at both
   slices (single-seed; 5-seed aggregate `2.478 eV`). The in-system cell
   lands at `1124/1246 = 0.902`, close to but not identical with the
   single-stratum rank `ceil(1247 * 0.9)/1246 = 1123/1246`, because
   dense/sparse cells are calibrated separately. Locally normalized scores
   against tree spread (forest only) shrink mean width further: overall
   `1.375 eV` (single-seed; 5-seed aggregate `1.410 eV`), in-system
   `1.166 eV` (`1.178 eV`) and unseen-system `1.451 eV` (`1.495 eV`).
   The unseen-element cell has only one row (`n=1`) and supports no
   conditional-coverage claim at either nominal level.

4. **No conformal method can certify unseen chemistry.** When a candidate
   contains an element absent from training, the calibration set has no
   exchangeable examples; the tagger flags that regime, the screening API marks
   the candidate `uncalibrated` instead of treating a finite fallback as a
   guarantee, and an infinite stratum yields a wide or infinite window.

## Screening CLI

`prometheus-gap screen` applies a chosen base model to candidate formulas read
from CSV. Any of the six prediction models can be selected. There is no
calibration-strategy flag: screening always uses the regime-aware Mondrian
quantiles (dense/sparse `in_system` cells, pooled `unseen` fallback, then the
global quantile), and a candidate only passes when the selected stratum is
exchangeable with its regime. Unlike the in-sample study cells above, the CLI
fits its calibration residuals on the training rows and applies the quantiles
to candidate rows. It writes one row per candidate with the regime tag, point
prediction, conformal lower/upper bounds, `calibrated`, window flags,
`decision` (`excluded`, `uncalibrated`, `accept`, `ambiguous`, or `reject`),
and a rank among passing candidates. Lower bounds are clipped at `0 eV` by
default (`--no-clip-nonnegative` disables that physics constraint). All
column names and the JSON summary schema are documented in
`docs/third-lab.md`; both `screen_results.csv` and `screen_summary.json` are
written under `--out`, and the implementation is deterministic for a fixed
seed.

## Limitations and reproducibility

The coverage comparison is empirical and limited to the Matbench distribution.
**Calibration and coverage evaluation are in-sample.** Every coverage number
in this document scores the same out-of-fold residual vector that produced its
quantile, so near-nominal per-stratum Mondrian coverage is expected from the
conformal construction rather than an independent validation. The informative
quantities are the width differences between strategies and cells, and the
naive seen-versus-unseen split, which shows that one global quantile is not
conditionally calibrated across applicability domains. The target is the
experimental band gap, not a material's synthesizability or stability. The
regime definitions use observed element sets and chemical-system counts, so
genuinely novel chemistries are out of scope for the guarantee.

To reproduce, run `python scripts/phase3_uncertainty.py [OUTPUT_DIR]`. The
script evaluates the five predeclared seeds
(`18012019, 42, 101, 2024, 7777`), writes to `runs/phase3_uncertainty` by
default, and has no `--seed` flag. Then run `python scripts/figure_phase3.py`
to regenerate the figure from `coverage.csv`. The Phase 1/2 reference gate is
unaffected by this phase; `scripts/check_phase3.py` independently recomputes
the nine frozen single-seed forest entries.
