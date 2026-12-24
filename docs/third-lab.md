# Third lab: Applicability domains and conformal windows

## What this lab measures

Split-conformal prediction carries a finite-sample coverage guarantee **only when
calibration and test points are exchangeable**. Materials discovery breaks that
assumption: new compositions are usually new chemical systems, and sometimes
contain elements absent from the training set. This lab asks how a naive
interval's coverage splits by applicability domain, and how regime-aware
calibration changes interval width. The coverage cells are in-sample
diagnostics (see Limitations), so the study does not claim independent
out-of-sample restoration.

The coverage study evaluates three learners: the random forest (`forest`), the
scikit-learn `MLPRegressor` pipeline (`mlp`) and the hurdle model (`hurdle`).
The package still ships six prediction models; the study deliberately uses
three, and the local tree-spread strategies apply to the forest only.

## Applicability domain

Every candidate is tagged using training data only:

| regime | meaning |
| --- | --- |
| `in_system` | its chemical system (set of elements) occurs in training |
| `unseen_chemsys` | a new combination of elements already seen in training |
| `unseen_element` | contains at least one element absent from training |

`in_system` is further split into `in_system_dense` and `in_system_sparse`
at 5 training records per chemical system. Tags never use the target value or
the held-out fold.

## Conformal calibration

For a model's out-of-fold residuals we compute the finite-sample conformal
quantile: the `ceil((n + 1)(1 - alpha))`-th smallest absolute residual, with
infinite width when `n` is too small to certify the requested coverage. Six
calibration strategies are compared:

- **naive** — one global quantile from the composition-grouped residuals,
  ignoring domain.
- **chemsys** — one global quantile from the chemical-system-grouped residuals.
- **mondrian** — separate quantiles per `in_system` / `unseen_chemsys` /
  `unseen_element`, splitting `in_system` into dense/sparse cells and falling
  back to a pooled `unseen` stratum when a cell is too small.
- **local_naive**, **local_chemsys**, **local_mondrian** — the same three
  calibrations applied to normalized scores `|y - y_hat| / (sigma + eps)`, with
  the forest's tree-to-tree spread as `sigma`. These three are fitted for the
  random forest only, because the spread requires forest trees.

## Run it

```bash
# Coverage study; the optional argument is the output directory.
# Five predeclared seeds (18012019, 42, 101, 2024, 7777) run in one pass;
# there is no --seed flag.
python scripts/phase3_uncertainty.py runs/phase3_uncertainty

# Rank candidates against the pinned Matbench training set
python -m prometheus_gap screen \
  --candidates-csv data/candidates.csv \
  --model forest --alpha 0.1 --min-target 0.5 --max-target 2.0
```

When `--train-csv` is omitted, screening calibrates and fits on the pinned
dataset at `--data` (default `data/matbench_expt_gap.csv`, the path populated
by `prometheus-gap fetch`). Pass `--train-csv` to screen against your own
training rows instead of the pinned dataset. Screening always calibrates with
the regime-aware Mondrian quantiles (with the dense/sparse and pooled-`unseen`
fallbacks); there is no strategy flag to choose. The study writes raw rows to
`runs/phase3_uncertainty/`; only the summary, figure, and findings are
versioned. The screening command writes both `screen_results.csv` and
`screen_summary.json` under `--out` (default `runs/screening`); stdout carries
only a two-line human summary, not the JSON.

`screen_results.csv` has one row per candidate: `formula`, `excluded`,
`regime`, `train_chemsys_count`, `prediction_eV`, `lower_eV`, `upper_eV`,
`width_eV`, `quantile_source`, `calibrated`, `point_in_window`,
`interval_in_window`, `passes`, `decision`, `rank`. `decision` is one of
`excluded`, `uncalibrated`, `accept`, `ambiguous`, `reject` (disable the column
with `--no-decision`). Lower bounds are clipped at `0 eV` by default; use
`--no-clip-nonnegative` to keep the unconstrained conformal bounds.
`screen_summary.json` records the model, seed, alpha and coverage, target
window, excluded elements, calibrated/uncalibrated and decision counts,
per-regime counts, the calibration counts and quantiles,
`calibration_fit_fraction`, clipping state, and (added by the CLI) the package
environment.

## Results

The full table and caveats are in `docs/phase3_results.md`; the figure is
`docs/phase3_calibration.png`. Every number below is the random forest
(`forest`, nominal 90%, `alpha=0.10`, composition protocol). Values are the
single seed `18012019` unless marked 5-seed aggregate.

- naive intervals stayed near nominal overall (`0.900` single-seed; 5-seed
  aggregate `0.900`) but split unevenly: `0.943` in seen systems versus
  `0.885` on unseen chemical systems (single-seed; 5-seed aggregate `0.940`
  versus `0.886`);
- Mondrian calibration brought in-system and unseen-system coverage to about
  `0.90` (single-seed `0.902` and `0.901`; 5-seed aggregate `0.902` and
  `0.900`) and widened unseen-system intervals relative to seen ones
  (single-seed `2.618 eV` versus `1.749 eV`; 5-seed aggregate `2.713 eV`
  versus `1.834 eV`);
- local tree-spread normalization narrowed mean widths from `2.401 eV`
  (global, single-seed) to `1.375 eV` (single-seed), or `2.478 eV` to
  `1.410 eV` (5-seed aggregate), while small cells can still receive
  infinite intervals.

The `0.900` overall figure is the split-conformal rank identity
`4145/4604`; the Mondrian unseen-`chemsys` cell is exactly `3023/3357`.
Because calibration and scoring use the same out-of-fold residuals, these
cells are in-sample diagnostics, not independent out-of-sample evidence. The
informative comparison is the naive seen/unseen split and the change in
width between strategies.

## Limitations

A conformal guarantee is marginal over the calibration distribution. It does
not promise conditional coverage for every chemistry, small `n_s` cells can
produce infinite intervals, and our regimes are defined from observed training
systems only. **The study's calibration and coverage evaluation use the same
out-of-fold residuals.** Near-nominal per-stratum Mondrian coverage therefore
follows from the conformal construction; treat the coverage table as an
in-sample diagnostic and rely on the width differences and the naive
seen/unseen split. Screening output is decision support, not a substitute for
density-functional validation.
