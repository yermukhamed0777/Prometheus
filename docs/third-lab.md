# Third lab: Applicability domains and conformal windows

## What this lab measures

Split-conformal prediction carries a finite-sample coverage guarantee **only when
calibration and test points are exchangeable**. Materials discovery breaks that
assumption: new compositions are usually new chemical systems, and sometimes
contain elements absent from the training set. This lab asks how far nominal
coverage survives that shift, and whether grouping calibration by applicability
domain recovers it.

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
infinite width when `n` is too small to certify the requested coverage. Four
calibration strategies are compared:

- **naive** — one global residual quantile, ignoring domain.
- **chemsys** — separate quantile per `in_system` / `unseen_chemsys` / `unseen_element`.
- **mondrian** — the same three regimes plus dense/sparse `in_system` cells.
- **local_mondrian** — normalized scores `|y - y_hat| / (sigma + eps)` using a
  forest's tree-to-tree spread as `sigma`, giving locally adaptive intervals.

## Run it

```bash
python scripts/phase3_uncertainty.py --alphas 0.05 0.1 0.2 --n-s 100 400 1000
python -m prometheus_gap.cli screen \
  --train-csv data/train.csv --candidates-csv data/candidates.csv \
  --model forest --alpha 0.1 --min-target 0.5 --max-target 2.0
```

The study writes raw rows to `runs/phase3_uncertainty/`; only the summary,
figure, and findings are versioned. The screening command writes per-candidate
CSV predictions to an untracked output directory and a machine-readable JSON
summary to stdout.

## Results

The full table and caveats are in `docs/phase3_results.md`; the figure is
`docs/phase3_calibration.png`. With the random forest at nominal 90% coverage:

- naive intervals stayed near nominal overall (0.900) but split unevenly:
  0.943 in seen systems versus 0.885 on unseen chemical systems;
- Mondrian calibration brought both in-system and unseen-system coverage to
  about 0.90, widening unseen-system intervals relative to seen ones;
- local tree-spread normalization narrowed mean widths from 2.401 eV (global)
  to 1.375 eV, while small cells can still receive infinite intervals.

## Limitations

A conformal guarantee is marginal over the calibration distribution. It does
not promise conditional coverage for every chemistry, small `n_s` cells can
produce infinite intervals, and our regimes are defined from observed training
systems only. Screening output is decision support, not a substitute for
density-functional validation.
