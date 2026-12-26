# How well do intervals cover held-out band gaps?

At a nominal 90%, the forest's global interval covered 94.37% of rows in familiar
systems and 88.54% of rows in unfamiliar systems made of familiar elements under
composition holdout. Calibrating by regime (Mondrian) narrowed that gap to
91.04% versus 89.86%. Mean widths under Mondrian calibration were 1.929 and
2.776 eV respectively. Covering unfamiliar chemistry costs more width.

## Results

These are row-weighted test estimates within a seed, averaged equally over
five seeds. Each cell gives empirical coverage and mean full width in eV at
90% nominal coverage. Local scaling uses the forest's tree spread plus 0.001 eV.

| Learner | Composition, global | Composition, Mondrian | System, global | System, Mondrian |
| --- | --- | --- | --- | --- |
| Forest | 89.93% / 2.578 | 90.13% / 2.571 | 90.11% / 2.632 | 90.09% / 2.629 |
| Forest, local | 89.78% / 1.487 | 89.77% / 1.486 | 89.91% / 1.607 | 89.91% / 1.607 |
| MLP | 89.83% / 3.212 | 89.86% / 3.167 | 90.38% / 3.356 | 90.38% / 3.355 |
| Hurdle | 90.03% / 3.087 | 90.04% / 3.168 | 90.45% / 3.252 | 90.39% / 3.240 |

## Protocol and interpretation

For each of the five study seeds (18012019, 42, 101, 2024, 7777), hold out
each of five grouped folds once. Group by normalized composition or exact
element set. Within the other four folds, take the first of five shuffled
group folds for calibration using seed + outer fold index + 1. The remaining
groups fit the model, preprocessing and domain classifier. This gives roughly
64% fit, 16% calibration and 20% test by group count. Each test row receives
one interval per method per seed. The same model predicts calibration and test
rows. Only calibration labels determine residual quantiles. No test label
enters interval construction for its own fold.

Mondrian calibration uses training system counts and the existing finite
quantile fallback. Only one row per seed contains an unseen element. Its
fallback interval enters the overall benchmark, but that single observation
cannot validate predictions for new elements. The screening CLI continues
to abstain there. Its full-data refit differs from this split experiment.

Repeated folds reuse observations. Dependence within chemical systems and
distribution shift limit the interpretation of row-level coverage. These
estimates apply to internal holdouts of the pinned experimental data. External
validation and measurement uncertainty remain open.

## Reproduction

Use the pinned reference packages in the reproduction workflow. This run
used Python 3.12.16, NumPy 2.3.5, scikit-learn 1.7.2, pymatgen 2026.5.4
and pymatgen-core 2026.12.15. After installing the project, run from its root.

```sh
prometheus-gap fetch --mirror
python scripts/heldout_phase3.py
```

The script writes fold-level counts and width sums for 80% and 90% under
`runs/heldout_phase3/`. For each seed, protocol, learner, scale, mode and
alpha, select the desired slice and divide summed covered counts and width
sums by summed row counts. The all-row denominator must equal 4,604 per
seed. The [earlier calibration analysis](phase3_results.md) separately
describes widths and residual ranks on reused calibration data.
