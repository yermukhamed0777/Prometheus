# Prometheus · Experimental band gaps from chemical formulas

How well can a model predict a band gap when it has never seen that combination of elements? Prometheus is a small Python benchmark for investigating this question on a laptop. It audits equivalent formulas, compares four regressors in the Phase 0 baseline and six in later phases, and exports every held-out prediction for inspection.

![On 1,246 matched rows the random forest's mean absolute error rose from 0.321 to 0.408 eV when the entire chemical system was withheld.](docs/benchmark.png)

## First finding

For Si₀.₈Ge₀.₂, the dataset reports 1.10 eV. A random forest trained with other Si–Ge ratios predicted 1.08 eV. When we withheld all Si–Ge compositions, it predicted 1.43 eV. Across the 1,246 records where related compositions were available, mean absolute error (MAE) rose **27%** in the second experiment. Other training examples changed too. This is a single-seed comparison.

The aggregate result hides large misses. On unseen systems, the forest predicted 2.05 eV for BeO against a dataset label of 10.39 eV. Formula inputs cannot describe crystal structure, defects or measurement conditions. Use this benchmark to study generalization and failure modes.

**Phase 1 update.** Across five predeclared seeds the 27% rise replicates (mean **+26.2%**, 95% cluster-bootstrap CI 22.1–31.0%). Weighting every chemical system equally instead lowers it to **+15.7%** (CI 12.6–19.2%). The model ranking does not change. See [Phase 1 findings](docs/phase1_findings.md).

![Weighting changes the size of the unseen-system penalty](docs/phase1_weighting.png)

**Phase 2 update.** A scikit-learn MLP and a hurdle model join the four baselines, with a cardinality decomposition of the unseen-system penalty. On the 756 matched positive rows, the forest's row-weighted penalty is +0.114 eV (+30.8%) but +0.055 eV (+9.9%) when each chemical system is weighted equally; the 5–15-record bucket carries the largest per-bucket penalty (+0.181 eV on all records). The released neural baseline is scikit-learn `MLPRegressor(64, 32)`, not a from-scratch PyTorch network. See [Phase 2 results](docs/phase2_results.md) and the [second lab](docs/second-lab.md).

**Phase 3 (unreleased).** [Independent test folds](docs/heldout_phase3.md) give 90.11% forest coverage at 90% nominal on held-out chemical systems across five seeds. Local scaling reduces mean width from 2.632 to 1.607 eV at 89.91% coverage.

**Earlier calibration diagnostics.** Applicability-domain tags and split-conformal intervals make screening explicit about where calibration is unsupported. The three-model coverage study (`forest`, `mlp`, `hurdle`) evaluates the forest at nominal 90% under the composition protocol: for seed 18012019 a naive interval covered 0.943 of seen chemical systems but 0.885 of unseen ones; regime-aware (Mondrian) quantiles moved the unseen-system cell to 0.901 at 2.618 eV mean width versus 1.749 eV in-system. Those cells calibrate and score the same out-of-fold residuals, so they are in-sample diagnostics, not out-of-sample validation; width differences and the seen/unseen split are the informative results. A candidate containing an unseen element is marked `uncalibrated` and never ranked. See [Phase 3 results](docs/phase3_results.md) and the [third lab](docs/third-lab.md).

## Reproduce the experiment

Use a Python 3.11–3.13 virtual environment. In the project root, run the following commands. The first fetch uses an explicitly selected, checksum-verified CSV mirror. No GPU, API key or hosted model is required.

```sh
python -m pip install -e ".[dev,plot]"
prometheus-gap fetch --mirror
prometheus-gap audit
prometheus-gap run
python scripts/check_run.py
python scripts/figure.py
python -m pytest -q
```

Phase 1 adds a multi-seed study (about 8 minutes on one CPU core) and an independent verifier:

```sh
prometheus-gap study --seeds 5 --out runs/phase1_multiseed
python scripts/check_study.py runs/phase1_multiseed
python scripts/figure_phase1.py
```

`python -m prometheus_gap` is the recommended cross-platform invocation, and the Windows-safe alternative when application-control policy blocks the generated `prometheus-gap.exe`:

```sh
python -m prometheus_gap run
```

The console script `prometheus-gap` accepts the same arguments when it is available. To test the original archive independently, use `prometheus-gap fetch --data data/upstream.csv`. An existing file is verified and left in place. Once the data is cached, training and analysis work offline.

- [Methods and sources](docs/methods.md) explain the three repeated compositions, split design and data limitations.
- [Reference summary](docs/reference.json) includes fold metrics, environment versions and the input checksum.
- [Phase 1 findings](docs/phase1_findings.md) report the multi-seed weighting study and leakage audit; [maths guide](docs/phase1_math_guide.md), [literature check](docs/phase1_literature.md), [professor brief](docs/professor_brief.md) and [roadmap](docs/roadmap.md) accompany it.
- [Changelog](CHANGELOG.md) tracks unreleased work since v0.2.0.
- [Third lab](docs/third-lab.md) explains applicability domains, conformal windows and the `prometheus-gap screen --train-csv ... --candidates-csv ...` CLI. [Phase 3 results](docs/phase3_results.md) summarize the coverage study.
- `runs/baseline/predictions.csv` has one row per record per protocol. Columns after `gap_eV` are model predictions in eV. Row and fold IDs start at zero.
- `runs/baseline/summary.json` contains your run. Use `--out runs/another-name` to keep a separate run.

## Phase 0 baseline results on 4,604 records (four models)

Both evaluations use custom five-fold cross-validation on Matbench v0.1 experimental data. This table is the Phase 0 four-model baseline, kept for continuity; the current `run` command reports all six models, with the Phase 2 rows and mechanism tables in [Phase 2 results](docs/phase2_results.md). The composition split keeps equivalent atomic ratios together. The system split also holds out every other ratio of the same elements. These are exploratory results outside the official leaderboard protocol.

| Model | Composition MAE (eV) | System MAE (eV) | System RMSE (eV) | System R² |
| --- | ---: | ---: | ---: | ---: |
| Training median | 0.976 | 0.976 | 1.744 | −0.456 |
| Ridge | 0.812 | 0.813 | 1.172 | 0.342 |
| Random forest | **0.421** | **0.452** | **0.833** | **0.667** |
| Gradient boosting | 0.573 | 0.589 | 0.923 | 0.592 |

Of the 4,604 records, 2,450 report zero. On the 2,154 positive targets, the forest's system MAE was **0.612 eV**. Always report this subset alongside overall error when discussing applications to gapped materials.

## Where to start

Read [the first lab](docs/first-lab.md) to trace one prediction and implement a linear baseline. See [contributing](CONTRIBUTING.md) for reproduction checks and small research tasks.

The code uses the [MIT license](LICENSE). Data and original literature retain their own terms. This project is independent of the Matbench authors.
