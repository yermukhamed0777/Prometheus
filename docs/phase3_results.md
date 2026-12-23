# Phase 3 results: applicability domains and conformal uncertainty

## Setup

Six base learners from Phase 2 are evaluated with the same fixed seed
(`18012019`), five grouped folds, and the pinned 4,604-row Matbench
`matbench_expt_gap` dataset. Intervals are split-conformal: calibration
residuals come from out-of-fold predictions, and a held-out chemical system
is never used to fit either the model or its applicability-domain tagger.
Nominal coverage levels are `0.90` and `0.80`; calibration strategies are
`naive`, `chemsys`, `mondrian`, and — for the random forest only —
`local_naive`, `local_chemsys`, and `local_mondrian`. Results are also
stratified by the number of training records in a chemical system (`n_s`).

Raw per-row coverage and width tables are written to the untracked
`runs/phase3_uncertainty/` directory; this document records the aggregate
findings and the figure is checked in as `docs/phase3_calibration.png`.

## Main findings

1. **Random-split coverage is optimistic.** Naive split conformal looks close
   to nominal when calibration and test materials are drawn from the same pool,
   because exchangeability approximately holds. That is the wrong diagnostic
   for discovery screening.
2. **Unseen chemical systems break naive intervals.** For the random forest at
   nominal 90% (`alpha=0.1`), naive intervals achieved `0.900` overall. Inside
   seen systems coverage was over-eager at `0.943`, but it fell to `0.885` on
   unseen chemical systems (3,357 rows), below the `0.90` target. The single
   unseen-element row was missed entirely (n=1, so treat that cell as anecdotal).
3. **Mondrian calibration restores marginal coverage at the price of width.**
   Separate residual quantiles bring overall coverage to `0.901`; in-system
   coverage is `0.902` with mean width `1.749 eV`, while unseen systems are
   covered at `0.901` with mean width `2.618 eV`. Global intervals were
   `2.401 eV` wide everywhere. Locally normalized scores cross-validated
   against tree spread shrink mean width further (`1.375 eV` overall for
   `local_naive`), with in-system width `1.166 eV` and unseen-system width
   `1.451 eV`. Unseen-element intervals still do not guarantee conditional
   coverage; that regime was flagged by the tagger, and the study cell has
   only one row.
4. **No conformal method can certify unseen chemistry.** When a candidate
   contains an element absent from training, the calibration set has no
   exchangeable examples; the tagger flags that regime and the screening API
   returns a wide or infinite window instead of a false guarantee.

## Screening CLI

`prometheus-gap screen` applies a chosen base model to candidate formulas read
from CSV. There is no calibration-strategy flag: screening always uses the
regime-aware Mondrian quantiles (dense/sparse `in_system` cells, pooled
`unseen` fallback, then the global quantile). It writes one row per candidate
with the regime tag, point prediction, conformal lower/upper bounds, window
flags, and a rank among passing candidates. All column names and the JSON
summary schema are documented in `docs/third-lab.md`; both
`screen_results.csv` and `screen_summary.json` are written under `--out`, and
the implementation is deterministic for a fixed seed.

## Limitations and reproducibility

The coverage comparison is empirical and limited to the Matbench distribution.
The target is the experimental band gap, not a material's synthesizability or
stability. The regime definitions use observed element sets and chemical-system
counts, so genuinely novel chemistries are out of scope for the guarantee.
To reproduce, run `python scripts/phase3_uncertainty.py` with the fixed seed,
then `python scripts/figure_phase3.py`; the reference gate for Phase 1/2
outputs is unaffected by this phase.
