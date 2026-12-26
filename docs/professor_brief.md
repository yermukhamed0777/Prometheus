# Research brief · How does chemical-system representation change apparent generalization in materials ML?

**For:** CityUHK materials science / machine-learning faculty
**From:** owner of Prometheus (open-source benchmark, `github.com/yermukhamed0777/Prometheus`, MIT)
**Date:** 24 December 2026 · **Status:** Phase 3 results (applicability domains, conformal screening), not yet peer-reviewed

## Question

When a materials ML model is tested on "new" materials, how much of the
apparent generalization gap depends on **how chemical systems are represented
in training data and in the error average**, rather than on the model itself?

## Setup

- Dataset: `matbench_expt_gap` (Matbench v0.1; 4,604 experimental band gaps,
  2,450 of them zero; 3,705 chemical systems; formula-only input).
- Features: 145 structure-free descriptors (element fractions, mixing entropy,
  weighted statistics of Z, mass, electronegativity, group, row).
- Models: training median, ridge (α=10), random forest (100 trees), gradient
  boosting (100 stages), fixed hyperparameters. These are the Phase 0/1
  baselines; Phase 2 added a scikit-learn `MLPRegressor(64, 32)` pipeline and
  a hurdle model.
- Two grouped 5-fold protocols: **composition** (duplicate-formula groups held
  out) and **system** (all compositions sharing a set of elements held out).
- Five predeclared seeds; the same out-of-fold predictions scored with
  row weights, **chemical-system-equal** weights, and an inverse-log
  sensitivity check; 95% intervals by cluster bootstrap over chemical systems.
- Reproducibility: `prometheus-gap run` and the study are verified from
  exported predictions by standard-library scripts.

## Result (random forest, paired rows seen in the composition split)

| Weighting of the error average | Composition split MAE | System split MAE | Error increase |
|---|---:|---:|---:|
| Equal weight per record (standard) | 0.324 eV | 0.409 eV | **+26.2%** (95% CI 22.1–31.0%) |
| Equal weight per chemical system | 0.375 eV | 0.434 eV | **+15.7%** (95% CI 12.6–19.2%) |
| Inverse-log system size | 0.353 eV | 0.423 eV | +19.8% (16.3–23.7%) |

The ranking (forest > boosting > ridge > median) never changes. Positive-gap
rows only: +30.8% → +9.9% between row and system-equal weighting. The
headline 27% → 17% observation reproduces on all five seeds.

**Since this brief (24 December 2026).** Phase 2 shipped a scikit-learn
`MLPRegressor(64, 32)` and a hurdle baseline plus a cardinality decomposition;
the forest's row-weighted penalty (+30.8%) falls to +9.9% when each chemical
system is weighted equally, and large solid-solution families carry most of
it. The [unreleased Phase 3 study](heldout_phase3.md) reports 90.11% forest coverage for a 90% interval on separate chemical-system test folds. The earlier diagnostic used training-only applicability-domain tags and split-conformal
screening for three learners (`forest`, `mlp`, `hurdle`). For the forest at
nominal 90%, composition protocol, seed 18012019, a naive interval covered
0.943 of seen systems but 0.885 of unseen ones; regime-aware quantiles moved
the unseen-system cell to 0.901 at 2.618 eV mean width versus 1.749 eV
in-system. Because calibration and scoring use the same out-of-fold residuals,
that coverage table is an in-sample diagnostic; the width cost and the
seen/unseen split are the evidence. A candidate containing an unseen element
is marked `uncalibrated`, never ranked.

**Mechanism we can already measure.** In the "unseen system" split, 62.7% of
test rows still have a strict subset of their elements in training (e.g.
`O–Si` seen, `O–Si–Ti` tested), and 1.7% sit within total-variation distance
0.02 of a *different-system* training composition. There are 127 such
near-duplicate composition pairs, 6 with labels differing by > 1 eV. So a
system holdout is mostly an element-combination holdout, not new chemistry.

## Where this sits in the literature

Grouped and extrapolation-aware validation is established: leave-one-cluster-
out (Meredig et al. 2018, DOI 10.1039/C8ME00012C), Matbench's discussion of
grouped chemical-space splits (Dunn et al. 2020, DOI 10.1038/s41524-020-00406-3),
and MatFold's standardised chemical hold-out protocols (Witman & Schindler
2025, DOI 10.1039/D4DD00250D). We make no priority claim. Our angle is that
**the reported size of the generalization gap is itself a function of the
weighting of the error average**, demonstrated on a public benchmark with
cluster-bootstrap uncertainty and an independent verifier.

## Next steps and what collaboration would unlock

1. **Model dependence:** the Phase 2 matched-positive comparison already
   measures the weighting effect for formula models at five seeds: forest
   `+30.8%` → `+9.9%`, MLP `+39.4%` → `+11.4%`, hurdle `+23.9%` → `+9.1%`,
   ridge `+2.7%` → `+1.2%` between row and system-equal averaging. The open
   question is whether a structure-based CGCNN on a DFT dataset preserves the
   pattern; Phase 4 is designed but not run.
2. **Experimental domain input:** are the large-within-system label conflicts
   (91 systems spanning ≥ 1 eV; e.g. F–Rb 0.0–10.4 eV) data errors, polymorphs
   or measurement-condition effects? Domain curation could define a cleaner
   external test set.
3. **HPC-scale evaluation:** multi-seed GNN + uncertainty ablations on a
   structure-bearing benchmark, with an untouched external test set.

**Ask:** 30 minutes of feedback on whether macro-system evaluation is known or
used in the materials-informatics community, and whether a small curated
external band-gap test set (compositions + structures + conditions) is
feasible as a student collaboration.

*Full numbers, limitations and non-claims: `docs/phase1_findings.md`;
maths walkthrough: `docs/phase1_math_guide.md`; literature table:
`docs/phase1_literature.md`.*
