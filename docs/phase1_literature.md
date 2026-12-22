# Phase 1 literature check · 22 December 2026

Scope: is the Phase 1 question — *how chemical-system representation in
training data changes apparent generalization, and whether row-weighted vs
system-equal averaging changes that picture* — already well studied?

Method: web search for candidate papers, then **DOI metadata verified through
the Crossref API** on 2026-12-22. Only papers whose DOI, title, journal and
year were returned by Crossref are marked **verified** below. Where a claim
comes from a snippet or a preprint that could not be checked in full, it is in
the second section and marked **lead**.

## Verified references

| # | Reference | DOI (verified) | Why it matters here |
|---|---|---|---|
| 1 | Dunn, Wang, Ganose et al. (2020). *Benchmarking materials property prediction methods: the Matbench test set and Automatminer reference algorithm.* npj Computational Materials 6, 138. | 10.1038/s41524-020-00406-3 | Defines Matbench v0.1 and the `matbench_expt_gap` task. The paper itself notes that random splits place points from all chemical systems in train and test, while grouped CV withholds an entire chemical space — i.e. the exact distinction Prometheus calls composition vs system split. Matbench's leaderboard folds are fixed; Prometheus's two protocols are exploratory and outside the leaderboard protocol. |
| 2 | Zhuo, Mansouri Tehrani, Brgoch (2018). *Predicting the Band Gaps of Inorganic Solids by Machine Learning.* J. Phys. Chem. Lett. 9, 1668–1673. | 10.1021/acs.jpclett.8b00124 | Original source of the experimental band-gap dataset behind `matbench_expt_gap`; the Matbench task page states the dataset was deduplicated across reports and filtered where literature values spanned > 0.1 eV. |
| 3 | Ward, Dunn, Faghaninia et al. (2018). *Matminer: An open source toolkit for materials data mining.* Computational Materials Science 152, 60–69. | 10.1016/j.commatsci.2018.05.018 | Standard composition feature toolkit. Prometheus's 145 descriptors (statistics of Z, mass, electronegativity, group, row + elemental fractions + entropy) are a deliberately transparent subset of the Magpie-style features matminer provides. |
| 4 | Meredig, Antono, Church et al. (2018). *Can machine learning identify the next high-temperature superconductor? Examining extrapolation performance of machine learning methods.* Molecular Systems Design & Engineering 3, 819–825. | 10.1039/C8ME00012C | Early, explicit demonstration that standard random CV overestimates extrapolation: leave-one-cluster-out validation on superconductors. Establishes the general principle that split design changes apparent performance. |
| 5 | Stanev, Oses, Kusne et al. (2018). *Machine learning modeling of superconducting critical temperature.* npj Computational Materials 4, 29. | 10.1038/s41524-018-0085-8 | Related LOCO-style benchmark in materials ML; useful as a prior example that chemically grouped validation is not new. |
| 6 | Kapoor & Narayanan (2023). *Leakage and the reproducibility crisis in machine-learning-based science.* Patterns 4, 100804. | 10.1016/j.patter.2023.100804 | General taxonomy of leakage and cross-validation pitfalls across scientific ML; not materials-specific, but the conceptual frame for "what counts as leakage". |
| 7 | Witman & Schindler (2025). *MatFold: systematic insights into materials discovery models' performance through standardized cross-validation protocols.* Digital Discovery 4, 625. | 10.1039/D4DD00250D | **Closest prior work found.** MatFold provides standardized CV protocols with hold-out criteria: random, composition, chemical system (chemsys), element, periodic-table group/row, space group, crystal system, plus data-fraction and nested variants. The accessible article text states that a purely random split caused a ~30% underestimation of expected MAE in a defect-prediction example and notes that a model can extrapolate to an unseen chemical system when the elements themselves appeared in training — the same mechanism as Prometheus's subsystem-overlap diagnostic. |

## Leads (not DOI-verified or not peer-reviewed; do not cite as established)

- **MatFold full text** could not be read (publisher bot-check, ChemRxiv PDF
  returned 403). From the accessible abstract and HTML snippet it is a
  *split-protocol* toolkit. Whether it also reports reweighted (system-equal)
  metrics on fixed predictions is **unverified**; read the full text before
  claiming a gap.
- A ChemRxiv preprint titled *Are we fitting data or noise?* estimates the
  experimental noise of `matbench_expt_gap` at ≈0.14 eV from duplicate
  measurements in the unprocessed source. Useful context for an error floor;
  not peer-reviewed and not checked in full here.
- arXiv:2311.13778 (LLM-extracted band gaps) reports, in a snippet, that 17%
  of the non-metals in `matbench_expt_gap` are labelled as metals in the
  Materials Project. A useful label-noise hypothesis, but a preprint; verify
  before quoting.
- A 2026 JOSS paper on `DataSplits.jl` and a 2026 J. Alloys Compd. paper on
  hydrogen-storage splits both describe random-vs-group-aware splits; they
  were not DOI-verified here and look like conventional restatements of the
  leakage argument rather than system-weighting studies.

## What this means for the novelty claim

1. **Split design is not novel.** Grouped CV by composition and by chemical
   system, LOCO-style extrapolation tests, and element/periodic-table holdouts
   are established (Dunn 2020; Meredig 2018; Witman & Schindler 2025).
2. **The leakage mechanism is known in the abstract.** MatFold already
   connects unseen chemical systems with element-level extrapolation and
   reports that random splitting can understate error by ~30% in one case.
   Prometheus's subsystem-overlap and near-duplicate numbers are a concrete,
   reproducible measurement on `matbench_expt_gap`, not a new theory.
3. **Possible open angle.** Our searches did not surface a study that compares
   **row-weighted vs chemical-system-equal (macro-system) averaging of the
   same fixed out-of-fold predictions** on `matbench_expt_gap` with
   multi-seed cluster-bootstrap intervals and model-ranking stability. That is
   an evaluation-aggregation question, distinct from which split is chosen.
   This is a "not found in a bounded search" statement, not a priority claim.
4. **Before approaching a professor:** read MatFold in full (and check its
   supplementary weighting details), check papers citing Matbench that
   critique its evaluation; ask the professor whether macro-system evaluation
   is known in the materials-informatics community.

## Reproducible search queries used

- `matbench machine learning benchmark materials property prediction`
- `matbench expt_gap evaluation critique data leakage composition duplicates DOI`
- `leave-one-cluster-out LOCO cross-validation materials Meredig DOI`
- `MatFold standardized cross-validation protocols Witman Schindler chemical system split`
- `data splitting strategies materials informatics chemical system holdout extrapolation benchmark DOI`
- `leakage and the reproducibility crisis in machine learning`

Verified on 2026-12-22 via `api.crossref.org/works/<DOI>`; any new candidate
should be checked the same way before it is added to the table.
