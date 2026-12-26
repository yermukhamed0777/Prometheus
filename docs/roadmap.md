# Roadmap · from formula-only baselines to structure-aware models

Each phase has an entry gate that must be satisfied before the next one starts.
The gate is evidence, not enthusiasm: a result, a command and an honest
limitation. Phases 0–3 have shipped; Phase 4–5 and the from-scratch network
remain future work.

## Phase 0 — Classical ML foundation (complete, v0.1.0)

Fixed features, four regressors, two grouped five-fold protocols, checksum-
verified data, an independent verifier and a reproducible figure. Published in
v0.1.0.

## Phase 1 — Generalization and data leakage (complete, v0.1.0)

**Question.** How does chemical-system representation in training data change
apparent generalization, and how much of the "unseen system" gap is still
interpolation inside a chemical family?

- **1A** Reproduce the baseline; record every environment difference.
- **1B** Five predeclared seeds × three weightings (row, system-equal,
  inverse-log) with chemical-system cluster bootstrap CIs and ranking checks.
- **1C** Composition-distance neighbours, subsystem overlap, label conflicts,
  rare-element support.
- **1D** DOI-verified literature check; no novelty claim without it.
- **1E** Findings, professor brief and a maths guide the owner can defend.

**Exit gate (met).** `scripts/check_study.py` passes on
`runs/phase1_multiseed`; weighted metrics are reproduced from exported
predictions with the standard library alone; the +27%/+17% observation was
replicated with CIs; the literature note names what is already known.

## Phase 2 — Neural and hurdle baselines, mechanism decomposition (complete, v0.2.0)

**Shipped.** The released neural baseline is a scikit-learn
`MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=300)` pipeline fit inside
the same five grouped folds, with `StandardScaler` fit on the training fold
only. A hurdle model adds a logistic `Eg > 0` stage and a positive-only random
forest. The release also adds pre-registered cardinality buckets
(`n_s = 1`, `2-4`, `5-15`, `>15`), a leave-top-k-systems-out concentration
curve, a per-system leverage ledger, and an external-CSV audit
(`prometheus-gap audit --csv PATH`).

**Not shipped.** A from-scratch PyTorch network is still a student exercise in
`docs/second-lab.md`; it is not the shipped Phase 2 model. Deep learning on
structures is not part of this phase.

**Exit gate (met).** The new baselines were evaluated on both grouped protocols
at five seeds; the MLP and hurdle beat or match ridge on both protocols, and
the failure modes are reported in `docs/phase2_results.md`.

## Phase 3 — Applicability domains and conformal screening (complete; v0.3.0 pending)

**Unreleased.** [Held-out coverage](heldout_phase3.md) now evaluates the three learners using disjoint fit, calibration and test groups.

A training-only applicability-domain tagger (`in_system` with
dense/sparse cells, `unseen_chemsys`, `unseen_element`), split-conformal
quantiles with the documented finite-sample rank and infinity guard, Mondrian
and local-normalization calibration, and the `prometheus-gap screen` CLI. A
three-learner coverage study (`forest`, `mlp`, `hurdle`) reports coverage and
mean width for six calibration strategies. The study's calibration and
coverage evaluation share one out-of-fold residual vector, so its per-stratum
Mondrian cells are in-sample diagnostics; width differences and the naive
seen/unseen split are the informative results.

**Not shipped.** Deep ensembles (5–10 seeds), MC dropout, and a broader
uncertainty model-comparison table were considered but not built. The study
covers three prediction models, not all six.

**Exit gate (met).** A calibration table reports coverage and sharpness for
every evaluated strategy, with the unseen-element cell marked anecdotal
(`n=1`) and screening marking non-exchangeable candidates `uncalibrated`.

## Phase 4 — Crystal graph neural networks (future, not started)

**Entry gate.** Phases 2–3 complete; an approved GPU/HPC budget exists.

- CGCNN or ALIGNN-style models need structures. `matbench_expt_gap` is
  formula-only; use a structure-bearing benchmark (`matbench_mp_gap` for DFT
  or an experimental structure set) and keep it clearly distinct.
- Keep heavy dependencies behind an optional extra; CPU tests must still pass.
- **Exit gate.** Same grouped splits and metrics as Phase 1 plus a statement
  that the experimental/DFT label gap is not being compared naively.

## Phase 5 — Professor collaboration and HPC (future, not started)

**Entry gate.** A released version with external reproduction reports and
documented limitations.

- Approach a CityUHK materials science / ML professor with
  `docs/professor_brief.md`, the figure and the open questions.
- Scale multi-seed GNN + uncertainty ablations on HPC.
- Add experimental domain knowledge: polymorphs, defects, measurement
  conditions. The long-term goal is an external, untouched experimental test
  set that nobody in the project has seen.
