# Roadmap · from formula-only baselines to structure-aware models

Each phase has an entry gate that must be satisfied before the next one starts.
The gate is evidence, not enthusiasm: a result, a command and an honest
limitation.

## Phase 0 — Classical ML foundation (complete)

Fixed features, four regressors, two grouped five-fold protocols, checksum-
verified data, an independent verifier and a reproducible figure. Published in
v0.1.0.

## Phase 1 — Generalization and data leakage (this release)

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

**Exit gate.** `scripts/check_study.py` passes on `runs/phase1_multiseed`;
weighted metrics are reproduced from exported predictions with the standard
library alone; the +27%/+17% observation is either replicated with CIs or
corrected; the literature note names what is already known.

## Phase 2 — Own PyTorch neural network (weeks 2–3)

**Entry gate.** Phase 1 findings frozen; `runs/phase1_multiseed/` unchanged.

- Input: the same 145 descriptors. `StandardScaler` fit on the training fold
  only, never on held-out rows.
- Architecture: 2–3 hidden layers, ReLU/SiLU, dropout, MSE loss; compare
  linear output against a non-negative head (`Softplus`) for band gaps.
- Early stopping: an inner validation split of the training fold grouped by
  chemical system, so the outer folds stay untouched.
- Report both row-weighted and system-equal MAE on identical outer folds and
  the same three slices as Phase 0.
- **Exit gate.** Beats or matches ridge on both protocols at 5 seeds, or the
  failure is explained with learning curves.

## Phase 3 — Uncertainty and model comparison (weeks 4–5)

**Entry gate.** Phase 2 network trains reproducibly from a fixed seed.

- Deep ensembles (5–10 seeds) or MC dropout vs random-forest tree spread.
- Calibration: PICP at 80/90/95%, interval sharpness, Spearman correlation
  between predicted uncertainty and absolute error.
- Stratify by seen vs unseen chemical systems, system size, and rare-element
  rows. Expect uncertainty to be under-confident nearest systems with
  sub-system training support.
- **Exit gate.** A calibration table where every method has both coverage and
  sharpness reported.

## Phase 4 — Crystal graph neural networks (weeks 6–9)

**Entry gate.** Phases 2–3 complete; an approved GPU/HPC budget exists.

- CGCNN or ALIGNN-style models need structures. `matbench_expt_gap` is
  formula-only; use a structure-bearing benchmark (`matbench_mp_gap` for DFT
  or an experimental structure set) and keep it clearly distinct.
- Keep heavy dependencies behind an optional extra; CPU tests must still pass.
- **Exit gate.** Same grouped splits and metrics as Phase 1 plus a statement
  that the experimental/DFT label gap is not being compared naively.

## Phase 5 — Professor collaboration and HPC (months 3–4)

**Entry gate.** A v0.2 release with external reproduction reports and
documented limitations.

- Approach a CityUHK materials science / ML professor with
  `docs/professor_brief.md`, the figure and the open questions.
- Scale multi-seed GNN + uncertainty ablations on HPC.
- Add experimental domain knowledge: polymorphs, defects, measurement
  conditions. The long-term goal is an external, untouched experimental test
  set that nobody in the project has seen.
