# Phase 1 findings · chemical-system weighting and leakage

Status: **multi-seed** results for Phase 1B, **verified** for the baseline
gates (with one documented environment deviation), **single-run** leakage
diagnostics, **DOI-verified** literature check, figure generated from script.
Raw data and row-level predictions stay under `runs/` (gitignored).

## Headline

On the 1,246 rows that are paired across both protocols at the original seed,
the random forest's MAE rises by **+26.2%** when whole chemical systems are
withheld if every row is weighted equally. Weight every chemical system
equally instead and the rise falls to **+15.7%** (95% cluster-bootstrap CI
12.6–19.2%). The **+26% vs +16%** observation from publication verification
**holds up across five predeclared seeds**; it is not a single-seed fluke, and
it is not driven solely by singleton systems: the inverse-log weighting gives
+19.8% (CI 16.3–23.7%).

![Phase 1 weighting figure](phase1_weighting.png)

## Phase 1B · multi-seed weighting study

Protocol: seeds `18012019, 42, 101, 2024, 7777`; the four Phase 0 models with
unchanged hyperparameters; 5-fold grouped CV; the *same* out-of-fold
predictions scored three ways. 2,000 cluster-bootstrap resamples at the
chemical-system level; 95% percentile intervals. Matched rows per seed:
1,246 / 1,251 / 1,200 / 1,254 / 1,253 (positive-gap matched rows: 757 / 756 /
736 / 763 / 770).

### Paired change on matched rows, random forest

| Weighting | Composition MAE | System MAE | ΔMAE (eV) | Relative change (mean ± SD over 5 seeds) | 95% cluster CI (relative) | Per-seed relative |
|---|---:|---:|---:|---:|---|---|
| `row` | 0.3236 | 0.4085 | +0.0849 ± 0.0077 | **+26.2% ± 2.4** | 22.1% – 31.0% | 27.4, 27.7, 23.9, 23.4, 28.8 |
| `system_equal` | 0.3753 | 0.4343 | +0.0590 ± 0.0099 | **+15.7% ± 2.7** | 12.6% – 19.2% | 17.3, 16.8, 14.7, 11.5, 18.5 |
| `inverse_log` | 0.3534 | 0.4234 | +0.0700 ± 0.0089 | **+19.8% ± 2.6** | 16.3% – 23.7% | 21.2, 21.1, 18.3, 16.1, 22.6 |

Positive-gap matched rows only (random forest):

| Weighting | Composition MAE | System MAE | Relative change | 95% cluster CI |
|---|---:|---:|---:|---|
| `row` | 0.3702 | 0.4842 | +30.8% ± 3.4 | 25.6% – 36.4% |
| `system_equal` | 0.5551 | 0.6097 | +9.9% ± 2.6 | 6.5% – 13.6% |
| `inverse_log` | 0.4707 | 0.5527 | +17.4% ± 2.9 | 13.4% – 21.7% |

Other models (matched rows, relative change, 5-seed mean):

| Model | `row` | `system_equal` | `inverse_log` |
|---|---:|---:|---:|
| median | 0.0% | 0.0% | 0.0% |
| ridge | +2.1% | +1.4% | +1.7% |
| forest | **+26.2%** | **+15.7%** | +19.8% |
| boosting | +6.1% | +3.7% | +4.6% |

The effect is specific to the forest; ridge and boosting are barely sensitive
to withholding systems, and the median never changes. Both relative intervals
lie entirely above zero, and the `row` and `system_equal` intervals do not
overlap.

### Aggregate MAE on all 4,604 rows (5-seed mean ± SD)

| Protocol | Model | `row` | `system_equal` | `inverse_log` |
|---|---|---:|---:|---:|
| composition | forest | 0.4292 ± 0.0052 | 0.4588 ± 0.0051 | 0.4510 ± 0.0051 |
| composition | boosting | 0.5795 ± 0.0042 | 0.6014 ± 0.0043 | 0.5957 ± 0.0042 |
| composition | ridge | 0.8100 ± 0.0024 | 0.8370 ± 0.0028 | 0.8301 ± 0.0027 |
| composition | median | 0.9760 | 0.9758 | 0.9760 |
| system | forest | 0.4536 ± 0.0031 | 0.4669 ± 0.0022 | 0.4634 ± 0.0024 |
| system | boosting | 0.5876 ± 0.0050 | 0.6034 ± 0.0050 | 0.5992 ± 0.0050 |
| system | ridge | 0.8137 ± 0.0025 | 0.8378 ± 0.0022 | 0.8317 ± 0.0023 |
| system | median | 0.9760 | 0.9758 | 0.9760 |

Seed `18012019` reproduces `runs/baseline_check` exactly (forest composition
row-weighted MAE 0.421418, system 0.452132 eV).

### Model ranking

The ranking is **forest → boosting → ridge → median** on every seed, protocol,
weighting and slice. Zero rank changes occurred between the two protocols or
between `row` and `system_equal`. The weighting changes the *size* of the
generalization gap, not the winner.

### Negative (unphysical) predictions

Over 5 seeds × 4,604 rows × 2 protocols = 46,040 predictions per model:

| Model | Composition protocol | System protocol |
|---|---|---|
| median | 0 | 0 |
| ridge | 3,978 (17.3%), min −2.03 eV, mean magnitude 0.37 | 3,984 (17.3%), min −2.08 eV |
| forest | 0 | 0 |
| boosting | 3,379 (14.7%), min −0.47 eV | 3,349 (14.5%), min −0.50 eV |

The forest cannot predict below zero because every leaf average is of
non-negative labels; that is an accidental constraint, not a physics prior.
Phase 2 tests an explicit non-negative head.

### Chemical-system size distribution

4,604 rows in 3,705 chemical systems; 86.8% of systems are singletons and
69.8% of rows sit in singleton systems; only 8.4% of rows belong to systems
with ≥ 5 rows. Largest: Ge–Si (23 rows), As–Ga–In–P (17), Bi–Se–Te (14),
Cu–In–Se (14), As–Ga–P (11). This is why weighting can move the average so
much: the matched-row set is enriched in the large systems.

## Phase 1C · leakage diagnostics (seed 18012019 assignment)

- **Near-duplicate compositions.** 127 pairs of distinct compositions in the
  same chemical system have TV distance ≤ 0.02; **6** of those pairs have
  labels differing by > 1 eV. Example pairs such as `Rh0.67S2`/`RhS3` differ
  by TV 0.001 — formula-only descriptors cannot tell them apart.
- **Label conflicts.** 91 chemical systems contain ≥ 2 distinct compositions
  with labels spanning ≥ 1 eV (largest spans: F–Rb 0.0–10.4 eV, H–N–O–P
  0.0–6.8 eV, Gd–O 0.0–5.3 eV, B–Pr 0.0–4.9 eV).
- **Nearest training neighbour.** Under the composition split, 3.8% of test
  rows have a training row with TV ≤ 0.02 (11.5% ≤ 0.05); median nearest TV
  0.167. Under the system split, 1.7% (4.8%) are within 0.02 (0.05) of a
  *different-system* training row; median nearest TV 0.200.
- **Subsystem overlap.** Under the system split, **62.7%** of test rows have a
  strict subset of their elements in training (e.g. `O–Si` in training while
  `O–Si–Ti` is tested) and 30.0% have a strict superset; only 16.3% have
  neither. "Unseen chemical system" therefore usually means new *combination*
  of already-seen elements, not new chemistry.
- **Rare elements.** Under a < 10 training-row threshold, only 0.02% of test
  rows contain an unsupported element. Element-support starvation is not what
  drives the system-split error.

## Phase 1A · baseline and environment

- `python -m pytest -q`: **37 passed** (full suite on the current tree).
- `scripts/check_run.py runs/baseline_check`: verified 4,604 held-out rows,
  group assignments and 16 MAEs for each protocol.
- Reference comparison: median identical, ridge max diff 1.2e-14, boosting
  max diff 2.3e-3, forest max diff 5.2e-3. **Max MAE difference is 2.56e-3 eV**
  (system / `seen_in_composition_split` / forest); on the `all` slice the max
  MAE difference is 5.6e-4 eV. The 2.56e-3 eV figure exceeds §8's 1e-3 eV
  threshold, so it is reported as **unexplained except for environment drift**:
  this host blocks the reference Python 3.13.9 / pymatgen 2026.5.4 wheels under
  Windows Application Control (DLL load failures), so the run used Python
  3.12.13 with pymatgen 2026.10.24 / pymatgen-core 2026.12.15 and the same
  numpy/scipy/scikit-learn versions. Bitwise reproduction needs the reference
  environment.
- **Fetch routes now both verified live.** `prometheus-gap fetch` (archive)
  previously failed with HTTP 403 because the Materials Project archive rejects
  Python's default User-Agent. `dataset.fetch` now sends
  `User-Agent: prometheus-gap/0.1`; both the archive and `--mirror` routes
  download and hash to the pinned `db705b65…be5f0` CSV digest.

## What is NOT claimed

- No novelty claim: chemical-system splitting and extrapolation-aware CV are
  established (Meredig 2018; Dunn 2020; MatFold 2025). See
  `docs/phase1_literature.md`.
- The leakage numbers are from one seed's fold assignment; they are
  descriptive diagnostics, not bootstrap-estimated.
- No causal claim that *only* system size causes the +26% → +16% drop; the
  positive-only gap (31% → 10%) suggests the zero-gap/metallic rows and system
  composition interact, and that is an open question.
- Not tested: other feature sets, hyperparameters, neural models, or external
  datasets.
