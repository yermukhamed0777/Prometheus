# Phase 1 maths guide · every design decision you should be able to defend

This is the short version of the mathematics and machine learning behind
Prometheus Phase 1. Each section ends with the question a professor is most
likely to ask.

---

## 1. Why random cross-validation leaks in this dataset

A random K-fold split assigns **records** to folds. Two records with the same
chemical formula, or with the same elements in the same proportions, can land
on opposite sides of the split. The model then sees the answer during training.

Prometheus therefore uses **grouped K-fold cross-validation**:

- **Composition protocol** — groups are canonical composition keys, e.g.
  `Cu1.8S1` and `Cu9S5` share the key `Cu:0.642857…|S:0.357143…`. The entire
  group goes to one fold. This removes *duplicate-formula* leakage.
- **System protocol** — groups are chemical systems (the unordered set of
  elements, e.g. `Cu-S`). No row with Cu and S appears in training when a Cu–S
  row is tested. This removes *same-family* leakage.

Grouped CV answers a harder question: *how well does the model predict a
material whose element combination was never seen?* It is still optimistic.
Phase 1C measures how optimistic:

- Many test rows sit very close (total-variation distance ≤ 0.02) to a training
  composition even in the system split, because solid solutions of related
  systems exist.
- Most test systems are a **strict superset** of a training system
  (`O–Si–Ti` is tested after `O–Si` was trained). The model has learned
  element-level trends; "new system" does not mean "no relevant training data".

**Question to answer.** *"What is the difference between a random split and a chemical-system grouped split?"* — Random split leaks rows; grouped split withholds all rows sharing a group; it is a stricter, more realistic extrapolation test but not automatically a clean one.

---

## 2. Weighting: who counts in an average?

Every metric in Phase 0 is a **row-weighted** average. If a chemical system has
50 rows and another has 1, the 50-row system controls 50/51 of the loss.

With a slice of $N$ rows, $S$ distinct systems, and system $s$ containing $n_s$
rows, the general weighted MAE is

$$\mathrm{MAE}_w = \sum_{i=1}^{N} w_i \, |y_i - \hat y_i|, \qquad \sum_i w_i = 1 .$$

Three choices:

| Scheme | per-row weight $w_i$ | system $s$ total weight | what it means |
|---|---|---|---|
| `row` | $1/N$ | $n_s/N$ | Phase 0 baseline; big systems dominate |
| `system_equal` | $1/(S\, n_s)$ | $1/S$ | every chemical system counts equally |
| `inverse_log` | $\propto 1/\log(1+n_s)$ | proportional to $n_s/\log(1+n_s)$ | sensitivity check: singletons still weigh more than in `system_equal`, but a system of 5 and a system of 50 are almost alike |

### Worked example (sizes 1, 1, 8)

Rows: system A (1 row), B (1 row), C (8 rows), $N=10$, $S=3$.

- **row**: every row $0.1$; A gets 10%, B 10%, C **80%** of the total weight.
- **system_equal**: A row $1/3$; B row $1/3$; each C row $1/(3\cdot8)=1/24$.
  Totals: A 33.3%, B 33.3%, C **33.3%**.
- **inverse_log**: A and B row $1/\ln 2 = 1.443$; C row $1/\ln 9 = 0.455$.
  Normalising: A 22.1%, B 22.1%, C **55.8%** (total weight 6.526).
  C still matters more than in `system_equal`, but far less than in `row`.

If the +27% to +17% drop survives all three schemes and five seeds, it is not
an artefact of singleton systems. If it only appears under `system_equal`, it
is a statement about small systems.

RMSE and $R^2$ use the same weights; weighted $R^2 = 1 - \mathrm{MSE}_w /
\mathrm{Var}_w(y)$ with $\mathrm{Var}_w(y)=\sum_i w_i (y_i-\bar y_w)^2$.

**Question to answer.** *"Why not simply drop small systems?"* — Dropping data changes the test set and destroys comparability. Weighting changes only the summary of the same held-out predictions.

---

## 3. Paired comparison: `system` vs `composition`

The two protocols produce predictions for the **same 4,604 rows** under the
same seed, but only 1,246 rows are "matched": rows whose chemical system *does*
appear in the composition-training split. On those rows the comparison is
paired — same target $y_i$, same model, only the training data changed.

$$\Delta\mathrm{MAE} = \mathrm{MAE}(\text{system}) - \mathrm{MAE}(\text{composition}), \qquad \text{relative} = \Delta\mathrm{MAE}/\mathrm{MAE}(\text{composition}).$$

Relative changes can be misleading when the baseline is tiny, so always report
both the eV difference and the percentage.

---

## 4. Cluster bootstrap confidence intervals

We want a 95% interval for the paired delta without assuming normal errors.
The rows are **not independent**: eight compositions of one chemical system
share training data and chemistry. Resampling rows would treat them as
independent and give intervals that are too narrow.

**Cluster bootstrap** resamples chemical systems with replacement:

1. For each bootstrap replicate $b=1,\dots,B$ (here $B=2000$), draw $S$ systems
   with replacement.
2. Keep every row of every drawn system (a drawn system appears twice if
   drawn twice).
3. Recompute the weighted MAEs for both protocols on the resampled cluster
   multiset and record $\Delta^{(b)}$.
4. The 95% CI is the 2.5th and 97.5th percentile of $\{\Delta^{(b)}\}$.

Recomputing metrics under cluster resampling is a ratio of sums
($\sum w_i |e_i| / \sum w_i$ over resampled clusters), which is why the code
resamples cluster totals and divides. The RNG seed is fixed, so the interval is
reproducible. With only one system the bootstrap returns a point interval —
that is honest: there is no cluster-level information to resample.

**Question to answer.** *"Why cluster bootstrap rather than a t-test over rows?"* — Rows are correlated within a system; the cluster is the unit that was split, so it must be the unit that is resampled.

---

## 5. Composition distance and why formulas are not enough

Each formula becomes a 118-dimensional fraction vector $x$ over elements
$Z=1\dots118$, $\sum_Z x_Z = 1$. The distance we use is **total variation**:

$$\mathrm{TV}(a,b) = \tfrac12 \sum_{Z=1}^{118} |a_Z - b_Z| \in [0,1].$$

It equals the largest possible difference in element fraction between the two
compositions, and equals 0.01 between `Si0.8Ge0.2` and `Si0.79Ge0.21`. The
nearest-training-neighbour audit computes the smallest TV to any training row
for every test row, under both protocols.

Why descriptors can still fail: two materials with identical or nearly
identical formula vectors get identical descriptors (mean, variance, entropy,
fractions). A deterministic model must predict the same value for both. If the
dataset contains different labels — e.g. polymorphs, different measurement
conditions, or `Cu1.8S1` (2.30 eV) vs `Cu9S5` (0.00 eV), which are the same
composition — no formula-only model can be right on both. A higher-capacity
neural network will not fix this; only structure or experimental metadata
can.

**Question to answer.** *"Why is BeO predicted as 2.05 eV when the label is 10.39 eV?"* — The features contain composition statistics only; the training set has other oxides and the tree ensemble extrapolates an elemental trend. It has never seen a wide-gap oxide with this combination and cannot distinguish structure.

---

## 6. Negative band gaps and unclipped regression

Ridge and tree models are unconstrained regressors. Nothing stops them
predicting −0.2 eV for a metal or a material whose neighbours all have zero
gap. A negative band gap is unphysical. Phase 0 keeps predictions unclipped so
the raw model behaviour is visible; Phase 1 counts the negatives per model and
protocol; Phase 2 tests a non-negative output head (`Softplus`) against the
linear one.

**Question to answer.** *"Would clipping at zero improve MAE?"* — On the 2,450 zero-gap rows clipping can only help; on positive rows it can hurt. It must be tested on identical folds, not assumed.

---

## 7. Model ranking stability

If model A beats model B under row weighting but loses under system-equal
weighting, the benchmark's "winner" depends on the choice of average. That is
a finding about the evaluation, not about the models. The study computes the
full ranking of `median`, `ridge`, `forest`, `boosting` per seed, protocol and
weighting, and the aggregate table counts how often the best model changes.

**Question to answer.** *"Which model is best on this benchmark?"* — The honest answer names the protocol, the weighting and whether the ranking is stable across seeds. If the ranking flips under system-equal weighting, say so.
