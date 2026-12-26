# Second lab · Why does the unseen-system penalty shrink?

**Goal** — derive and check the cluster-size decomposition yourself, then build a small
neural network from scratch without leaking held-out information.

## 1. The exact decomposition

Let chemical system `s` contain `n_s` records, with `N = Σ n_s` records and `S` systems.
Write `A_s^p` for the mean absolute error of a fixed model on system `s` under protocol
`p ∈ {composition, chemsys}`. The two averages in the paper are

```text
MAE_row^p = Σ_s (n_s / N) A_s^p
MAE_sys^p = Σ_s (1 / S)   A_s^p
```

and the reported penalty is `Δ^p = MAE_sys^p − MAE_row^p`. Suppose systems are grouped
into cardinality buckets `b` (`n_s = 1`, `2–4`, `5–15`, `>15`) with `N_b` records and
`S_b` systems, and let `δ_b = (1/S_b) Σ_{s∈b} A_s^sys − (1/N_b) Σ_{s∈b} n_s A_s^comp`.
Then the transformation is exact, not a regression:

```text
Δ_w = Σ_b w_b δ_b,        w_b = N_b/N   (row)
                          w_b = S_b/S   (system-equal)
```

Subtracting the two weightings gives the ledger for the difference between the two
headlines:

```text
Δ_row − Δ_sys = Σ_b (N_b/N − S_b/S) δ_b.
```

Every term is computable from out-of-fold predictions alone. There is no bootstrap
inside the identity.

### Check it with the recorded forest results

Mean of five seeds, all 4,604 records and 3,705 systems:

| bucket | records | systems | row weight | system weight | δ_b (eV) | contribution to Δ_row | to Δ_sys |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3,215 | 3,215 | 0.6983 | 0.8677 | +0.0012 | +0.0009 | +0.0011 |
| 2–4 | 1,002 | 439 | 0.2176 | 0.1185 | +0.0416 | +0.0091 | +0.0049 |
| 5–15 | 347 | 49 | 0.0754 | 0.0132 | +0.1807 | +0.0136 | +0.0024 |
| >15 | 40 | 2 | 0.0087 | 0.0005 | +0.0966 | +0.0008 | +0.00005 |
| **sum** | 4,604 | 3,705 | 1 | 1 | | **+0.0244** | **+0.0084** |

The identity explains the pattern without a hand-wave:

- **Singletons cannot show a split penalty.** Their whole system is one row, so
  deleting that row changes nothing about the held-out example. The audit plus grouped
  split make `δ_1 ≈ 0`.
- **Multi-record systems carry the error**, especially solid-solution families. The
  forest reaches MAE 0.150 eV on `5–15` records under the composition split but 0.331 eV
  under the whole-system split.
- **Row weighting over-represents exactly those large families.** The `5–15` bucket is
  7.5% of rows but only 1.3% of systems. Switching to system-equal weighting cuts its
  influence almost six-fold, so the average penalty falls.

The same arithmetic for positive gaps only (`N = 2,154`, `S = 1,618`) gives row
`+0.0429` eV and system-equal `+0.0127` eV from the same bucket `δ_b` values, now
weighted by 0.6458/0.8597, 0.2010/0.1150, 0.1346/0.0241 and 0.0186/0.0012. Do the four
products on paper and compare with `docs/phase2_results.md`.

**A caution about the matched positive subset.** On the 757 rows whose system is seen
in the composition split and whose gap is positive, the forest row penalty is
`+0.1140` eV (`+30.8%`) and the system-equal penalty is `+0.0547` eV (`+9.9%`). The
decomposition there has a **negative** singleton `δ_1 = −0.1520` eV on 58 rows: the
composition split is slightly worse than the system split for that small set. With only
58 rows this term is noisy. Its weight difference is large (0.0766 vs 0.2283), so it
contributes substantially to the gap. Do not turn that sign into a claim until the
cluster bootstrap says it is stable.

## 2. Reproduce the table from the JSON

Run the Phase 2 study once (about seven minutes on one core), then:

```python
import json, statistics as st

d = json.load(open("runs/phase2_mechanism/mechanism.json"))
reports = d["reports"]
for b in ("1", "2-4", "5-15", ">15"):
    for label in ("all", "positive"):
        rows = [r["cardinality"][label][b] for r in reports]
        n, s = rows[0]["n"], rows[0]["systems"]
        delta = st.mean(x["models"]["forest"]["delta_eV"] for x in rows)
        print(label, b, n, s, f"{delta:+.4f}")
```

Check that the row-weighted and system-weighted sums reproduce the direct `paired_delta`
output. If they do not, your bucket assignment or masking convention is wrong.

## 3. From scratch · a two-layer network with honest scaling

**Shipped baseline.** The Phase 2 neural baseline released in
`src/prometheus_gap/experiment.py` is a scikit-learn `MLPRegressor(64, 32)`
pipeline with a training-fold `StandardScaler`, not the from-scratch network
below. This section is a student exercise that reproduces the same protocol;
it is not the shipped Phase 2 model.

**Inputs.** 145 descriptors per formula from `describe(formula).features`. Use the
`composition` grouped folds from the package; never make a random row split.

**Forward pass** for a network with `h` ReLU hidden units:

```text
z1 = X W1 + b1          (n × h)
h1 = max(z1, 0)
yhat = h1 w2 + b2       (n,)
```

**Loss gradients.** For MSE `L = mean((yhat − y)^2)`:

```text
dL/dyhat = 2 (yhat − y) / n
dL/dw2 = h1ᵀ (dL/dyhat)
dL/db2 = sum(dL/dyhat)
dL/dh1 = (dL/dyhat) w2ᵀ
dL/dz1 = dL/dh1 ⊙ 1[z1 > 0]
```

For MAE `L = mean(|yhat − y|)`, replace `2(yhat − y)` with `sign(yhat − y)`; the
subgradient at zero is conventionally 0. MAE is not smooth, so use a small learning
rate and report both losses.

**Training-only standardization.** Compute `μ` and `σ` (population standard deviation)
on the training rows of the fold only. Transform training and validation rows with
those same numbers. If you use `σ = std(ddof=1)`, say so; scikit-learn's `StandardScaler`
uses the population value. Standardizing before splitting is leakage even though the
feature matrix looks harmless.

**Deliverable.** Train the network on the five composition folds, predict out of fold,
and compare MAE with ridge and the package `mlp`. Then change one held-out target by
+7 eV, refit everything, and assert that predictions on that fold are bit-identical.
The test `test_held_out_targets_never_change_their_own_predictions` in
`tests/test_external_csv.py` does this for all six package models.

**Hurdle exercise.** Separate the problem into `Eg > 0` classification and positive-gap
regression. Fit both stages and the scaler on the training fold only. If a fold has only
one class, fall back to the majority class rather than crashing. Ask: does changing
`Eg = 0` rows to `Eg > 0` change the ordering of row vs system-equal penalties? The
recorded answer is **no**: every model keeps a positive penalty, and the hurdle is
smaller than the forest (row `+23.9%` vs `+30.8%`, system-equal `+9.1%` vs `+9.9%`).

## 4. Short lab note

Keep your derivations, code, one table and one mistake you fixed. A strong note can
answer: which bucket dominates Δ_row, which dominant bucket loses the most weight under
system-equal averaging, and what could make the singleton `δ_1` nonzero? (Hint: it
cannot be zero if features depend on the held-out record itself, which is one reason
every descriptor here is local to one formula.)
