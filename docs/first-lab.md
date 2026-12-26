# First lab · Can you explain one prediction?

**Goal** — connect atomic fractions, training examples and test error before moving to a neural network.

## 1. Calculate a descriptor

For Si₀.₈Ge₀.₂, the mean atomic number is 0.8 × 14 + 0.2 × 32 = 17.6. Its weighted standard deviation is 7.2. Change the input to Si₄Ge and check that the features remain the same.

```python
from prometheus_gap.chemistry import FEATURES, describe

a = describe("Si0.8Ge0.2")
b = describe("Si4Ge")
print(a.key, a.system)
print(dict(zip(FEATURES, a.features))["Z_mean"])
assert a.features == b.features
```

Explain why identical descriptors make it impossible for a deterministic model to separate the two Cu–S labels from the audit.

## 2. Inspect the held-out examples

After running the benchmark, execute this in Python from the project root.

```python
import csv

with open("runs/baseline/predictions.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
for r in rows:
    if r["formula"] == "Si0.8Ge0.2":
        train = [s for s in rows if s["protocol"] == r["protocol"]
                 and s["fold"] != r["fold"] and s["system"] == r["system"]]
        error = abs(float(r["forest"]) - float(r["gap_eV"]))
        print(r["protocol"], len(train), round(error, 3))
```

The reference absolute errors are 0.024 and 0.331 eV. Repeat for every Si–Ge row before drawing a conclusion. A single example can exaggerate the effect. Across all 23 Si–Ge records the two MAEs were 0.340 and 0.353 eV.

## 3. Build a model yourself

Implement one-variable linear regression in NumPy using only mean atomic number. Start on the first composition fold from `grouped_folds`. Fit the slope and intercept using the training indices.

- Center the training input and target by their training means.
- Divide the dot product of centered input and centered target by the dot product of centered input with itself. This gives the slope. Handle a zero denominator.
- Compute the intercept from the training means. Predict on held-out rows.
- Check predictions against scikit-learn LinearRegression with the same input column. Explain why a negative prediction can occur.
- Pool all five test folds and compare MAE against the median and ridge baselines.

Keep a short lab note with your hypothesis, code, result and one mistake you fixed. A useful student exercise is a PyTorch multilayer perceptron with early stopping on group-disjoint validation rows inside each training fold; it is not a shipped baseline. The released Phase 2 neural model is a scikit-learn `MLPRegressor(64, 32)` pipeline. Keep the outer folds untouched until that training run is complete.
