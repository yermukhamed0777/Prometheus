# How to interpret the first experiment

**Question.** Can a formula-only model predict an experimental band gap when no composition with exactly that set of elements appeared in training?

A chemical system here is an unordered element set. For example, TiO₂ and Ti₂O₃ belong to O–Ti. An unseen system can still contain familiar elements, subgroups and bonding motifs. This test therefore says little about unseen elements, structures or entire chemical families.

## Data and provenance

[Matbench v0.1](https://doi.org/10.1038/s41524-020-00406-3) curates experimental values from [Zhuo, Tehrani and Brgoch (2018)](https://doi.org/10.1021/acs.jpclett.8b00124). The target is `gap expt` in eV. Retain every row, including 2,450 zeros. A positive label alone does not establish a semiconductor classification. DFT/PBE gaps belong to a separate task.

The initial run used a [pinned CSV export](https://github.com/Akshitpal95/ModelLab-AI-Experimentation-Platform/blob/bdce2dc927aea6a76129cdb9d145dcbcee4e6104/Back-end/matbench_expt_gap.csv). A [second export](https://github.com/harshhh11/evoresearch/blob/d9e52f6db81660d3be03c4e889814f867b1b2710/backend/data/materials/matbench_expt_gap.csv) matched it byte for byte. Both may share an upstream source. Row count and mean absolute deviation from the mean (1.1432002429 eV) agree with the [task metadata](https://github.com/materialsproject/matbench/blob/main/matbench/matbench_v0.1_dataset_metadata.json). These checks do not independently confirm official row order.

The default fetch checks the archive against [Matminer's digest](https://github.com/hackingmaterials/matminer/blob/1782eeb300cf89e1dda6faba5ef9e9cacf2aa4cd/src/matminer/datasets/dataset_metadata.json), converts it to CSV and enforces the same CSV digest. The live archive route still needs independent verification. A mismatch stops the import. Keep both originals for comparison and investigate before changing a digest. Raw data and row-level predictions are excluded from distribution. Consult upstream terms before redistributing data.

## Audit before training

We reconstructed the [reference regression split recipe](https://github.com/materialsproject/matbench/blob/77c2508f7300914d2cdbd8d7d981af5e17c98998/scripts/mvb01_generate_validation.py) on the CSV order with five shuffled folds and seed 18012019. Three atomic ratios recur under different spellings. Two pairs land in different folds. This is an overlap diagnostic, not evidence of a specific bias in any published score.

| Formulas | Reported gaps (eV) | Row folds, zero-based |
| --- | --- | --- |
| Cu1.8S1 and Cu9S5 | 2.30 and 0.00 | 2 and 3 |
| In1.5Cu0.5Se2.5 and In3CuSe5 | 1.24 and 0.60 | 1 and 1 |
| Te0.5Se0.5 and TeSe | 1.00 and 1.58 | 1 and 0 |

Equal ratios make the inputs indistinguishable to this model. Differences might reflect structure, sample conditions, measurement methods or data errors. This table alone cannot resolve them. Keep both labels, assign the whole group to one fold and weight each record equally.

## Model inputs and evaluation

1. Parse formulas with pymatgen, order by atomic number and round atomic fractions to ten decimal places. Use this as the composition key. Reject missing elemental descriptors. The supported input is the verified dataset.
2. Compute 145 features per formula. Use 118 atomic fractions, element count, mixing entropy in natural-log units and five statistics for each of atomic number, mass, Pauling electronegativity, group and period. The statistics are weighted mean, weighted population standard deviation, minimum, maximum and range.
3. Run shuffled five-fold GroupKFold with seed 18012019 on composition keys and separately on chemical systems. Both methods guard against normalized-composition overlap. Verify every record is held out exactly once per protocol.
4. Fit four fixed models per fold. Use the training median, standardized ridge (α = 10), random forest (100 trees) and gradient boosting (100 stages). Fit the scaler on training rows only. Use scikit-learn defaults elsewhere and leave predictions unclipped. Negative regression outputs are possible and physically invalid. Later phases keep this protocol and add a scikit-learn `MLPRegressor(64, 32)` pipeline and a hurdle regressor; this list remains the Phase 0 four-model recipe.
5. Pool out-of-fold predictions for MAE, RMSE and R². The first two are in eV. R² is undefined on constant subsets. Report zero and positive targets separately. Labels define diagnostic slices only after predictions.
6. For the paired comparison, select the rows where another ratio of the same elements occurred in the composition training fold. Score those exact rows under both protocols. Other training rows change too, so this is descriptive. One seed gives no confidence interval.

These are exploratory custom splits. Avoid comparing their scores directly with entries on the Matbench leaderboard. Repeated experiments on these folds can overfit model choices. Use nested training-only validation and an untouched external set for future claims.

## Placement in the literature

We do not claim novelty for holding out by chemical system instead of by composition. Grouped cross-validation is an established protocol, and [MatFold](https://doi.org/10.1039/D4DD00250D) (Witman & Schindler, *Digital Discovery*, 2025, 4, 625–635) explicitly develops out-of-distribution evaluation over composition and structure holdouts. Prometheus uses the same grouping idea to isolate a different question: how the aggregation weight interacts with chemical-system size. Its contribution is a cardinality-stratified diagnostic (`MAE_row` versus `MAE_sys` by cluster size `n_s`), a top-k solid-solution leverage concentration curve, and hurdle zero-inflation controls that explain why sample-weighted cross-validation metrics inflate apparent out-of-distribution penalties by roughly a factor of three.
