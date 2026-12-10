# Dataset preprocessing

`preprocessing.py` reads `archive/creditcard.csv`, applies a training-only
standardization, truncated SVD, and PCA, then writes:

- `archive/training.csv`
- `archive/testing.csv`

The dataset is sorted by `Time` and split chronologically: the first 70% of
rows are training data and the remaining 30% are test data. The `Class`
column is kept separate from the feature transformations and included in both
output files. The output features are named `PC1`, `PC2`, and so on.

## Settings

Edit the two module-level variables near the top of `preprocessing.py`:

- `loss = 0.05`: maximum relative **squared** Frobenius reconstruction loss
  allowed when selecting the SVD rank. For centered, standardized training
  matrix `X` and its singular values `s`, the selected rank `k` is the smallest
  rank satisfying
  `sum(s[k:] ** 2) / sum(s ** 2) <= loss`.
- `prcis = 0.95`: fraction of the SVD-projected training variance retained by
  PCA. It must be greater than zero and less than one.

Both values must be between zero and one, exclusive. All means, scales,
singular vectors, and PCA components are fitted on training data only, then
reused to transform the test data.

## Run

From the project directory, after installing dependencies with `make setup`:

```bash
.venv/bin/python src/preprocessing.py
```

The script overwrites the two output CSVs when it succeeds. It does not make
training batches. The source dataset already has PCA-transformed `V1`–`V28`
features; this script applies additional reductions and cannot recover the
original variables.
