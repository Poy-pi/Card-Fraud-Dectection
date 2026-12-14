# Clustered KNN experiment

`knn.py` evaluates a K-nearest-neighbours (KNN) fraud classifier after
partitioning its training data with K-means. It compares five distance or
similarity measures and writes a metrics table and a PDF graph.

## Data source and preparation

The script reads:

- `archive/training.csv` for training features and labels.
- `archive/testing.csv` for held-out features and labels.

These files are generated from `archive/creditcard.csv` by
`src/preprocessing.py`. That preprocessing script orders the original
transactions by `Time`, fits feature standardization and truncated SVD/PCA on
the training portion only, and writes principal-component columns (`PC1`,
`PC2`, etc.) plus the binary `Class` label. The KNN script treats every
column except `Class` as a feature, so it automatically uses the component
count present in the current CSVs; it does not assume a fixed PCA dimension or
fit another scaler or PCA. Training and testing files must have the same
feature columns, though their column order can differ. Test columns are
reordered to match training. `Class=1` means fraud and `Class=0` means
legitimate.

The script uses at most 25,000 training rows for computational efficiency. If
the training file is larger, it selects a reproducible, approximately
class-proportional sample with random seed 42. Both classes are sampled without
replacement. It evaluates every row in the testing file, without subsampling
or changing its class prevalence.

## What the script does

1. Loads all non-`Class` feature columns and the labels from both CSV files,
   aligns test features to training column order, and checks that the features
   are finite and the labels are binary. It validates that train and test have
   the same named feature dimensions.
2. Selects the training subset described above.
3. Fits K-means to the sampled training features. K-means does not use `Class`
   when forming clusters. It then assigns each test row to its nearest learned
   cluster center.
4. For each test row, finds neighbours only among training rows in that row's
   assigned cluster. If that cluster has fewer rows than the requested
   neighbour count, all rows in the cluster are used. If a test row's cluster
   has no sampled training rows, the search falls back to the full sampled
   training set.
5. Computes a fraud score for each neighbour count: the fraction of selected
   neighbours labelled fraud. A score greater than `0.5` predicts fraud; a
   score equal to `0.5` is a tie and predicts legitimate.
6. Evaluates predictions and saves the results and plots.

K-means is the clustering stage; KNN is the supervised classification stage.
The configured `steps` value is K-means' maximum iteration count. K-means can
stop earlier if its centers converge. It is initialized with `n_init=10` and
uses the fixed random seed 42.

## Neighbour measures

The script tests the following values of `neighbours`: 1, 3, 5, 11, and 21.
For all measures, smaller distance means a closer neighbour.

| Result name | Distance used for ranking | Description |
| --- | --- | --- |
| `euclidean` | Euclidean distance | Square root of the sum of squared coordinate differences. |
| `manhattan` | Manhattan (city-block) distance | Sum of absolute coordinate differences. |
| `chebyshev` | Chebyshev distance | Largest absolute coordinate difference. |
| `hamming` | Hamming distance | Fraction of coordinates that differ exactly. |
| `cosine similarity` | Cosine distance | `1 - cosine similarity`; sorting by this is equivalent to sorting by descending cosine similarity. |

Hamming distance is designed for discrete or categorical coordinates. The PC
features here are continuous, so almost every coordinate comparison is
unequal; this can produce many tied or uninformative distances. Its results
should be interpreted cautiously.

## Evaluation and outputs

For each measure and neighbour count, the script computes:

- **TP, FP, TN, FN:** confusion-matrix counts, with fraud as the positive class.
- **Precision:** `TP / (TP + FP)`; among predicted fraud rows, the fraction
  that are fraud.
- **Recall:** `TP / (TP + FN)`; among fraud rows, the fraction detected.
- **F1:** harmonic mean of precision and recall.
- **FPR:** `FP / (FP + TN)`; fraction of legitimate rows incorrectly flagged.
- **Average precision:** summary of precision across recall levels, calculated
  from the fractional neighbour fraud scores.
- **Fit and prediction time:** fit time includes subset selection and K-means;
  prediction time records the neighbour search for that distance measure and
  is repeated for each neighbour-count row in the CSV.

Precision, recall, F1, and FPR are set to zero when their denominator is zero.
The confusion counts make the number of missed frauds and false alarms
visible alongside the rates.

Running the script writes:

- `KNN/results.csv` — one row per distance measure and neighbour count,
  including configuration, feature count, cluster-size, timing, and evaluation
  columns.
- `figures/knn.pdf` — a two-panel graph showing average precision and F1
  against neighbour count, with one curve for each measure.

Run it from the project root with the project virtual environment:

```bash
.venv/bin/python KNN/knn.py
# or use the configurable Make target
make knn
```

KNN can run one configuration through its scalar command-line options, or a
multi-configuration sweep through repeated `--config-line` values and
`--config-count`. The sweep evaluates each config's neighbour counts and
distance measures, combines the result rows, and produces one graph with a
curve per config and distance. `make knn` reads `KNN_CONFIG_COUNT` and the
numbered `KNN_CONFIG_1`, `KNN_CONFIG_2`, etc. lines from root `config.mk`.
Their keys are `name`, `neighbours`, `groups`, `steps`, `max_training_rows`,
`random_seed`, and `query_batch_size`. Set the count to the number of entries
you want to run; add a numbered line for each entry from 1 through that count.
Output paths are controlled by `KNN_RESULTS_PATH` and `KNN_FIGURE_PATH`.

Example:

```make
KNN_CONFIG_COUNT ?= 2
KNN_CONFIG_1 ?= name=knn_default;neighbours=1,3,5;groups=8;steps=10;max_training_rows=25000;random_seed=42;query_batch_size=256
KNN_CONFIG_2 ?= name=knn_small;neighbours=1,3,5;groups=6;steps=10;max_training_rows=10000;random_seed=42;query_batch_size=256
```

The project `make setup` target installs the required Python packages,
including NumPy, pandas, SciPy (through scikit-learn), scikit-learn, and
Matplotlib.

## Modifiable variables

Edit the variables near the top of `KNN/knn.py` to change the experiment:

| Variable | Current value | Effect |
| --- | --- | --- |
| `groups` | `8` | Number of K-means clusters. Must be a positive integer. |
| `steps` | `10` | Maximum number of K-means update iterations. Must be a positive integer. |
| `neighbours` | `(1, 3, 5, 11, 21)` | Neighbour counts evaluated for each measure. |
| `DISTANCES` | Five measures | Measures evaluated and their SciPy distance implementations. |
| `MAX_TRAINING_ROWS` | `25_000` | Maximum sampled training rows. Increase for a larger reference set at higher compute cost. |
| `RANDOM_SEED` | `42` | Makes subset sampling and K-means initialization reproducible. |
| `QUERY_BATCH_SIZE` | `256` | Number of test rows processed per distance batch; adjust to trade memory use against speed. |

The data and output locations can also be changed through `TRAINING_PATH`,
`TESTING_PATH`, `RESULTS_PATH`, and `FIGURE_PATH`. The `evaluate` function
accepts paths as arguments as well.
