# Decision tree experiment

This folder contains a Gini decision tree trainer, a random forest, a
gradient-boosted forest, their saved CSV node tables, and scripts for testing
the models. The scripts use the prepared CSV files and infer feature columns
from their headers, so they do not depend on a fixed number of PCA components.

## Files and data flow

```mermaid
flowchart LR
    A[archive/training.csv] --> B[decision_tree.py]
    B --> C[DecisionTreeClassifier: Gini]
    C --> D[standalone_tree.csv: one row per node]
    D --> E[decision_tree_test.py]
    F[archive/testing.csv] --> E
    E --> G[Accuracy printed to terminal]
    A --> H[Random_forest/random_forest.py]
    H --> I[Random_forest/forest.csv]
    A --> J[Gradient_boosted_forest/gradient_boosted_forest.py]
    J --> K[Gradient_boosted_forest/forest.csv]
    I --> L[forest_test.py]
    K --> L
    M[Testing CSV argument] --> L
```

### `decision_tree.py`

1. Reads `archive/training.csv` and treats every column except `Class` as a
   numeric feature.
2. In standalone mode, `--n N` chooses N distinct training rows uniformly at
   random without replacement. In forest mode, `--n N` draws N training rows
   with replacement. If `--n` is omitted, the sample size is the full training
   row count; forest mode still performs bootstrap sampling.
3. Fits a `sklearn.tree.DecisionTreeClassifier` with the Gini criterion and
   exports its nodes to `standalone_tree.csv` by default.
4. Prints the number of rows and features used, node count, fit time, and output
   path.

The requested row count must be at least 2. In standalone mode it cannot exceed
the number of rows in the training CSV. Sampling is not stratified, so a small
random sample can contain only one class. By default each run uses a fresh
random state; supply a seed to make sampling and split tie-breaking
reproducible.

```bash
# Use all training rows
.venv/bin/python Decision_tree/decision_tree.py

# Randomly select 10,000 rows
.venv/bin/python Decision_tree/decision_tree.py --n 10000

# Reproduce a sample and tree
.venv/bin/python Decision_tree/decision_tree.py --n 10000 --random-state 7

# Run the configured standalone-tree sweep
make standalone-tree
```

The Make target runs `Decision_tree/experiment_wrapper.py` on each of the first
`STANDALONE_TREE_CONFIG_COUNT` entries named `STANDALONE_TREE_CONFIG_1`,
`STANDALONE_TREE_CONFIG_2`, and so on in the root `config.mk`. Each entry has
`name`, `rows`, and optional `random_state` fields. The wrapper evaluates every
tree against the same test CSV and writes one summary CSV and an AP/F1 PDF
graph. See [forest_schematics.md](forest_schematics.md) for the wrapper flow
and output details.

Optional `--output PATH` changes where the tree CSV is written.
`--mode standalone` is the default and writes `standalone_tree.csv`; it samples
without replacement. `--mode forest` samples with replacement and writes
`forest_tree.csv`. The random-forest trainer calls the shared tree-fitting
function with forest mode for each bootstrap tree, then writes all member trees
together in its own `forest.csv`.

### `decision_tree_test.py`

Loads `standalone_tree.csv` and `archive/testing.csv`, checks that the test
features match the saved feature schema, traverses the saved node table for each
test row, and prints the fraction of labels predicted correctly. Every test row
is evaluated. The score is **accuracy**, so it can be high even when a model
misses many fraud cases in this imbalanced dataset.

```bash
.venv/bin/python Decision_tree/decision_tree_test.py
```

Optional `--tree PATH` and `--testing PATH` arguments select other tree and test
CSV files.

## `standalone_tree.csv` format

The file is a portable node table: each row describes one node in the fitted
tree. Node IDs are the scikit-learn tree node IDs; node `0` is the root. An
internal node sends an observation left when the indicated feature is less
than or equal to its threshold, and right otherwise. A leaf has both child IDs
set to `-1`.

| Column | Meaning |
| --- | --- |
| `node_id` | Unique node ID. The root ID is `0`. |
| `left_child`, `right_child` | Child node IDs for a split; both are `-1` at a leaf. |
| `feature_index` | Zero-based index into the saved feature schema; `-1` at a leaf. |
| `feature_name` | Name of the feature used by an internal split; blank at a leaf. |
| `threshold` | Split boundary. Go left for `feature <= threshold`; blank at a leaf. |
| `sample_count` | Number of training rows reaching the node. |
| `impurity` | Gini impurity at the node. |
| `predicted_class` | Majority class at the node (the leaf prediction when the node is a leaf). |
| `probability_0`, `probability_1` | Proportions of legitimate and fraud training labels at the node. |
| `feature_names_json` | JSON array of all training feature names, stored on the root row. This preserves column order for tree traversal. |

`Class=0` represents legitimate transactions and `Class=1` represents fraud.
The CSV stores the learned tree structure and its leaf predictions; the test
script does not refit the model.
