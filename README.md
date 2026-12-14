# Credit Card Fraud Detection

This project preprocesses credit-card transaction data and compares KNN,
decision-tree, random-forest, and gradient-boosted-tree classifiers. The models
use `archive/training.csv` and `archive/testing.csv`; feature columns are
inferred from the CSV headers so the PCA dimension can change.

## Setup and Make targets

Run `make setup` to create `.venv`, upgrade pip, and install the dependencies.
If the virtual environment already exists, `make install` installs or checks
the packages there: NumPy, pandas, SciPy, scikit-learn, and Matplotlib.

| Command | What it does | Results |
| --- | --- | --- |
| `make setup` | Creates `.venv`, upgrades pip, and installs dependencies. | `.venv/` |
| `make install` | Installs dependencies into an existing `.venv`. | `.venv/` |
| `make knn` | Runs KNN for the selected config lines; KNN makes its own comparison graph. | Configured KNN results CSV and PDF. |
| `make standalone-tree` | Uses the experiment wrapper to train and evaluate selected standalone-tree configs. | Summary CSV and AP/F1 graph. |
| `make random-forest` | Uses the wrapper to train and evaluate selected random-forest configs. | Summary CSV and AP/F1 graph. |
| `make gradient-boosted-forest` | Uses the wrapper to train and evaluate selected boosted-forest configs. | Summary CSV and AP/F1 graph. |
| `make clean` | Removes the `.venv` virtual environment. | — |

Wrapper summaries are saved under `Decision_tree/experiment_results/`; their
PDF graphs are saved under `figures/`. KNN output paths are set independently
in `config.mk`.

## Configuring experiments

Edit [config.mk](config.mk). Each model has a `*_CONFIG_COUNT` setting and
numbered `*_CONFIG_1`, `*_CONFIG_2`, etc. entries. The count selects how many
config lines to run, starting from config 1. Each entry is a named,
semicolon-separated list of `key=value` settings. Add more numbered entries
and increase the count to run more configurations; the Make targets pass all
entries through the selected count. Configuration names must be unique within
a model.

The Makefile passes each config line to the relevant script. You can also
override a count or setting for one invocation, for example:

```bash
make random-forest RANDOM_FOREST_CONFIG_COUNT=2
```

### KNN config lines

KNN runs directly rather than through the experiment wrapper. It runs its own
plot maker across the selected KNN configs, distances, and neighbour counts.

```make
KNN_CONFIG_COUNT ?= 2
KNN_CONFIG_1 ?= name=knn_default;neighbours=1,3,5,11,21;groups=8;steps=10;max_training_rows=25000;random_seed=42;query_batch_size=256
KNN_CONFIG_2 ?= name=knn_small;neighbours=1,3,5,11,21;groups=8;steps=10;max_training_rows=10000;random_seed=42;query_batch_size=256
```

KNN line keys:

| Key | Meaning |
| --- | --- |
| `name` | Label used in the graph and results table. |
| `neighbours` | Comma-separated neighbour counts. |
| `groups` | Number of K-means clusters. |
| `steps` | Maximum K-means iterations. |
| `max_training_rows` | Maximum training rows used by KNN. |
| `random_seed` | Sampling and K-means seed; use `unseeded` for no fixed seed. |
| `query_batch_size` | Test rows processed per distance batch. |

KNN outputs default to `KNN/results.csv` and `figures/knn.pdf`; set
`KNN_RESULTS_PATH` or `KNN_FIGURE_PATH` to change them.

### Standalone decision-tree config lines

```make
STANDALONE_TREE_CONFIG_COUNT ?= 3
STANDALONE_TREE_CONFIG_1 ?= name=tree_2000;rows=2000;random_state=42
STANDALONE_TREE_CONFIG_2 ?= name=tree_10000;rows=10000;random_state=42
STANDALONE_TREE_CONFIG_3 ?= name=tree_25000;rows=25000;random_state=42
```

`rows` is the number of distinct training rows sampled for a tree. It must be
at least 2 and no greater than the available training rows. `random_state` may
be set to `unseeded`.

### Random-forest config lines

```make
RANDOM_FOREST_CONFIG_COUNT ?= 3
RANDOM_FOREST_CONFIG_1 ?= name=rf_5x5000;n=5;m=5000;random_state=42
RANDOM_FOREST_CONFIG_2 ?= name=rf_10x10000;n=10;m=10000;random_state=42
RANDOM_FOREST_CONFIG_3 ?= name=rf_25x10000;n=25;m=10000;random_state=42
```

`n` is the tree count. `m` is the number of bootstrap row draws per tree and
uses replacement. `random_state` can be `unseeded`.

### Gradient-boosted-forest config lines

```make
GRADIENT_BOOSTED_FOREST_CONFIG_COUNT ?= 3
GRADIENT_BOOSTED_FOREST_CONFIG_1 ?= name=gb_5x5000_lr0.1_d2;n=5;m=5000;random_state=42;learning_rate=0.1;max_depth=2
GRADIENT_BOOSTED_FOREST_CONFIG_2 ?= name=gb_10x10000_lr0.1_d3;n=10;m=10000;random_state=42;learning_rate=0.1;max_depth=3
GRADIENT_BOOSTED_FOREST_CONFIG_3 ?= name=gb_25x10000_lr0.05_d3;n=25;m=10000;random_state=42;learning_rate=0.05;max_depth=3
```

`n` is the number of boosting stages. `m` is the number of rows sampled
without replacement at each stage and cannot exceed the training row count.
`learning_rate` scales each stage update; `max_depth` limits each regression
tree. `random_state` can be `unseeded`.

Shared paths and output names can be changed with `EXPERIMENT_TRAINING_CSV`,
`EXPERIMENT_TESTING_CSV`, `EXPERIMENT_RESULTS_DIR`, `EXPERIMENT_FIGURES_DIR`,
`STANDALONE_TREE_GRAPH_NAME`,
`RANDOM_FOREST_GRAPH_NAME`, and `GRADIENT_BOOSTED_FOREST_GRAPH_NAME`.

## Testing saved models

The standalone tree and forest trainers normally write their saved node tables.
To test existing saved models directly:

```bash
.venv/bin/python Decision_tree/decision_tree_test.py
.venv/bin/python Decision_tree/forest_test.py archive/testing.csv
```

## Further documentation

- [Preprocessing](src/preprocessing.md)
- [KNN experiment](KNN/knn.md)
- [Decision-tree experiment](Decision_tree/decision_tree.md)
- [Forest and wrapper schematics](Decision_tree/forest_schematics.md)
