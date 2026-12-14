# Forest and experiment wrapper schematics

This document describes the data flow and CSV interfaces for the ensemble
scripts under `Decision_tree/`, plus the experiment wrapper used to compare
multiple parameter configurations. KNN runs directly through its own
multi-configuration graph maker; it does not use this wrapper.

## Overall data flow

```mermaid
flowchart TD
    A[archive/training.csv] --> B[Random_forest/random_forest.py]
    A --> C[Gradient_boosted_forest/gradient_boosted_forest.py]
    B --> D[Random_forest/forest.csv]
    C --> E[Gradient_boosted_forest/forest.csv]
    D --> F[forest_test.py]
    E --> F
    G[Testing CSV path argument] --> F
    F --> H[Accuracy for each ensemble]
    I[decision_tree.py shared loader, trainer and node serializer] --> B
```

Both trainers load numeric feature columns from `archive/training.csv` by
excluding `Class`. They retain the feature names and order in the saved model
CSV, so the number of PCA dimensions can change. The tester aligns its input
features by those names and rejects a mismatched schema.

## `Random_forest/random_forest.py`

```mermaid
flowchart LR
    A[Training rows] --> B[Bootstrap sample of m rows]
    B --> C[Gini decision tree with sqrt feature subset per split]
    C --> D[Repeat n times]
    D --> E[Append tree_id and node rows to forest.csv]
```

| Argument | Meaning | Default |
| --- | --- | --- |
| `--n` | Number of trees in the forest; must be at least 1. | `100` |
| `--m` | Number of row draws for each tree; must be at least 2. Sampling is with replacement, so `m` may exceed the training row count. | All training rows |
| `--random-state` | Optional seed for bootstrap samples and tree split randomness. | Unseeded |
| `--training` | Training CSV path. | `archive/training.csv` |
| `--output` | Forest CSV output path. | `Decision_tree/Random_forest/forest.csv` |

For every member, the script calls the shared tree-fitting function with
`mode="forest"`. That mode draws `m` rows with replacement and fits the same
Gini classifier used by the single-tree baseline. The forest script also uses
`max_features="sqrt"` to randomize the features considered at each split, and
the shared node serializer writes each tree into the combined output CSV.

```bash
.venv/bin/python Decision_tree/Random_forest/random_forest.py --n 50 --m 10000 --random-state 17
```

### Random forest CSV columns

Each CSV row describes one node. Node IDs repeat in each tree; `tree_id`
identifies which tree a node belongs to.

| Column | Meaning |
| --- | --- |
| `model_type` | Always `random_forest`. |
| `tree_id` | Zero-based tree number. |
| `node_id` | Node ID within that tree; node `0` is its root. |
| `left_child`, `right_child` | Child node IDs; both are `-1` at a leaf. |
| `feature_index`, `feature_name` | Split feature index and name; index is `-1` and name blank at a leaf. |
| `threshold` | Go left when the feature value is `<=` this value; blank at a leaf. |
| `sample_count` | Number of bootstrap draws reaching this node, counting repeated draws. |
| `impurity` | Gini impurity at this node. |
| `predicted_class` | Majority class at this node. |
| `probability_0`, `probability_1` | Class proportions at this node; the tester averages leaf `probability_1` across trees. |
| `feature_names_json` | Ordered feature-name array, stored on each tree root. |

## `Gradient_boosted_forest/gradient_boosted_forest.py`

```mermaid
flowchart LR
    A[Training labels] --> B[Initialize logits from fraud prevalence]
    B --> C[Compute p = sigmoid(logits)]
    C --> D[Residuals: Class - p]
    D --> E[Sample m rows without replacement]
    E --> F[Fit regression tree for this stage]
    F --> G[Update all training logits by learning_rate times tree output]
    G -->|Repeat n stages| C
    G --> H[Append stage nodes to forest.csv]
```

| Argument | Meaning | Default |
| --- | --- | --- |
| `--n` | Number of sequential boosting stages; must be at least 1. | `100` |
| `--m` | Rows sampled without replacement at each stage; must be at least 2 and cannot exceed the training row count. | All training rows |
| `--random-state` | Optional seed for stage samples and tree split randomness. | Unseeded |
| `--learning-rate` | Scales each stage's contribution to the logit score. | `0.1` |
| `--max-depth` | Maximum depth of each regression tree. | `3` |
| `--training` | Training CSV path. | `archive/training.csv` |
| `--output` | Boosted forest CSV output path. | `Decision_tree/Gradient_boosted_forest/forest.csv` |

Unlike the random forest, these trees are fitted in sequence: each stage uses
the current ensemble probabilities to calculate new negative log-loss
gradients. The model begins at the logit of the training fraud prevalence and
adds each tree's leaf correction multiplied by the learning rate.

### How the stages perform gradient descent

For a transaction with label `y` in `{0, 1}`, the ensemble maintains a logit
score `F(x)`. Its fraud probability is

```text
p = sigmoid(F) = 1 / (1 + exp(-F))
```

The binary log loss for that row is

```text
L(y, F) = log(1 + exp(F)) - y * F
```

Differentiating with respect to the current score gives
`dL/dF = sigmoid(F) - y = p - y`. Gradient descent moves opposite this
derivative, so the direction to improve the score is the negative gradient
`y - p`. This is positive when the current fraud probability is too low for a
fraud row, negative when the probability is too high for a legitimate row, and
near zero when the current score already fits the label well.

At stage `m`, the script evaluates the current probabilities, builds the
targets `y - p`, and fits a regression tree `h_m(x)` to those targets on the
selected `m` rows. The tree gives a different correction in each leaf. The
script then updates every training logit using

```text
F_m(x) = F_(m-1)(x) + learning_rate * h_m(x)
```

This is gradient descent in function space: each regression tree approximates
the negative gradient over regions of feature space, and the ensemble adds
that correction stage by stage. The learning rate scales each step; a smaller
value makes updates more gradual. At inference, the saved initial logit and
all stage leaf values reproduce the same sequence of updates, and the final
logit is converted to a fraud probability with the sigmoid.

```bash
.venv/bin/python Decision_tree/Gradient_boosted_forest/gradient_boosted_forest.py --n 50 --m 10000 --random-state 17
```

### Gradient-boosted forest CSV columns

Each row describes one node. `stage_id` identifies the regression tree for
that boosting stage.

| Column | Meaning |
| --- | --- |
| `model_type` | Always `gradient_boosted_forest`. |
| `stage_id` | Zero-based boosting stage. |
| `node_id` | Node ID within that stage; node `0` is its root. |
| `left_child`, `right_child` | Child node IDs; both are `-1` at a leaf. |
| `feature_index`, `feature_name` | Split feature index and name; index is `-1` and name blank at a leaf. |
| `threshold` | Go left when the feature value is `<=` this value; blank at a leaf. |
| `leaf_value` | Regression-tree output at a leaf; added to the current logit after scaling by the learning rate. |
| `sample_count` | Number of sampled rows reaching this node. |
| `impurity` | Regression-tree squared-error impurity at this node. |
| `feature_names_json` | Ordered feature-name array, stored on the first stage root. |
| `initial_logit` | Starting logit from the training fraud prevalence, stored on the first stage root. |
| `learning_rate` | Stage contribution multiplier, stored on the first stage root. |

## `forest_test.py`

```mermaid
flowchart LR
    A[Testing CSV argument] --> D[Validate and align feature schema]
    B[Random forest CSV] --> E[Traverse each tree; average fraud probabilities]
    C[Boosted forest CSV] --> F[Traverse stages; accumulate logits]
    D --> E
    D --> F
    E --> G[Compare predicted labels to Class]
    F --> G
    G --> H[Print accuracy for both models]
```

The positional argument is the held-out test CSV. By default, the tester reads
both model files from their respective subfolders. The optional model path
arguments can point to alternate outputs.

```bash
.venv/bin/python Decision_tree/forest_test.py archive/testing.csv

.venv/bin/python Decision_tree/forest_test.py archive/testing.csv \
  --random-forest /tmp/rf.csv \
  --gradient-boosted-forest /tmp/gb.csv
```

Random-forest scores are the mean class-1 leaf probability, with fraud
predicted when the score is greater than `0.5`. Boosting starts from
`initial_logit`, adds each stage's `learning_rate * leaf_value`, converts the
final logit with the sigmoid function, and applies the same `> 0.5` rule.
The script prints accuracy for each model; accuracy alone can hide missed fraud
cases because the classes are imbalanced.

## `experiment_wrapper.py`

```mermaid
flowchart TD
    A[config.mk numbered lines and config count] --> B[Make target]
    B --> C[experiment_wrapper.py]
    D[training CSV] --> C
    E[test CSV] --> C
    C --> F{selected model}
    F -->|standalone-tree| G[fit one Gini tree per config]
    F -->|random-forest| H[fit one forest per config]
    F -->|gradient-boosted-forest| I[fit one boosted forest per config]
    G --> J[score test rows]
    H --> J
    I --> J
    J --> K[summary CSV]
    J --> L[AP and F1 PDF]
```

The wrapper accepts `--model` (`standalone-tree`, `random-forest`, or
`gradient-boosted-forest`), `--config-count`, and repeated `--config-line`
arguments. It aligns training and testing feature columns by name, fits each
configuration, and evaluates scores against the same held-out labels. Each
configuration writes its model to a temporary CSV that is removed after the
run; the wrapper keeps one summary row per configuration rather than replacing
the normal saved model files. It reports accuracy, precision, recall, F1,
average precision, confusion counts, rows used, and fit time. The graph plots
average precision and F1 for each named configuration.

The command line also accepts `--training`, `--testing`, `--output-name`,
`--results-dir`, and `--figures-dir`. Make supplies the shared paths and graph
name from `config.mk`. Results are written as
`<results-dir>/<output-name>.csv` and
`<figures-dir>/<output-name>.pdf`.

Each config line is a semicolon-separated list of `key=value` pairs. The
required keys are:

| Model | Required keys | Optional key |
| --- | --- | --- |
| `standalone-tree` | `name`, `rows` | `random_state` |
| `random-forest` | `name`, `n`, `m` | `random_state` |
| `gradient-boosted-forest` | `name`, `n`, `m`, `learning_rate`, `max_depth` | `random_state` |

`name` labels the summary row and graph. `rows` is the standalone tree's
without-replacement sample size. For a random forest, `n` is tree count and
`m` is bootstrap draws per tree. For boosting, `n` is stage count and `m` is
the without-replacement sample size per stage. `unseeded` may be used for
`random_state`. The count selects the first N numbered config entries; entries
must be supplied for every number from 1 through the count.

## Make targets and configuration

From the project root, run the experiments with:

```bash
make knn
make standalone-tree
make random-forest
make gradient-boosted-forest
```

These targets read their settings from the root `config.mk`. Each model has a
config count and numbered config lines, so a sweep can compare several settings
in one command. The Makefile passes exactly the first N entries selected by
each model's count. KNN has its own count and graph maker; the three tree and
forest targets use the wrapper described above. See the root README for the
config keys, defaults, output locations, and examples.
