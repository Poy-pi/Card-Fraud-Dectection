# Schematic: `src/graph_results.py`

## Purpose

Reads model score CSVs from the common testing dataset and produces PDF graphs plus matching CSV plotting tables in `figures/`.

## Flow

```mermaid
flowchart TD
    A[KNN, NumPy KNN, tree, forest, booster test score CSVs] --> B[validate Class and score columns]
    B --> C[compute PR curve and ranking/classification metrics]
    C --> D[precision_recall.pdf + precision_recall.csv]
    C --> E[model_metrics.pdf + model_metrics.csv]
    C --> H[descriptive threshold sensitivity PDF + CSV]
    F[boosting training_log_loss.json] --> G[training + validation log-loss plot and table]
    G --> H[gradient_boosted_log_loss.pdf + .csv]
```

## Inputs and outputs

Default score inputs are the output CSVs under `figures/` for all four model families (including both KNN implementations); each target must come from the same held-out test rows. `--boosting-loss` reads accepted-stage training and validation binary log loss. Graph output defaults to the configured `figure_dir` (`figures/`). Every generated graph is a PDF, and every PDF has a same-stem CSV containing its plotted data.
## How to run and modify parameters

**Run:** `python src/graph_results.py [--knn PATH] [--knn-numpy PATH] [--tree PATH] [--forest PATH] [--boosted-tree PATH] [--boosting-loss PATH] [--figure-dir DIR]`

**Modify:** CLI paths override the `[graph_results]` input and output paths in `param.config`; edit that section to change persistent values.

Runtime defaults load from root `param.config` section `[graph_results]`; command-line values override them. Edit that section to change persistent defaults.
