# Schematic: `Decision_tree/Decision_tree.py`

## Purpose

Reusable tree command line program. It infers feature width from a labeled numeric CSV and fits a bounded-depth classification tree, or a regression tree for boosting residuals. It exports a pickle estimator and a portable JSON node table. Random Forest and Gradient Boosted Forest invoke it as a child process.

## Flow

```mermaid
flowchart TD
    A[--input CSV, --select-depth / --no-select-depth, --test] --> B[load labeled matrix]
    B --> C{classification or regression}
    C -->|classification + select depth| D[split training rows for selection]
    D --> E[fit depth candidates; select by validation AP]
    E --> F[select threshold by validation F1]
    F --> G[refit selected depth on all training rows]
    C -->|fixed classifier or regression| G
    G --> H[score held-out test with frozen threshold when classification]
    G --> I[serialize estimator + JSON nodes]
    J[Random Forest / Gradient Boosted Forest] --> A
```

## Inputs and outputs

CLI: `--input`/`--data` (default `archive/training.csv`), `--select-depth`/`--no-select-depth`, `--depth-candidates` (1,2,3,4,5,8), `--validation-fraction` (0.15), optional `--validation`, `--test` (default `archive/testing.csv`), `--target` (`Class`), `--task` (classification/regression), `--depth`/`--max-depth` (3), `--criterion`, `--min-samples-leaf`, `--class-weight`, `--max-features`, `--seed`, and `--output-dir` (default `figures/decision_tree/`). In selection mode it chooses depth by validation AP and threshold by validation F1, then refits on all input training rows. `--no-select-depth` lets ensemble members fit a fixed depth without making an internal validation split. Test rows are used only for final reporting.

Outputs: `decision_tree.pkl`, `decision_tree_structure.json`, `decision_tree_predictions.csv`, and `report.json`. Training defaults to `archive/training.csv`; final test scoring defaults to `archive/testing.csv`. Shared APIs: `fit_classification_tree`, `fit_regression_tree`, `tree_node_table`, and `save_tree_artifact`. The report also records Python, NumPy, pandas, and scikit-learn versions.
## How to run and modify parameters

**Run:** `python Decision_tree/Decision_tree.py [--input CSV] [--validation CSV] [--test CSV] [--target NAME] [--task classification|regression] [--depth N] [--select-depth|--no-select-depth] [--depth-candidates LIST] [--validation-fraction F] [--criterion NAME] [--min-samples-leaf N] [--class-weight none|balanced] [--max-features all|sqrt|log2] [--seed N] [--output-dir DIR]`

**Modify:** CLI options override `[decision_tree]` in `param.config`; edit that section for persistent defaults. Run `--help` for the full option list.

Runtime defaults load from root `param.config` section `[decision_tree]`; command-line values override them. Edit that section to change persistent defaults.
