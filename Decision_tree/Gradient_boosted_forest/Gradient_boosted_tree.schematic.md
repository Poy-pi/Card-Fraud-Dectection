# Schematic: `Decision_tree/Gradient_boosted_forest/Gradient_boosted_tree.py`

## Purpose

Sequential logistic classifier. It repeatedly asks the base tree CLI for a depth-limited regression tree fitted to `y-p`, updates logits, and selects the stage prefix using validation binary log loss.

## Flow

```mermaid
flowchart TD
    A[training CSV; -n -d --rate] --> B[fit initial logit = log prevalence odds]
    B --> C[compute p = sigmoid(F); residual y - p]
    C --> D[write training_data_gradient.csv]
    D --> E[invoke base Decision_tree.py regression task]
    E --> F[propose update current + rate * tree]
    F --> G[update logits F := F + rate * tree]
    G --> H[measure train and validation binary log loss]
    H --> I{training loss improves and validation patience remains?}
    I -->|yes| J[save tree in gradient forest]
    J -->|repeat until n| C
    I -->|no| K[stop; retain best validation-loss prefix]
    K --> L[sigmoid scores; choose threshold by validation F1]
    L --> M[save forest, loss history, report, test scores]
    M --> N[report fit/inference time, subset sizes, model bytes]
```

## Inputs and outputs

Options: `--input`, `--test`, `--target`, `-n` max tree count, `-d` tree depth, `--rate`, validation fraction, patience, and seed. Outputs include accepted tree artifacts under `figures/gradient_boosted_tree/`, initial logit leaf JSON, forest pickle, train/validation binary-log-loss history/report, and test probability CSV. Temporary gradient input is stored under `figures/gradient_boosting/`. The F1 threshold and stage count are chosen on validation data from training.csv; testing.csv is used only for final reporting. The report records software versions, validation/test metrics, fit/inference timings, and model size.
## How to run and modify parameters

**Run:** `python Decision_tree/Gradient_boosted_forest/Gradient_boosted_tree.py [--input CSV] [--test CSV] [--target NAME] [-n STAGES] [-d DEPTH] [--rate RATE] [--validation-fraction F] [--patience N] [--seed N] [--gradient-data CSV] [--forest-dir DIR]`

**Modify:** `-n`, `-d`, and `--rate` tune stages, tree depth, and learning rate. CLI values override `[gradient_boosted_tree]` in `param.config`; edit that section for persistent defaults.

Runtime defaults load from root `param.config` section `[gradient_boosted_tree]`; command-line values override them. Edit that section to change persistent defaults.
