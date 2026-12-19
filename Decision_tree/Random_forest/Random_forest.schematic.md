# Schematic: `Decision_tree/Random_forest/Random_forest.py`

## Purpose

Bootstrap Random Forest runner. It delegates every individual tree fit to the base tree CLI, as required, then averages individual fraud probabilities.

## Flow

```mermaid
flowchart TD
    A[training.csv, test.csv, -n, -d, -t] --> B[split training into fitting and validation]
    B --> C[bootstrap n rows from fitting rows]
    C --> D[write figures/random_forest/current.csv]
    D --> E[invoke fixed-depth library tree with sqrt features and --no-select-depth]
    E --> F[repeat to maximum candidate tree count]
    F --> G[select tree-count prefix by validation AP]
    G --> H[select threshold by validation F1]
    H --> I[score selected forest on testing rows]
    I --> J[write selected trees, scores and report]
```

## Inputs and outputs

Defaults: training/testing CSVs under `archive/`, `-n 1000`, `-d 3`, `-t 50`, tree candidates `10,25,50`, and validation fraction 0.15. Options also include seed and output/current paths. Each bootstrap member is fit at fixed depth with its own validation selection disabled; forest-level validation selects the ensemble prefix and threshold. Outputs include selected base-tree artifacts, `random_forest.pkl`, validation-selection report, and `random_forest_scores.csv` under `figures/random_forest/`. The `current.csv` file is the sampled tree input in that directory. The forest report records software versions, validation and test metrics, timings, and model size.
## How to run and modify parameters

**Run:** `python Decision_tree/Random_forest/Random_forest.py [--input CSV] [--test CSV] [--target NAME] [-n ROWS] [-d DEPTH] [-t TREES] [--tree-candidates LIST] [--validation-fraction F] [--seed N] [--current CSV] [--forest-dir DIR]`

**Modify:** `-n`, `-d`, and `-t` set bootstrap sample size, tree depth, and candidate forest size. CLI values override `[random_forest]` in `param.config`; edit that section for persistent defaults.

Runtime defaults load from root `param.config` section `[random_forest]`; command-line values override them. Edit that section to change persistent defaults.
