# Schematic: `Decision_tree/decision_tree_numpy.py`

## Purpose

NumPy implementation of one decision stump. It shares CSV schema inference and explicit Gini/split-candidate calculations with the support package.

## Flow

```mermaid
flowchart TD
    A[CSV and target name] --> B[load_labeled_csv; infer feature count]
    B --> C[compute parent Gini]
    C --> D[enumerate midpoint threshold candidates]
    D --> E[compute weighted child Gini and gain]
    E --> F[choose maximum-gain root split at depth 0]
    F --> G[make two terminal leaves at depth 1]
    G --> H[write candidate table and tree JSON]
```

## Inputs and outputs

Inputs: `--input` (defaults to `archive/training.csv`), `--target`, `--depth` (0 or 1; the fitted tree remains one stump), and `--output-dir` (defaults to `figures/decision_tree_numpy/`). Output: `decision_tree_numpy.json`, containing detected matrix shape, candidate Gini calculations, selected split, and child leaf class counts/predictions.
## How to run and modify parameters

**Run:** `python Decision_tree/decision_tree_numpy.py [--input CSV] [--target NAME] [--depth 0|1] [--output-dir DIR]`

**Modify:** CLI values override `[decision_tree_numpy]` in `param.config`; edit that section for persistent input, target, depth, or output defaults. The stump calculation is defined in the script.

Runtime defaults load from root `param.config` section `[decision_tree_numpy]`; command-line values override them. Edit that section to change persistent defaults.
