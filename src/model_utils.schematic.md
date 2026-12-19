# Schematic: `src/model_utils.py`

## Purpose

Shared low-level input validation and numerical helpers. It supports independent KNN and tree scripts without combining their entry points.

## How to run and change parameters

This is an import-only module and has no command-line arguments. Run a model entry point such as `python KNN/KNN.py --help` or `python Decision_tree/Decision_tree_numpy.py --help`; tune model and experiment parameters in that entry point's CLI options or defaults. Change shared calculation behavior here only when all importing scripts should receive the change.

## Flow

```mermaid
flowchart TD
    A[CSV path + target name] --> B[validate and infer numeric X/y]
    C[KNN arrays] --> D[NumPy Minkowski distance + stable top-k]
    D --> E[uniform or inverse-distance score]
    F[tree arrays] --> G[impurity + every midpoint candidate]
    J[training rows] --> K[chronological or stratified validation split]
    K --> L[select F1 threshold on validation]
    H[true labels + scores] --> I[AP, ROC-AUC, confusion and rates]
    M[software environment] --> N[version dictionary for model reports]
```

## Inputs and outputs

`load_labeled_csv` returns the source frame, inferred feature matrix, target vector, and feature names. `knn_scores` returns fraud score arrays by requested K. `impurity` and `stump_candidates` return Gini/entropy and split candidates. Metric functions and `software_versions` return JSON-ready dictionaries. No model files or graphs are written here.
## How to run and modify parameters

**Run:** `Import only; no direct run command or CLI.`

**Modify:** Use the calling script's CLI for experiment settings. Edit function defaults in `src/model_utils.py` only for shared behavior used by all importers.
