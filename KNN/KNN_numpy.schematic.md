# Schematic: `KNN/KNN_numpy.py`

## Purpose

NumPy implementation with the same external behavior as `KNN.py`. It fits no parametric model; each run stores a sampled reference group and computes distances to query rows.

## Flow

```mermaid
flowchart TD
    A[CSV and -k or --k-grid] --> B[infer numeric features and target]
    B --> C[split training rows chronologically or stratified]
    C --> D[fit NumPy scaler and sample fitting groups]
    D --> E[NumPy Minkowski distance and stable top-k on validation]
    E --> F[select K by AP and threshold by validation F1]
    F --> G[score test rows with selected K]
    G --> H[write pickle, predictions and metrics]
    H --> I[report fit/inference time, subset rows, model bytes]
```

## Inputs and outputs

It accepts the same arguments and defaults as `KNN.py` and emits the same artifact names under its separate default output directory, `figures/knn_numpy/`. It calls `model_utils.knn_scores` for NumPy distance, stable neighbor selection, and voting calculations. Training must come from the training CSV; test scores must come from the testing CSV. Its report includes software versions, validation selection, test metrics, timings, reference counts, and serialized size.
## How to run and modify parameters

**Run:** `python KNN/KNN_numpy.py [--input CSV] [--test CSV] [-k K] [-g ROWS] [-r RUNS] [--mode euclidean|manhattan|minkowski] [--p P] [--k-grid LIST] [--validation-fraction F] [--weights uniform|distance] [--scale standard|none] [--seed N] [--output-dir DIR]`

**Modify:** CLI options override `[knn_numpy]` in `param.config`; edit that section for persistent defaults. `python KNN/KNN_numpy.py --help` lists all options.

Runtime defaults load from root `param.config` section `[knn_numpy]`; command-line values override them. Edit that section to change persistent defaults.
