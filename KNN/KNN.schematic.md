# Schematic: `KNN/KNN.py`

## Purpose

Scikit-learn pairwise-distance implementation of KNN with explicit, deterministic NumPy voting. A random reference group is drawn for each repetition; fraud scores are averaged across repetitions.

## Flow

```mermaid
flowchart TD
    A[training/test CSV and -k or --k-grid] --> B[load CSV; infer feature width]
    B --> C[split training rows chronologically or stratified]
    C --> D[fit scaler and sample groups from fitting rows]
    D --> E[score K candidates on validation rows]
    E --> F[select K by AP and threshold by validation F1]
    F --> G[score test rows with selected model]
    G --> H[write model, predictions and report]
    I --> J[report fit/inference time, subset rows, model bytes]
```

## Inputs and outputs

Options include `--input`, `--test`, `--target`, `-k`, `-g`/`--group-size`, `-r`/`--rounds`, `--mode`, `--p`, `--weights`, `--scale`, `--seed`, and `--output-dir`. Input matrix width is inferred; target, Time, and source_row are excluded from features. Outputs are `knn_model.pkl`, `knn_predictions.csv`, and `knn_report.json` under `figures/knn/` by default. The report includes software versions, validation selection, test metrics, timings, reference counts, and serialized size.
## How to run and modify parameters

**Run:** `python KNN/KNN.py [--input CSV] [--test CSV] [-k K] [-g ROWS] [-r RUNS] [--mode euclidean|manhattan|minkowski] [--p P] [--k-grid LIST] [--validation-fraction F] [--weights uniform|distance] [--scale standard|none] [--seed N] [--output-dir DIR]`

**Modify:** CLI options override `[knn_library]` in `param.config`; edit that section for persistent defaults. `python KNN/KNN.py --help` lists all arguments.

Runtime defaults load from root `param.config` section `[knn_library]`; command-line values override them. Edit that section to change persistent defaults.
