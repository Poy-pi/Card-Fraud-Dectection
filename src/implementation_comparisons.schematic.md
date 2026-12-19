# Schematic: `src/implementation_comparisons.py`

## Purpose

Runs the three comparison workflows exposed by the root wrapper: matched NumPy/library KNN scores, a NumPy/library decision-stump comparison, and train-only PCA preprocessing for the raw transaction dataset.

## Flow

```mermaid
flowchart TD
    A[--mode selection] --> B{knn, stump, or pca}
    B -->|knn| C[load matching CSV schemas and split training rows]
    C --> D[fit scaler on fitting rows and sample shared reference groups]
    D --> E[score with NumPy and sklearn distance implementations]
    E --> F[write score differences and metrics]
    B -->|stump| G[enumerate toy-data midpoint Gini candidates]
    G --> H[fit sklearn depth-one tree]
    H --> I[compare root partition and gains]
    B -->|pca| J[read raw transactions and sort by Time]
    J --> K[chronological train/validation/test split]
    K --> L[fit scaler and PCA on training rows only]
    L --> M[compare sampled neighbors before scaling and after projection]
    M --> N[transform and write all three splits plus report]
```

## Inputs and outputs

KNN reads configured prepared training/testing CSVs and writes comparison JSON plus aligned test-score CSV. Stump uses the five synthetic labeled observations from instruction §7.4 and writes a JSON comparison. PCA reads the configured raw transaction source, compares a sampled query's neighbors in original, standardized and projected coordinates, and writes transformed training, validation, and testing CSVs plus a JSON preprocessing report. Direct-run outputs default to `figures/comparisons/`; wrapper outputs are under `figures/scenarios/`. PCA requires finite numeric features and a `Time` and `Class` column.

## How to run and change parameters

**Run:** Choose one of the three new choices in `.venv/bin/python run_project.py`, or run `.venv/bin/python src/implementation_comparisons.py --mode knn|stump|pca` with exactly one mode.

**Arguments:** Common options include `--input`, `--test`, `--raw-source`, `--target`, `--output-dir`, and `--seed`. KNN accepts `-k`, `-g/--group-size`, `-r/--rounds`, `--mode-distance`, `--p`, `--weights`, `--scale`, and `--validation-fraction`. PCA accepts `--components`, `--train-fraction`, `--pca-validation-fraction`, and `--scale`.

**Modify:** Change comparison defaults in `[implementation_comparisons]` in root `param.config`; the wrapper passes these to each selected workflow. Direct CLI arguments override them. Scaling and PCA are fitted from the chronological training partition only.
