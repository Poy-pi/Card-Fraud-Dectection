# src/PCA_numpy.py schematic

```mermaid
flowchart TD
    A[Four two-dimensional toy points] --> B[Manual mean and centered matrix]
    B --> C[Sample covariance]
    C --> D[Closed-form symmetric 2 by 2 eigenpairs]
    D --> E[Explained variance, PC1 projection and reconstruction]
    E --> K[Check leading projector symmetry and idempotence]
    C --> F[Compare with NumPy eigh and SVD]
    C --> G[Compare with scikit-learn PCA]
    E --> H[Add observation (3, -2) and refit]
    H --> I[Compare two training samples on shared held-out points]
    E --> J[Print calculations and save JSON]
    K --> J
    F --> J
    G --> J
    I --> J
```

**Input:** fixed toy observations in the script; no data CSV is read. Optional `--output` changes the JSON destination, which defaults to `figures/pca_numpy_walkthrough.json`.

**Output:** mean, covariance, eigenpairs, explained variance, projections, reconstruction/SSE, orthogonality and leading-projector symmetry/idempotence errors, implementation comparison, and training-sample/subspace comparison in terminal output and JSON.
## How to run and modify parameters

**Run:** `python src/PCA_numpy.py [--output PATH]`

**Modify:** Fixed toy observations are source constants. `--output` overrides the destination; change its persistent default in `[pca_numpy]` in `param.config`. Edit the source constants to change the toy data.

Runtime defaults load from root `param.config` section `[pca_numpy]`; command-line values override them. Edit that section to change persistent defaults.
