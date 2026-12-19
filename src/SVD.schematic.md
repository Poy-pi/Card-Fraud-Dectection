# Schematic: `src/SVD.py`

## Purpose

Demonstrates matrix factorization, orthogonality, reconstruction, and rank truncation on a small fixed matrix. It uses NumPy's SVD solver and does not process the fraud dataset.

## Flow

```mermaid
flowchart TD
    A[fixed 3×2 toy matrix] --> B[NumPy thin SVD: U, singular values, Vᵀ]
    B --> C[reconstruct full matrix]
    B --> D[retain requested leading rank]
    D --> E[compute approximation error and retained energy]
    C --> F[check reconstruction and orthogonality]
    E --> G[write JSON result]
    F --> G
```

## Inputs and outputs

Inputs are the fixed matrix, optional `--rank` (1 by default), and optional `--output` (`figures/svd_walkthrough.json` by default). The JSON contains factors, orthogonality checks, the full and truncated reconstructions, Frobenius errors, and retained energy. The script does not write graph files or transaction data.
## How to run and modify parameters

**Run:** `python src/SVD.py [--rank N] [--output PATH]`

**Modify:** `--rank` and `--output` override the `[svd]` values in `param.config`. Edit that section for persistent defaults; the fixed matrix is defined in `src/SVD.py`.

Runtime defaults load from root `param.config` section `[svd]`; command-line values override them. Edit that section to change persistent defaults.
