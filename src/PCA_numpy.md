# Manual PCA Walkthrough

`src/PCA_numpy.py` is the small-matrix PCA walkthrough required by `instruction.pdf` section 6.2. It computes the sample mean and covariance directly, solves the symmetric 2×2 eigenproblem from its entries, projects the four toy observations onto the leading direction, reconstructs them, and reports reconstruction error, eigenvector orthogonality, and leading-projector symmetry/idempotence errors.

It compares the manual eigenvalues and leading subspace with `numpy.linalg.eigh`, NumPy SVD, and scikit-learn PCA. Eigenvector signs are not compared; the script compares leading-subspace projectors. It adds the documented `(3, -2)` observation and reports the changed covariance/subspace. It also fits two different training samples and compares explained variance, subspaces, and reconstruction error on the same held-out points.

Run:

```bash
.venv/bin/python src/PCA_numpy.py
```

The script prints all calculation results and writes the same JSON report by default to `figures/pca_numpy_walkthrough.json`. Use `--output PATH` to choose another JSON destination. This is a mathematical walkthrough that reads no transaction CSV and does not preprocess the project dataset.
