# Credit Card Fraud Detection

This project explores PCA, KNN, Decision Trees, and Random Forests for credit-card fraud detection. Gradient Boosted Trees are included as an optional extension. Models use `archive/training.csv` and `archive/testing.csv` by default.

## Run the project

Start the interactive menu:

```bash
.venv/bin/python run_project.py
```

## Make targets

Use `make <target>` from the repository root. Every target uses the `.venv` Python environment except `setup`, which creates it.

| Target | What it does |
| --- | --- |
| `setup` | Creates `.venv` and installs dependencies. |
| `install` | Installs dependencies into an existing `.venv`. |
| `pca` | Runs the toy-matrix PCA walkthrough. |
| `svd` | Runs the toy-matrix SVD walkthrough. |
| `knn` | Runs library and NumPy KNN with the configured K grid. |
| `knn-pca-ablation` | Runs E1 raw-feature and E2 PCA-feature KNN scenarios. |
| `decision-tree` | Trains and evaluates the library Decision Tree, selecting depth on validation data. |
| `numpy-stump` | Runs the NumPy stump on the five-point example. |
| `random-forest` | Trains and evaluates the library Random Forest. |
| `gradient-boosted-tree` | Runs the optional logistic Gradient Boosted Tree extension. |
| `implementation-comparisons` | Compares KNN and stump implementations and runs PCA comparisons at 10, 20, and 29 components. |
| `required` | Runs PCA, the KNN ablation, Decision Tree, NumPy stump, Random Forest, and implementation comparisons. |
| `all` | Runs `required` and the SVD walkthrough. |
| `report` | Runs `required`, then builds root `report.pdf` from `report/report.docx` and available results. The DOCX is read only. |
| `graphs` | Runs `required` and boosted-tree, then generates graph PDFs and matching CSVs under `figures/`. |
| `clean` | Removes generated model, comparison, graph, and report outputs. |

Example:

```bash
make required
make report
make graphs
```

## Configuration and data

Script defaults and output paths are documented in [`param.config`](param.config); command-line options override defaults. The `[run_project]` section controls wrapper paths and scenario K values, `[implementation_comparisons]` controls paired comparisons and their output root, and `[make]` controls the Makefile PCA component grid and stump fixture path. Project data and preprocessing details are in [`dataset.md`](dataset.md). Generated model, comparison, scenario, and graph artifacts go under `figures/`. See [`report/DELIVERABLES.md`](report/DELIVERABLES.md) for the Part 10 deliverable index.

For options specific to a script, run it with `--help`. The wrapper and experiment scenarios are described in [`run_project.md`](run_project.md).
