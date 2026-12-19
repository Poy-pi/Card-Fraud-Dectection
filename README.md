# Credit Card Fraud Detection

This project studies the mathematics behind PCA, KNN, decision trees, Random Forest, and an optional logistic Gradient Boosted Tree extension. Each model is a separate executable script. By default, models train from `archive/training.csv` and evaluate on `archive/testing.csv`.

## Python programs

| Script | Purpose | Main outputs |
| --- | --- | --- |
| `src/PCA_numpy.py` | Manual toy-matrix PCA calculations compared with NumPy and scikit-learn | `figures/pca_numpy_walkthrough.json` |
| `src/SVD.py` | SVD factors, orthogonality, reconstruction, and rank truncation on a toy matrix | `figures/svd_walkthrough.json` |
| `KNN/KNN.py` | Scikit-learn pairwise distances and deterministic voting; validation selects K and threshold | model pickle, test scores, report |
| `KNN/KNN_numpy.py` | NumPy distance/voting implementation with matched validation selection | model pickle, test scores, report |
| `Decision_tree/Decision_tree.py` | Dynamic-width library classification/regression tree; reusable fit/export functions | tree pickle, node JSON, test predictions, report |
| `Decision_tree/decision_tree_numpy.py` | One stump selected by midpoint weighted Gini gain | stump JSON and split table |
| `Decision_tree/Random_forest/Random_forest.py` | Bootstrap samples, calls the base tree, selects a tree prefix on validation data | member trees, forest artifacts, report |
| `Decision_tree/Gradient_boosted_forest/Gradient_boosted_tree.py` | Optional logistic boosting with residual trees and validation-loss stopping | separate boosted forest, loss history, test scores |
| `src/model_utils.py` | Shared CSV validation, feature inference, NumPy calculations, validation selection, and metrics | in-memory helpers imported by model scripts; not a command-line runner |
| `src/param_config.py` | Loads typed defaults from the root parameter file and applies them to script argument parsers | in-memory configuration helpers |
| `src/implementation_comparisons.py` | Matched NumPy/library KNN comparison, NumPy/library stump comparison, and chronological train-only PCA with neighbor-geometry analysis | comparison JSON/CSV files and PCA splits under `figures/` |
| `src/build_report.py` | Combines the Word report with available model and comparison JSON results into a PDF | `report.pdf` |
| `src/graph_results.py` | Builds evaluation figures from model score streams and loss history | PDF figures and same-stem CSV data under `figures/` |
| `run_project.py` | Interactive menu for standalone scripts, required mathematical scenarios, implementation comparisons, and E0–E6 experiment scenarios | Runs selected programs and writes generated artifacts under `figures/` |

## Parameter configuration

Runnable scripts load their defaults from [`param.config`](param.config). The file documents each setting and its accepted choices beside the value. Command-line arguments override config values. Relative paths in the config are resolved from the repository root. The lowercase decision-tree alias uses the `[decision_tree]` section through its canonical runner.

## Data and walkthroughs

The prepared inputs are `archive/training.csv` and `archive/testing.csv`. The source dataset is `archive/creditcard.csv`. The 70/30 chronological split and training-only scaling, SVD denoising, and PCA settings are documented in [`dataset.md`](dataset.md); the original preprocessing entry point was removed, while the prepared CSVs and transformation metadata remain available. The added `implementation_comparisons.py --mode pca` workflow is a separate train-only PCA experiment and writes transformed chronological splits under `figures/`.

Launch the project menu from the repository root:

```bash
.venv/bin/python run_project.py
```

The menu can run any standalone program, the exact-system/PCA, synthetic fraud, and bootstrap walkthrough scenarios, or one recommended experiment scenario at a time. The E1/E3/E4 scenarios reconstruct raw-feature splits using `source_row`; E2/E5/E6 use the prepared PCA splits. E6 is the optional boosting extension. For script-specific options, choose a script and enter additional CLI arguments, or run it directly with `--help`.

## Make targets

The Makefile provides individual module targets, a combined required-modules target, and a report target:

```bash
make required
make all
make knn-pca-ablation
make implementation-comparisons
make report
make graphs
```

`make required` runs the PCA walkthrough, the E1/E2 raw-feature versus prepared-PCA KNN ablation with both KNN implementations, the library Decision Tree, the NumPy stump on the five-point example, Random Forest, and all implementation comparisons. `make knn-pca-ablation` runs just the E1 raw-feature and E2 PCA-feature scenarios. The data PCA comparison uses 10, 20, and 29 components, with 29 as the full-dimension control. `make all` also runs the SVD walkthrough. Individual targets are `pca`, `svd`, `knn`, `knn-pca-ablation`, `decision-tree`, `numpy-stump`, `random-forest`, `gradient-boosted-tree` (optional), `implementation-comparisons`, and `graphs`.

`make report` depends on `required`, so it refreshes the required model and comparison artifacts, including the E1/E2 KNN ablation, before building the report. It converts `report.docx` with LibreOffice so the original page layout, spacing, equations, images, and tables remain intact, then appends model metrics and available implementation-comparison and E1/E2 ablation summaries. LibreOffice must be available on PATH or installed as the Flatpak app configured in `[report]` in `param.config`. The PDF is written to the repository root as `report.pdf`; `report.docx` is read only. `make graphs` runs the required modules and optional boosted-tree extension first, then renders graph PDFs and plot-data CSVs under `figures/` from their score files. `make clean` removes generated model, comparison, graph, and report outputs while preserving the source documents and datasets.

## Model options

Run a script with `--help` for its full CLI. Defaults come from `param.config`; explicit CLI values override them. KNN accepts `-k` neighbor count, `-g` rows per randomly sampled reference group, `-r` group runs, and `--mode euclidean|manhattan|minkowski`. Uniform voting treats neighbors equally. Distance voting uses `wᵢ=1/(dᵢ+ε)`, so nearer neighbors contribute more to the weighted fraud fraction.

The base Decision Tree accepts `--depth` (default 3). The project run compares candidate depths by validation average precision, chooses a cutoff by validation F1, and refits the selected depth on all training rows. The NumPy tree is a single root stump at depth 0 with terminal leaves at depth 1.

Random Forest accepts `-n` bootstrap rows per tree and `-d` maximum depth; it selects a tree-count prefix by validation AP and threshold by validation F1. Logistic Gradient Boosted Trees accept `-n` maximum stages, `-d` depth, and `--rate`; they initialize a log-odds leaf, fit trees to `y-p`, update logits, and select stages using validation binary log loss. The two ensembles store their trees in separate directories.

## Dataset and figures

See [`dataset.md`](dataset.md) for source, schema, labels, checked counts, split, transformation details, and limitations. Model scripts infer feature width from the CSV and exclude `Class`, `Time`, and `source_row` from feature coordinates.

Generated graphs are saved as `figures/*.pdf` with same-stem plotting CSVs. They include precision-recall curves, ranking metrics, descriptive test threshold sensitivity, and the optional boosting train/validation loss curve. Test threshold plots are descriptive and do not choose a model threshold.
