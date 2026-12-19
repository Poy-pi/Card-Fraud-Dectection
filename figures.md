# Generated files in `figures/`

This guide describes the artifacts currently present in `figures/`. The project workflow is drawn in root-level [`figures.pdf`](figures.pdf). Model runs and Make targets can regenerate or replace the listed artifacts. Pickle files are serialized Python models; use only files produced by this project and a trusted run.

## Model results

### KNN implementations

Produced by `KNN/KNN.py` and `KNN/KNN_numpy.py`, respectively.

The library and NumPy implementations have matching output types:

- `knn/knn_model.pkl` and `knn_numpy/knn_model.pkl` are the fitted reference models and preprocessing data for their respective implementations.
- `knn/knn_predictions.csv` and `knn_numpy/knn_predictions.csv` contain each held-out transaction's fraud score, thresholded prediction, and true `Class` label.
- `knn/knn_report.json` and `knn_numpy/knn_report.json` record inputs, selected K and threshold, validation/test metrics, timing, parameters, software versions, and artifact paths.

### Decision Tree

Produced by `Decision_tree/Decision_tree.py`.

- `decision_tree/decision_tree.pkl` is the fitted library tree.
- `decision_tree/decision_tree_structure.json` is a readable export of its nodes and feature names.
- `decision_tree/decision_tree_predictions.csv` contains held-out scores, predictions, and labels.
- `decision_tree/report.json` records validation-based depth/threshold selection, validation and test metrics, timing, model size, and settings.

### Random Forest

Produced by `Decision_tree/Random_forest/Random_forest.py`, which uses the base tree runner for its members.

- `random_forest/random_forest.pkl` is the fitted forest ensemble.
- `random_forest/random_forest_report.json` records bootstrap and tree-selection settings, individual-tree and ensemble metrics, timing, and model size.
- `random_forest/random_forest_scores.csv` contains the ensemble score, thresholded prediction, and true label for each test row.
- `random_forest/current.csv` is a temporary bootstrap sample passed to the base-tree runner; it may contain the last sample created during training.
- `random_forest/tree_001/` through `tree_050/` each contain `decision_tree.pkl` (that member tree) and `decision_tree_structure.json` (its readable node export). The actual tree count depends on the run configuration.

### Optional Gradient Boosted Tree

Produced by `Decision_tree/Gradient_boosted_forest/Gradient_boosted_tree.py`.

- `gradient_boosted_tree/gradient_boosted_forest.pkl` is the fitted boosted ensemble.
- `gradient_boosted_tree/gradient_boosted_forest_report.json` records its initialization, residual-tree updates, validation-based stopping and selection, test metrics, timing, and settings.
- `gradient_boosted_tree/initial_leaf.json` stores the prevalence-based starting logit/probability and initial losses.
- `gradient_boosted_tree/test_scores.csv` contains held-out scores, predictions, and labels.
- `gradient_boosted_tree/training_log_loss.json` stores training and validation binary log loss by boosting stage, along with the selected stage and stopping reason.
- `gradient_boosted_tree/tree_001/` through `tree_050/` each contain `decision_tree.pkl` and `decision_tree_structure.json` for one residual tree. The actual number depends on early stopping and configuration.
- `gradient_boosted_log_loss.pdf` plots training and validation loss by stage; `gradient_boosted_log_loss.csv` contains the plotted values and selection/stopping information.

## Graphs and comparison summaries

`src/graph_results.py` produces the following graph PDFs and same-stem CSVs containing their plotted values:

- `precision_recall.pdf` and `precision_recall.csv` compare model precision-recall curves and average precision.
- `model_metrics.pdf` and `model_metrics.csv` compare held-out ranking and classification metrics, including confusion counts.
- `threshold_sensitivity.pdf` and `threshold_sensitivity.csv` show how threshold changes affect precision, recall, F1, false-positive rate, and confusion counts. These test-set plots are descriptive; they do not select the model threshold.
- `pca_dimension_comparison.pdf` and `pca_dimension_comparison.csv` are an existing KNN dimension-ablation plot and its data. No current Python script in the repository references or regenerates this pair.

## Mathematical walkthroughs

These JSON files are produced by their correspondingly named scripts in `src/`.

- `pca_numpy_walkthrough.json` contains the small-matrix manual PCA calculations and their NumPy, SVD, and scikit-learn comparisons, including projection/reconstruction and numerical checks.
- `svd_walkthrough.json` contains the SVD factors, reconstruction, orthogonality checks, and rank-truncation results for the toy matrix.

## Implementation and preprocessing scenarios

These comparison and PCA preprocessing artifacts are produced by `src/implementation_comparisons.py`, launched directly or through `run_project.py`.

- `scenarios/knn_implementation_comparison/knn_implementation_comparison.json` records matched NumPy/library KNN settings and validation/test score differences.
- `scenarios/knn_implementation_comparison/knn_score_comparison.csv` contains both implementations' held-out scores, their absolute difference, and the true label for each row.
- `scenarios/stump_implementation_comparison/stump_implementation_comparison.json` records the NumPy midpoint/Gini candidates and the library stump's selected split and partition comparison.
- `scenarios/train_only_pca/pca_preprocessing_report.json` records chronological split sizes, training-only scaling/PCA details, explained variance, validation/test KNN metrics for raw, standardized, and PCA-projected features, timing, and one query's neighbor order in all three spaces.
- `scenarios/train_only_pca/knn_preprocessing_scores.csv` contains aligned validation/test labels, scores, and validation-threshold predictions for the three KNN feature representations.
- `scenarios/train_only_pca/training.csv`, `validation.csv`, and `testing.csv` contain the transformed rows for those chronological partitions, including principal components, `Class`, and `Time`.

The combined project report is written to root-level `report.pdf`. It is built from `report/report.docx` and available model/comparison results; the Word file is read only.
