# Implementation Comparisons and Dataset PCA

`src/implementation_comparisons.py` provides three focused workflows launched from the `run_project.py` mathematical scenario menu.

## Modes

- `--mode knn` runs NumPy and scikit-learn pairwise-distance KNN on the same training/validation split, preprocessing, sampled reference groups, voting weights, and deterministic distance/row tie rule. It reports score differences and AP for both validation and test scores.
- `--mode stump` enumerates midpoint Gini splits for the instruction's five synthetic points and compares the best partition with a scikit-learn depth-one tree. Equal-gain equivalent partitions are accepted.
- `--mode pca` reads the raw transaction CSV, makes a chronological 70/15/15 train/validation/test split while keeping equal timestamps together, and fits standardization/PCA on training rows only. It evaluates KNN on unscaled raw, standardized raw, and PCA-projected features using the same split, sampled reference groups, K, distance, and vote settings. Each representation selects its threshold on validation F1 and reports validation/test metrics in both a concise console summary and the JSON. The report also compares a validation query's neighbor order before scaling, after scaling, and after projection.

## Running and arguments

Run one mode from the repository root:

```bash
.venv/bin/python src/implementation_comparisons.py --mode knn
.venv/bin/python src/implementation_comparisons.py --mode stump
.venv/bin/python src/implementation_comparisons.py --mode pca
```

Common options are `--input`, `--test`, `--raw-source`, `--target`, `--output-dir`, and `--seed`. KNN also accepts `-k`, `-g/--group-size`, `-r/--rounds`, `--mode-distance` (`euclidean`, `manhattan`, or `minkowski`), `--p`, `--weights`, `--scale`, and `--validation-fraction`. PCA accepts `--components`, `--train-fraction`, `--pca-validation-fraction`, and `--scale`.

The wrapper supplies the configured prepared training/testing CSV paths for KNN, the configured raw source path for PCA, and writes each result under `figures/scenarios/`. Direct-run defaults and the wrapper's comparison settings load from `[implementation_comparisons]` in root `param.config`; CLI values override them. To change parameters, edit that section or pass overrides when running the script directly.

## Outputs

KNN writes `knn_implementation_comparison.json` and `knn_score_comparison.csv`. The stump mode writes `stump_implementation_comparison.json`. PCA writes `training.csv`, `validation.csv`, `testing.csv`, `knn_preprocessing_scores.csv`, and `pca_preprocessing_report.json` under its output directory. The score CSV contains aligned validation/test labels, scores, and validation-threshold predictions for all three feature representations. Direct runs default to `figures/comparisons/`; wrapper runs use `figures/scenarios/`. PCA output rows contain principal-component columns, `Class`, and `Time` when present; the PCA fitting statistics are learned exclusively from the chronological training partition. The report records per-representation validation/test AP, ROC-AUC, confusion metrics, and scoring time, plus a shared query's neighbor order in original, scaled, and projected coordinates.
