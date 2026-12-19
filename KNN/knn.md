# Library-backed KNN

`KNN.py` and `KNN_numpy.py` read `archive/training.csv` and `archive/testing.csv`, infer feature count from their shared columns, split only training rows into fitting and validation partitions, and fit scaling/reference groups on fitting rows. Each evaluates the requested `-k`, or candidates in `--k-grid`, by validation average precision and chooses the score threshold by validation F1. It then reports final metrics on testing rows. `KNN.py` uses scikit-learn pairwise distances; `KNN_numpy.py` calculates Minkowski distances and votes with NumPy. Both share the same split, sampling, and output contract.

## Run

```bash
.venv/bin/python KNN/KNN.py --input archive/training.csv --test archive/testing.csv -k 5 -g 1000 -r 5 --mode euclidean
.venv/bin/python KNN/KNN.py -k 5 -g 1000 -r 5 --mode minkowski --p 3 --weights distance
.venv/bin/python KNN/KNN_numpy.py -k 5 -g 1000 -r 5 --mode manhattan
```

`--input` defaults to `archive/training.csv`; `--test` defaults to `archive/testing.csv`; `-k` defaults to 5 neighbors; `--k-grid` optionally supplies candidate K values (the project run uses `1,3,5,11,21`); `--validation-fraction` defaults to 0.15; `-g` defaults to 1000 rows per random reference group; `-r` defaults to 5 group runs. `--mode` accepts `euclidean`, `manhattan`, and `minkowski`; `--p` (default 3) is used only for Minkowski. `--weights` is `uniform` (default) or `distance`; `--scale` defaults to standardization fit on fitting rows; `--seed` defaults to 42; `--target` defaults to `Class`; `--output-dir` defaults to `figures/knn/` for the library implementation and `figures/knn_numpy/` for NumPy.

Uniform voting gives each neighbor weight 1, so the fraud score is the positive-label fraction. Distance-weighted voting uses `w_i=1/(d_i+epsilon)` and score `sum(w_i y_i)/sum(w_i)`. Nearer rows contribute more; epsilon avoids division by zero. The default decision threshold is 0.5. Equal distances are resolved by their order in the sampled reference group.

Each run writes `knn_model.pkl` (scaler, sampled groups, labels, settings and selected threshold), `knn_predictions.csv`, and `knn_report.json` (split, candidate validation AP, validation-selected threshold, test metrics, timings, reference-row counts, and serialized model size).
