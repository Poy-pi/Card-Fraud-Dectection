# Model graph generator

`graph_results.py` reads the held-out prediction-score CSVs from KNN, NumPy KNN, Decision Tree, Random Forest, and Gradient Boosted Tree runs. It also reads the boosted training/validation binary-log-loss history. It never fits models or chooses thresholds. In addition to the precision–recall, ranking-metric, and boosting-loss figures, it writes descriptive held-out precision/recall/F1/false-positive-rate curves by threshold. Those test curves are for reporting only; threshold selection must use validation data.

Run it after the required model output files exist with `.venv/bin/python src/graph_results.py`, or use `make graphs` to render figures from existing outputs. `make graphs` does not launch model scripts. The default score, loss, and figure paths come from `[graph_results]` in `param.config`; CLI paths override them.

It reads model score and loss artifacts from the configured `figures/` model directories. It creates `precision_recall.pdf` and `precision_recall.csv`, `model_metrics.pdf` and `model_metrics.csv`, `threshold_sensitivity.pdf` and `threshold_sensitivity.csv`, and `gradient_boosted_log_loss.pdf` and `gradient_boosted_log_loss.csv`. The last graph shows both training and validation loss by accepted stage. Each CSV contains the values used to draw its same-stem PDF. All figures go under `figures/`.
