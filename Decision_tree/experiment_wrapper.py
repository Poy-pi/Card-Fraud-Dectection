"""Run named configuration sweeps for tree and forest classifiers.

Each ``--config-line`` describes one run with semicolon-separated
``key=value`` pairs. ``--config-count`` selects how many nonempty lines to run.
Results are tested on the same held-out CSV, written to a summary CSV, and
plotted as average precision and F1 by configuration.

Examples::

    python Decision_tree/experiment_wrapper.py --model standalone-tree --config-count 2 \
        --config-line 'name=tree_1k;rows=1000;random_state=42' \
        --config-line 'name=tree_5k;rows=5000;random_state=42'
    python Decision_tree/experiment_wrapper.py --model random-forest --config-count 1 \
        --config-line 'name=rf_10x5k;n=10;m=5000;random_state=42'
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


DECISION_TREE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DECISION_TREE_DIR.parent
sys.path.insert(0, str(DECISION_TREE_DIR))
sys.path.insert(0, str(DECISION_TREE_DIR / "Random_forest"))
sys.path.insert(0, str(DECISION_TREE_DIR / "Gradient_boosted_forest"))

from decision_tree import load_training_data, train as train_tree
from forest_test import predict_gradient_boosted_forest, predict_random_forest, read_model
from gradient_boosted_forest import train_boosted_forest
from random_forest import train_forest


TRAINING_PATH = PROJECT_ROOT / "archive" / "training.csv"
TESTING_PATH = PROJECT_ROOT / "archive" / "testing.csv"
DEFAULT_RESULTS_DIR = DECISION_TREE_DIR / "experiment_results"
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "figures"

MODEL_DEFAULT_NAMES = {
    "standalone-tree": "standalone_tree_sweep",
    "random-forest": "random_forest_sweep",
    "gradient-boosted-forest": "gradient_boosted_forest_sweep",
}

DEFAULT_CONFIGS = {
    "standalone-tree": ["name=tree_10000;rows=10000;random_state=42"],
    "random-forest": ["name=rf_10x10000;n=10;m=10000;random_state=42"],
    "gradient-boosted-forest": [
        "name=gb_10x10000_lr0.1_d3;n=10;m=10000;random_state=42;learning_rate=0.1;max_depth=3"
    ],
}


def _parse_scalar(value: str, key: str) -> int | float | None:
    if value.lower() in {"none", "null", "unseeded"}:
        return None
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError as exc:
            raise ValueError(f"configuration value for {key!r} must be numeric") from exc


def parse_config_line(line: str, model: str) -> dict[str, object]:
    """Parse a named semicolon-separated run configuration."""
    values: dict[str, str] = {}
    for item in line.split(";"):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"invalid config item {item!r}; expected key=value")
        key, value = (part.strip() for part in item.split("=", 1))
        if not key or not value:
            raise ValueError(f"invalid config item {item!r}; key and value are required")
        if key in values:
            raise ValueError(f"duplicate config key {key!r}")
        values[key] = value

    required = {
        "standalone-tree": {"name", "rows"},
        "random-forest": {"name", "n", "m"},
        "gradient-boosted-forest": {"name", "n", "m", "learning_rate", "max_depth"},
    }[model]
    allowed = {
        "standalone-tree": required | {"random_state"},
        "random-forest": required | {"random_state"},
        "gradient-boosted-forest": required | {"random_state"},
    }[model]
    missing = required - values.keys()
    extra = values.keys() - allowed
    if missing:
        raise ValueError(f"config {values.get('name', '<unnamed>')!r} is missing: {', '.join(sorted(missing))}")
    if extra:
        raise ValueError(f"unsupported {model} config key(s): {', '.join(sorted(extra))}")
    name = values["name"]
    if Path(name).name != name or name in {".", ".."}:
        raise ValueError("configuration names must be simple labels, not paths")

    parsed: dict[str, object] = {"name": name, "random_state": None}
    for key, value in values.items():
        if key == "name":
            continue
        parsed[key] = _parse_scalar(value, key)
    return parsed


def _load_aligned_data(
    training_path: Path,
    testing_path: Path,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    feature_names, x_train, y_train = load_training_data(training_path)
    test_names, x_test, y_test = load_training_data(testing_path)
    if set(test_names) != set(feature_names):
        raise ValueError("Training and testing feature names must match")
    test_column_order = [test_names.index(name) for name in feature_names]
    return feature_names, x_train, y_train, x_test[:, test_column_order], y_test


def _metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float | int]:
    predicted = scores > 0.5
    actual_fraud = labels == 1
    actual_legitimate = ~actual_fraud
    tp = int(np.count_nonzero(predicted & actual_fraud))
    fp = int(np.count_nonzero(predicted & actual_legitimate))
    tn = int(np.count_nonzero(~predicted & actual_legitimate))
    fn = int(np.count_nonzero(~predicted & actual_fraud))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": (tp + tn) / len(labels),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "average_precision": float(average_precision_score(labels, scores)),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def run_sweep(
    model: str,
    configs: list[dict[str, object]],
    training_path: Path = TRAINING_PATH,
    testing_path: Path = TESTING_PATH,
) -> pd.DataFrame:
    """Fit and evaluate the selected model for every configuration."""
    feature_names, x_train, y_train, x_test, y_test = _load_aligned_data(
        Path(training_path), Path(testing_path)
    )
    rows: list[dict[str, object]] = []
    with tempfile.TemporaryDirectory(prefix="fraud_model_runs_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        for config_number, config in enumerate(configs, start=1):
            model_path = tmp_path / f"configuration_{config_number}.csv"
            if model == "standalone-tree":
                estimator, rows_used, fit_seconds = train_tree(
                    n=int(config["rows"]),
                    random_state=config["random_state"],
                    training_path=training_path,
                    tree_path=model_path,
                    mode="standalone",
                )
                class_indices = np.flatnonzero(estimator.classes_ == 1)
                scores = (
                    estimator.predict_proba(x_test)[:, int(class_indices[0])]
                    if len(class_indices)
                    else np.zeros(len(y_test), dtype=np.float64)
                )
                run_parameters = {"n": config["rows"], "m": ""}
            elif model == "random-forest":
                _, rows_used, fit_seconds = train_forest(
                    n_trees=int(config["n"]),
                    rows_per_tree=int(config["m"]),
                    random_state=config["random_state"],
                    training_path=training_path,
                    output_path=model_path,
                )
                model_type, _, model_rows = read_model(model_path)
                if model_type != "random_forest":
                    raise ValueError("Random-forest trainer produced an unexpected model type")
                scores = predict_random_forest(x_test, model_rows)
                run_parameters = {"n": config["n"], "m": config["m"]}
            else:
                _, rows_used, fit_seconds = train_boosted_forest(
                    n_trees=int(config["n"]),
                    rows_per_tree=int(config["m"]),
                    random_state=config["random_state"],
                    learning_rate=float(config["learning_rate"]),
                    max_depth=int(config["max_depth"]),
                    training_path=training_path,
                    output_path=model_path,
                )
                model_type, _, model_rows = read_model(model_path)
                if model_type != "gradient_boosted_forest":
                    raise ValueError("Boosted-forest trainer produced an unexpected model type")
                scores = predict_gradient_boosted_forest(x_test, model_rows)
                run_parameters = {
                    "n": config["n"],
                    "m": config["m"],
                    "learning_rate": config["learning_rate"],
                    "max_depth": config["max_depth"],
                }

            result: dict[str, object] = {
                "config_number": config_number,
                "config_name": config["name"],
                "model": model,
                "training_rows_used": rows_used,
                "test_rows": len(y_test),
                "fit_seconds": fit_seconds,
                "random_state": config["random_state"] if config["random_state"] is not None else "unseeded",
                **run_parameters,
            }
            result.update(_metrics(y_test, scores))
            rows.append(result)
            print(
                f"{config_number}/{len(configs)} {config['name']}: "
                f"AP={result['average_precision']:.6f}, F1={result['f1']:.6f}, "
                f"accuracy={result['accuracy']:.6f}"
            )
    return pd.DataFrame(rows)


def save_sweep_graph(results: pd.DataFrame, model: str, output_path: Path) -> None:
    """Plot average precision and F1 for each named configuration."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    x_values = np.arange(len(results))
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for axis, metric, title in zip(
        axes,
        ("average_precision", "f1"),
        ("Average precision", "F1 at threshold 0.5"),
    ):
        axis.plot(x_values, results[metric], marker="o", linewidth=1.5)
        axis.set_title(title)
        axis.set_ylabel(title)
        axis.set_xticks(x_values)
        axis.set_xticklabels(results["config_name"], rotation=35, ha="right")
        axis.set_xlabel("Configuration")
        axis.set_ylim(bottom=0)
        axis.grid(True, alpha=0.3)
    figure.suptitle(f"{model.replace('-', ' ').title()} configuration sweep")
    figure.savefig(output_path, format="pdf")
    plt.close(figure)


def _default_configs(model: str) -> list[str]:
    return DEFAULT_CONFIGS[model]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        required=True,
        choices=tuple(MODEL_DEFAULT_NAMES),
        help="model family to sweep",
    )
    parser.add_argument("--config-count", type=int, default=1, help="number of config lines to run")
    parser.add_argument(
        "--config-line",
        action="append",
        default=[],
        help="named config as semicolon-separated key=value pairs; may be repeated",
    )
    parser.add_argument("--training", type=Path, default=TRAINING_PATH)
    parser.add_argument("--testing", type=Path, default=TESTING_PATH)
    parser.add_argument("--output-name", default=None, help="base name for summary CSV and PDF")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    args = parser.parse_args()

    if args.config_count < 1:
        parser.error("--config-count must be at least 1")
    raw_configs = [line for line in args.config_line if line.strip()] or _default_configs(args.model)
    if args.config_count > len(raw_configs):
        parser.error(
            f"--config-count is {args.config_count}, but only {len(raw_configs)} nonempty config line(s) were supplied"
        )
    try:
        configs = [parse_config_line(line, args.model) for line in raw_configs[: args.config_count]]
        if len({str(config["name"]) for config in configs}) != len(configs):
            raise ValueError("configuration names must be unique")
        results = run_sweep(args.model, configs, args.training, args.testing)
        output_name = args.output_name or MODEL_DEFAULT_NAMES[args.model]
        if Path(output_name).name != output_name or output_name in {"", ".", ".."}:
            raise ValueError("--output-name must be a simple filename stem")
        summary_path = args.results_dir / f"{output_name}.csv"
        graph_path = args.figures_dir / f"{output_name}.pdf"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(summary_path, index=False)
        save_sweep_graph(results, args.model, graph_path)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(f"Summary CSV: {summary_path.resolve()}")
    print(f"Graph PDF: {graph_path.resolve()}")


if __name__ == "__main__":
    main()
