"""Evaluate cluster-restricted KNN on the prepared credit-card fraud data.

The input CSVs are already standardized and reduced to PCA coordinates by
``src/preprocessing.py``. K-means partitions a reproducible, class-stratified
sample of the training data. Each test row is assigned to its nearest cluster
and searches for KNN neighbours only among training rows in that cluster. The
entire test set is evaluated. ``groups`` controls the number of K-means
clusters, while ``steps`` is K-means' maximum number of update iterations.

Run from any directory with the project virtualenv:
    python KNN/knn.py
"""

from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.metrics import average_precision_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAINING_PATH = PROJECT_ROOT / "archive" / "training.csv"
TESTING_PATH = PROJECT_ROOT / "archive" / "testing.csv"
RESULTS_PATH = Path(__file__).resolve().parent / "results.csv"
FIGURE_PATH = PROJECT_ROOT / "figures" / "knn.pdf"

neighbours = (1, 3, 5, 11, 21)
DISTANCES = {
    "euclidean": "euclidean",
    "manhattan": "cityblock",
    "chebyshev": "chebyshev",
    "hamming": "hamming",
    "cosine similarity": "cosine",
}
groups = 8
steps = 10
MAX_TRAINING_ROWS = 25_000
RANDOM_SEED = 42
QUERY_BATCH_SIZE = 256


def load_data(training_path: Path, testing_path: Path):
    """Load every feature column and binary class labels from both CSVs.

    Feature names and count are inferred from the input files, so PCA can
    produce a different number of components on a later preprocessing run.
    """
    training = pd.read_csv(training_path)
    testing = pd.read_csv(testing_path)
    if "Class" not in training or "Class" not in testing:
        raise ValueError("Both CSV files must contain a 'Class' label column")

    feature_columns = [column for column in training.columns if column != "Class"]
    if not feature_columns:
        raise ValueError("Training data must contain at least one feature column besides 'Class'")
    testing_feature_columns = [column for column in testing.columns if column != "Class"]
    if set(testing_feature_columns) != set(feature_columns):
        missing = sorted(set(feature_columns) - set(testing_feature_columns))
        extra = sorted(set(testing_feature_columns) - set(feature_columns))
        details = []
        if missing:
            details.append(f"missing from testing data: {', '.join(missing)}")
        if extra:
            details.append(f"extra in testing data: {', '.join(extra)}")
        raise ValueError(
            "Training and testing feature columns must describe the same dimensions ("
            + "; ".join(details)
            + ")"
        )

    x_train = training[feature_columns].to_numpy(dtype=np.float64)
    y_train = training["Class"].to_numpy(dtype=np.int8)
    # Align test columns to the training order; feature dimension is inferred
    # from the files rather than fixed to a particular PCA component count.
    x_test = testing[feature_columns].to_numpy(dtype=np.float64)
    y_test = testing["Class"].to_numpy(dtype=np.int8)
    for name, values in (("training", x_train), ("testing", x_test)):
        if values.ndim != 2 or not np.isfinite(values).all():
            raise ValueError(f"{name} features must be a finite numeric matrix")
    for name, values in (("training", y_train), ("testing", y_test)):
        if not set(np.unique(values)).issubset({0, 1}):
            raise ValueError(f"{name} Class labels must be binary (0 or 1)")
    return x_train, y_train, x_test, y_test


def select_training_subset(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Select a reproducible, approximately prevalence-preserving subset."""
    if len(y) <= MAX_TRAINING_ROWS:
        return x, y

    rng = np.random.default_rng(RANDOM_SEED)
    selected = []
    for label in (0, 1):
        class_indices = np.flatnonzero(y == label)
        quota = int(round(MAX_TRAINING_ROWS * len(class_indices) / len(y)))
        if label == 1 and len(class_indices) and quota == 0:
            quota = 1
        quota = min(quota, len(class_indices))
        selected.append(rng.choice(class_indices, size=quota, replace=False))
    indices = np.concatenate(selected)
    rng.shuffle(indices)
    return x[indices], y[indices]


def clustered_neighbor_scores(
    x_train: np.ndarray,
    x_test: np.ndarray,
    y_train: np.ndarray,
    train_clusters: np.ndarray,
    test_clusters: np.ndarray,
    metric: str,
) -> tuple[dict[int, np.ndarray], float]:
    """Score each query from neighbours in its assigned cluster only.

    If a cluster has fewer than the requested neighbour count, use all rows in
    that cluster. A cluster with no sampled training rows falls back to the
    full sampled training set.
    """
    max_neighbours = min(max(neighbours), len(x_train))
    scores_by_neighbours = {
        neighbour_count: np.zeros(len(x_test), dtype=np.float64)
        for neighbour_count in neighbours
    }
    start = time.perf_counter()
    for cluster_id in np.unique(test_clusters):
        query_indices = np.flatnonzero(test_clusters == cluster_id)
        reference_indices = np.flatnonzero(train_clusters == cluster_id)
        if not len(reference_indices):
            reference_indices = np.arange(len(x_train))

        cluster_train = x_train[reference_indices]
        cluster_labels = y_train[reference_indices]
        cluster_neighbours = min(max_neighbours, len(reference_indices))
        for first in range(0, len(query_indices), QUERY_BATCH_SIZE):
            query_batch_indices = query_indices[first : first + QUERY_BATCH_SIZE]
            distances = cdist(x_test[query_batch_indices], cluster_train, metric=metric)
            nearest = np.argpartition(
                distances, kth=cluster_neighbours - 1, axis=1
            )[:, :cluster_neighbours]
            nearest_distances = np.take_along_axis(distances, nearest, axis=1)
            order = np.argsort(nearest_distances, axis=1)
            nearest = np.take_along_axis(nearest, order, axis=1)
            neighbor_labels = cluster_labels[nearest]
            for neighbour_count in neighbours:
                effective_count = min(neighbour_count, cluster_neighbours)
                scores_by_neighbours[neighbour_count][query_batch_indices] = (
                    neighbor_labels[:, :effective_count].mean(axis=1)
                )
    return scores_by_neighbours, time.perf_counter() - start


def classification_metrics(y_true: np.ndarray, scores: np.ndarray) -> dict[str, float | int]:
    """Compute binary metrics; a score of exactly 0.5 is classified as 0."""
    predictions = scores > 0.5  # documented tie rule: ties go to legitimate
    actual_fraud = y_true == 1
    actual_legitimate = ~actual_fraud
    tp = int(np.count_nonzero(predictions & actual_fraud))
    fp = int(np.count_nonzero(predictions & actual_legitimate))
    tn = int(np.count_nonzero(~predictions & actual_legitimate))
    fn = int(np.count_nonzero(~predictions & actual_fraud))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
        "average_precision": float(average_precision_score(y_true, scores)),
    }


def evaluate(
    training_path: Path = TRAINING_PATH,
    testing_path: Path = TESTING_PATH,
    results_path: Path = RESULTS_PATH,
    figure_path: Path = FIGURE_PATH,
) -> pd.DataFrame:
    x_train, y_train, x_test, y_test = load_data(training_path, testing_path)
    original_training_rows = len(y_train)
    fit_start = time.perf_counter()
    x_train, y_train = select_training_subset(x_train, y_train)
    if not isinstance(groups, int) or groups < 1:
        raise ValueError("groups must be a positive integer")
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive integer")
    cluster_count = min(groups, len(x_train))
    kmeans = KMeans(
        n_clusters=cluster_count,
        max_iter=steps,
        n_init=10,
        random_state=RANDOM_SEED,
    )
    train_clusters = kmeans.fit_predict(x_train)
    test_clusters = kmeans.predict(x_test)
    fit_seconds = time.perf_counter() - fit_start
    cluster_sizes = np.bincount(train_clusters, minlength=cluster_count)

    rows = []
    for distance_name, scipy_metric in DISTANCES.items():
        scores_by_neighbours, prediction_seconds = clustered_neighbor_scores(
            x_train,
            x_test,
            y_train,
            train_clusters,
            test_clusters,
            scipy_metric,
        )
        for neighbour_count in neighbours:
            scores = scores_by_neighbours[neighbour_count]
            row = {
                "distance": distance_name,
                "neighbours": neighbour_count,
                "groups": cluster_count,
                "steps": steps,
                "smallest_training_cluster": int(cluster_sizes.min()),
                "largest_training_cluster": int(cluster_sizes.max()),
                "feature_count": x_train.shape[1],
                "training_rows_used": len(y_train),
                "training_rows_available": original_training_rows,
                "test_rows": len(y_test),
                "fit_seconds": fit_seconds,
                "prediction_seconds": prediction_seconds,
            }
            row.update(classification_metrics(y_test, scores))
            rows.append(row)

    results = pd.DataFrame(rows)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(results_path, index=False)
    plot_results(results, figure_path)
    return results


def plot_results(results: pd.DataFrame, figure_path: Path = FIGURE_PATH) -> None:
    """Save average precision and F1 curves for distances and configurations."""
    figure_path = Path(figure_path)
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for label, metric in (("Average precision", "average_precision"), ("F1", "f1")):
        axis = axes[0] if metric == "average_precision" else axes[1]
        group_columns = ["distance"]
        if "config_name" in results:
            group_columns = ["config_name", "distance"]
        for group_key, subset in results.groupby(group_columns, sort=False):
            if isinstance(group_key, tuple):
                config_name, distance_name = group_key
                line_label = f"{config_name}: {distance_name}"
            else:
                distance_name = group_key
                line_label = distance_name
            subset = subset.sort_values("neighbours")
            axis.plot(subset["neighbours"], subset[metric], marker="o", label=line_label)
        axis.set_title(label)
        axis.set_xlabel("Number of neighbours")
        axis.set_ylabel(label)
        axis.set_xticks(sorted(results["neighbours"].unique()))
        axis.grid(True, alpha=0.3)
        axis.legend()
    if "config_name" in results:
        fig.suptitle(f"Cluster-restricted KNN ({results['config_name'].nunique()} configurations)")
    else:
        fig.suptitle(f"Cluster-restricted KNN (groups={groups}, steps={steps})")
    fig.savefig(figure_path, format="pdf")
    plt.close(fig)


def parse_config_line(line: str) -> dict[str, object]:
    """Parse a KNN config line of semicolon-separated key=value pairs."""
    values: dict[str, str] = {}
    for item in line.split(";"):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"invalid KNN config item {item!r}; expected key=value")
        key, value = (part.strip() for part in item.split("=", 1))
        if not key or not value or key in values:
            raise ValueError(f"invalid or duplicate KNN config item {item!r}")
        values[key] = value
    required = {
        "name",
        "neighbours",
        "groups",
        "steps",
        "max_training_rows",
        "random_seed",
        "query_batch_size",
    }
    missing = required - values.keys()
    extra = values.keys() - required
    if missing or extra:
        details = []
        if missing:
            details.append(f"missing {', '.join(sorted(missing))}")
        if extra:
            details.append(f"unsupported {', '.join(sorted(extra))}")
        raise ValueError("KNN config " + "; ".join(details))
    if not values["name"] or any(char in values["name"] for char in "/\\"):
        raise ValueError("KNN config name must be a simple label")
    try:
        return {
            "name": values["name"],
            "neighbours": tuple(int(value) for value in values["neighbours"].split(",")),
            "groups": int(values["groups"]),
            "steps": int(values["steps"]),
            "max_training_rows": int(values["max_training_rows"]),
            "random_seed": None if values["random_seed"].lower() in {"none", "null", "unseeded"} else int(values["random_seed"]),
            "query_batch_size": int(values["query_batch_size"]),
        }
    except ValueError as exc:
        raise ValueError("KNN config values must be integers (except the name)") from exc


def _apply_knn_config(config: dict[str, object]) -> None:
    global neighbours, groups, steps, MAX_TRAINING_ROWS, RANDOM_SEED, QUERY_BATCH_SIZE
    neighbours = tuple(config["neighbours"])
    groups = int(config["groups"])
    steps = int(config["steps"])
    MAX_TRAINING_ROWS = int(config["max_training_rows"])
    RANDOM_SEED = config["random_seed"]
    QUERY_BATCH_SIZE = int(config["query_batch_size"])
    if any(count < 1 for count in neighbours):
        raise ValueError("all KNN config neighbour counts must be at least 1")
    if groups < 1 or steps < 1 or MAX_TRAINING_ROWS < 1 or QUERY_BATCH_SIZE < 1:
        raise ValueError("KNN config counts and batch sizes must be positive")


def main() -> None:
    global neighbours, groups, steps, MAX_TRAINING_ROWS, RANDOM_SEED, QUERY_BATCH_SIZE
    global RESULTS_PATH, FIGURE_PATH
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--neighbours",
        type=int,
        nargs="+",
        default=list(neighbours),
        help="neighbour counts to evaluate (default: 1 3 5 11 21)",
    )
    parser.add_argument("--groups", type=int, default=groups, help="number of K-means clusters")
    parser.add_argument("--steps", type=int, default=steps, help="maximum K-means iterations")
    parser.add_argument(
        "--max-training-rows",
        type=int,
        default=MAX_TRAINING_ROWS,
        help="maximum training rows used by KNN",
    )
    parser.add_argument("--random-seed", type=int, default=RANDOM_SEED, help="random seed")
    parser.add_argument(
        "--query-batch-size",
        type=int,
        default=QUERY_BATCH_SIZE,
        help="test rows processed per distance batch",
    )
    parser.add_argument("--config-count", type=int, default=1, help="number of KNN config lines to run")
    parser.add_argument("--results-path", type=Path, default=RESULTS_PATH, help="metrics CSV output path")
    parser.add_argument("--figure-path", type=Path, default=FIGURE_PATH, help="KNN graph output path")
    parser.add_argument(
        "--config-line",
        action="append",
        default=[],
        help="named KNN config as semicolon-separated key=value pairs; may be repeated",
    )
    args = parser.parse_args()
    if any(count < 1 for count in args.neighbours):
        parser.error("all neighbour counts must be at least 1")
    if args.groups < 1 or args.steps < 1:
        parser.error("--groups and --steps must be positive integers")
    if args.max_training_rows < 1 or args.query_batch_size < 1:
        parser.error("--max-training-rows and --query-batch-size must be positive integers")
    if args.config_count < 1:
        parser.error("--config-count must be at least 1")
    RESULTS_PATH = args.results_path
    FIGURE_PATH = args.figure_path

    try:
        if args.config_line:
            config_lines = [line for line in args.config_line if line.strip()]
            if args.config_count > len(config_lines):
                parser.error(
                    f"--config-count is {args.config_count}, but only {len(config_lines)} nonempty config line(s) were supplied"
                )
            configs = [parse_config_line(line) for line in config_lines[: args.config_count]]
            config_names = [str(config["name"]) for config in configs]
            if len(set(config_names)) != len(config_names):
                parser.error("KNN config names must be unique")
            result_sets = []
            with tempfile.TemporaryDirectory(prefix="knn_config_runs_") as temp_dir:
                temp_path = Path(temp_dir)
                for config in configs:
                    _apply_knn_config(config)
                    config_results = evaluate(
                        results_path=temp_path / f"{config['name']}.csv",
                        figure_path=temp_path / f"{config['name']}.pdf",
                    )
                    for key in (
                        "groups",
                        "steps",
                        "max_training_rows",
                        "random_seed",
                        "query_batch_size",
                    ):
                        config_results[key] = config[key]
                    config_results["config_name"] = config["name"]
                    result_sets.append(config_results)
            results = pd.concat(result_sets, ignore_index=True)
            RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
            results.to_csv(RESULTS_PATH, index=False)
            plot_results(results, FIGURE_PATH)
        else:
            if args.config_count != 1:
                parser.error("--config-count greater than 1 requires repeated --config-line arguments")
            neighbours = tuple(args.neighbours)
            groups = args.groups
            steps = args.steps
            MAX_TRAINING_ROWS = args.max_training_rows
            RANDOM_SEED = args.random_seed
            QUERY_BATCH_SIZE = args.query_batch_size
            results = evaluate()
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Training data: {TRAINING_PATH}")
    print(f"Testing data:  {TESTING_PATH}")
    print(f"Metrics saved: {RESULTS_PATH}")
    print(f"Graphs saved:  {FIGURE_PATH}")
    print(f"Feature dimensions: {results['feature_count'].iloc[0]}")
    if "config_name" in results:
        print(f"Configurations tested: {results['config_name'].nunique()}")
    else:
        print(f"K-means groups: {groups}; maximum iterations (steps): {steps}")
    print("Hamming compares exact coordinate equality; PCA coordinates are continuous,")
    print("so its distances may tie. Cosine distance ranks rows by cosine similarity.")
    print("Scores are the fraction of fraud labels among the selected neighbours;")
    print("scores exactly 0.5 are classified as legitimate.")
    with pd.option_context("display.max_columns", None, "display.width", 200):
        print(results.to_string(index=False, float_format=lambda value: f"{value:.6f}"))


if __name__ == "__main__":
    main()
