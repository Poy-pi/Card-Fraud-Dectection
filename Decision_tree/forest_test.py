"""Evaluate saved random-forest and gradient-boosted-forest CSV models.

Pass the prepared test CSV as the positional argument. By default, both saved
models under ``Random_forest/`` and ``Gradient_boosted_forest/`` are tested.

Example::

    python Decision_tree/forest_test.py archive/testing.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


DECISION_TREE_DIR = Path(__file__).resolve().parent
DEFAULT_RF_PATH = DECISION_TREE_DIR / "Random_forest" / "forest.csv"
DEFAULT_GB_PATH = DECISION_TREE_DIR / "Gradient_boosted_forest" / "forest.csv"


def read_model(path: Path) -> tuple[str, list[str], list[dict[str, str]]]:
    """Read a forest CSV and return its type, input feature schema, and rows."""
    with Path(path).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
    if not rows:
        raise ValueError(f"Forest CSV contains no nodes: {path}")

    model_types = {row.get("model_type", "") for row in rows}
    if len(model_types) != 1 or not next(iter(model_types)):
        raise ValueError(f"Forest CSV must contain exactly one model_type: {path}")
    model_type = next(iter(model_types))
    if model_type not in {"random_forest", "gradient_boosted_forest"}:
        raise ValueError(f"Unsupported forest type {model_type!r} in {path}")

    schema_text = next(
        (row.get("feature_names_json", "") for row in rows if row.get("feature_names_json")),
        "",
    )
    if not schema_text:
        raise ValueError(f"Forest CSV has no feature schema: {path}")
    feature_names = json.loads(schema_text)
    if not isinstance(feature_names, list) or not feature_names:
        raise ValueError(f"Forest CSV has an invalid feature schema: {path}")
    return model_type, feature_names, rows


def _traverse_tree(
    features: np.ndarray,
    nodes: list[dict[str, str]],
    leaf_value_column: str,
) -> np.ndarray:
    """Return one saved leaf value per row by traversing a node table."""
    node_by_id = {int(node["node_id"]): node for node in nodes}
    predictions = np.empty(features.shape[0], dtype=np.float64)
    active_rows = np.arange(features.shape[0])
    node_ids = np.zeros(features.shape[0], dtype=np.int64)
    traversals = 0

    while len(active_rows):
        if traversals > len(nodes):
            raise ValueError("Forest tree contains a cycle")
        traversals += 1
        next_node_ids = np.empty_like(node_ids)
        keep_active = np.ones(len(active_rows), dtype=bool)
        for node_id in np.unique(node_ids):
            positions = np.flatnonzero(node_ids == node_id)
            node = node_by_id.get(int(node_id))
            if node is None:
                raise ValueError(f"Forest tree refers to missing node {node_id}")
            left = int(node["left_child"])
            right = int(node["right_child"])
            if left == right == -1:
                value = node.get(leaf_value_column, "")
                if value == "":
                    raise ValueError(f"Leaf is missing {leaf_value_column}")
                predictions[active_rows[positions]] = float(value)
                keep_active[positions] = False
                continue

            feature_index = int(node["feature_index"])
            if feature_index < 0 or feature_index >= features.shape[1]:
                raise ValueError(f"Forest node has invalid feature index {feature_index}")
            selected_rows = active_rows[positions]
            go_left = features[selected_rows, feature_index] <= float(node["threshold"])
            next_node_ids[positions] = np.where(go_left, left, right)
        active_rows = active_rows[keep_active]
        node_ids = next_node_ids[keep_active]
    return predictions


def _group_rows(rows: list[dict[str, str]], column: str) -> dict[int, list[dict[str, str]]]:
    groups: dict[int, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[int(row[column])].append(row)
    if not groups:
        raise ValueError(f"Forest CSV has no {column} groups")
    return dict(groups)


def predict_random_forest(features: np.ndarray, rows: list[dict[str, str]]) -> np.ndarray:
    """Average class-1 leaf probabilities across all saved trees."""
    trees = _group_rows(rows, "tree_id")
    scores = np.zeros(features.shape[0], dtype=np.float64)
    for tree_nodes in trees.values():
        scores += _traverse_tree(features, tree_nodes, "probability_1")
    return scores / len(trees)


def predict_gradient_boosted_forest(
    features: np.ndarray,
    rows: list[dict[str, str]],
) -> np.ndarray:
    """Apply residual trees stagewise and return fraud probabilities."""
    stages = _group_rows(rows, "stage_id")
    first_row = next(
        row for row in rows if row.get("initial_logit") and row.get("learning_rate")
    )
    logits = np.full(features.shape[0], float(first_row["initial_logit"]), dtype=np.float64)
    learning_rate = float(first_row["learning_rate"])
    for stage_nodes in stages.values():
        logits += learning_rate * _traverse_tree(features, stage_nodes, "leaf_value")
    return np.exp(-np.logaddexp(0.0, -logits))


def _load_test_data(path: Path, feature_names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    data = pd.read_csv(path)
    if "Class" not in data.columns:
        raise ValueError("Testing CSV must contain a 'Class' label column")
    missing = [name for name in feature_names if name not in data.columns]
    extra = [name for name in data.columns if name not in feature_names and name != "Class"]
    if missing or extra:
        detail = []
        if missing:
            detail.append(f"missing feature(s): {', '.join(missing)}")
        if extra:
            detail.append(f"unexpected feature(s): {', '.join(extra)}")
        raise ValueError("Testing features do not match the forest schema (" + "; ".join(detail) + ")")
    try:
        features = data[feature_names].to_numpy(dtype=np.float64)
        labels = pd.to_numeric(data["Class"], errors="raise").to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("Testing features and labels must be numeric") from exc
    if not len(data):
        raise ValueError("Testing CSV contains no rows")
    if not np.isfinite(features).all():
        raise ValueError("Testing features contain missing or non-finite values")
    if not np.isfinite(labels).all() or not set(np.unique(labels)).issubset({0, 1}):
        raise ValueError("Testing 'Class' labels must contain only 0 and 1")
    return features, labels.astype(np.int8)


def evaluate_model(model_path: Path, testing_path: Path) -> tuple[str, float]:
    """Return model type and accuracy for one serialized forest CSV."""
    model_type, feature_names, rows = read_model(model_path)
    features, labels = _load_test_data(testing_path, feature_names)
    if model_type == "random_forest":
        scores = predict_random_forest(features, rows)
    else:
        scores = predict_gradient_boosted_forest(features, rows)
    predictions = scores > 0.5
    return model_type, float(np.mean(predictions == labels))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("testing_csv", type=Path, help="held-out CSV to evaluate")
    parser.add_argument("--random-forest", type=Path, default=DEFAULT_RF_PATH, help="random-forest CSV")
    parser.add_argument(
        "--gradient-boosted-forest",
        type=Path,
        default=DEFAULT_GB_PATH,
        help="gradient-boosted-forest CSV",
    )
    args = parser.parse_args()
    try:
        for model_path in (args.random_forest, args.gradient_boosted_forest):
            model_type, accuracy = evaluate_model(model_path, args.testing_csv)
            print(f"{model_type} accuracy: {accuracy:.6f}")
    except (OSError, ValueError, KeyError, StopIteration, json.JSONDecodeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
