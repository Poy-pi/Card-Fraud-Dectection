"""Evaluate the saved decision tree on ``archive/testing.csv``.

Run after ``decision_tree.py`` from any working directory::

    python Decision_tree/decision_tree_test.py
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TESTING_PATH = PROJECT_ROOT / "archive" / "testing.csv"
TREE_PATH = Path(__file__).resolve().parent / "standalone_tree.csv"


def load_tree(path: Path = TREE_PATH) -> tuple[list[dict[str, str]], list[str]]:
    """Load the exported node table and its input schema."""
    with Path(path).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        nodes = list(reader)
    if not nodes:
        raise ValueError(f"Tree CSV contains no nodes: {path}")
    schema_text = next(
        (node["feature_names_json"] for node in nodes if node.get("feature_names_json")),
        None,
    )
    if schema_text is None:
        raise ValueError("Tree CSV is missing its feature schema")
    feature_names = json.loads(schema_text)
    if not isinstance(feature_names, list) or not feature_names:
        raise ValueError("Tree CSV has an invalid feature schema")
    return nodes, feature_names


def predict(features: np.ndarray, nodes: list[dict[str, str]]) -> np.ndarray:
    """Apply the saved tree to a feature matrix, returning labels 0 or 1."""
    node_by_id = {int(node["node_id"]): node for node in nodes}
    predictions = np.empty(features.shape[0], dtype=np.int8)
    for row_index, row in enumerate(features):
        node_id = 0
        visited = 0
        while True:
            if node_id not in node_by_id:
                raise ValueError(f"Tree refers to missing node {node_id}")
            node = node_by_id[node_id]
            left_child = int(node["left_child"])
            right_child = int(node["right_child"])
            if left_child == right_child == -1:
                predictions[row_index] = int(node["predicted_class"])
                break

            feature_index = int(node["feature_index"])
            if feature_index < 0 or feature_index >= features.shape[1]:
                raise ValueError(f"Tree has invalid feature index {feature_index}")
            node_id = (
                left_child
                if row[feature_index] <= float(node["threshold"])
                else right_child
            )
            visited += 1
            if visited > len(nodes):
                raise ValueError("Tree contains a cycle")
    return predictions


def evaluate(
    tree_path: Path = TREE_PATH,
    testing_path: Path = TESTING_PATH,
) -> float:
    """Return accuracy of the exported tree on the held-out testing CSV."""
    nodes, feature_names = load_tree(tree_path)
    data = pd.read_csv(testing_path)
    if "Class" not in data.columns:
        raise ValueError("Testing data must contain a 'Class' label column")
    missing = [name for name in feature_names if name not in data.columns]
    extra = [name for name in data.columns if name not in feature_names and name != "Class"]
    if missing or extra:
        details = []
        if missing:
            details.append(f"missing feature(s): {', '.join(missing)}")
        if extra:
            details.append(f"unexpected feature(s): {', '.join(extra)}")
        raise ValueError("Testing feature schema does not match saved tree (" + "; ".join(details) + ")")

    try:
        features = data[feature_names].to_numpy(dtype=np.float64)
        raw_labels = pd.to_numeric(data["Class"], errors="raise").to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("Testing features and labels must be numeric") from exc
    if not len(data):
        raise ValueError("Testing data contains no rows")
    if not np.isfinite(features).all():
        raise ValueError("Testing features contain missing or non-finite values")
    if not np.isfinite(raw_labels).all() or not set(np.unique(raw_labels)).issubset({0, 1}):
        raise ValueError("Testing 'Class' labels must be binary values 0 and 1")

    labels = raw_labels.astype(np.int8)
    predictions = predict(features, nodes)
    return float(np.mean(predictions == labels))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree", type=Path, default=TREE_PATH, help="saved tree CSV path")
    parser.add_argument("--testing", type=Path, default=TESTING_PATH, help="testing CSV path")
    args = parser.parse_args()
    accuracy = evaluate(args.tree, args.testing)
    print(f"Accuracy: {accuracy:.6f}")


if __name__ == "__main__":
    main()
