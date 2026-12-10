"""Standardize, denoise with truncated SVD, and reduce with PCA."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


# Maximum relative squared Frobenius reconstruction loss for the SVD stage.
loss = 0.05

# Fraction of variance to retain in the PCA stage.
prcis = 0.95

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "archive" / "creditcard.csv"
RAW_PATH = PROJECT_ROOT / "archive" / "raw.csv"
TRAINING_PATH = PROJECT_ROOT / "archive" / "training.csv"
TESTING_PATH = PROJECT_ROOT / "archive" / "testing.csv"


def _validate_settings() -> None:
    for name, value in (("loss", loss), ("prcis", prcis)):
        if not isinstance(value, (int, float)) or not 0 < value < 1:
            raise ValueError(f"{name} must be a number greater than 0 and less than 1")


def _load_dataset(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    data = pd.read_csv(path)
    required = {"Time", "Class"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Dataset is missing required column(s): {', '.join(sorted(missing))}")

    if data.empty:
        raise ValueError("Dataset contains no rows")

    try:
        data = data.sort_values("Time", kind="mergesort").reset_index(drop=True)
        features = data.drop(columns="Class").apply(pd.to_numeric, errors="raise")
        labels = pd.to_numeric(data["Class"], errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError("Time, features, and Class must contain numeric values") from exc

    if not np.isfinite(features.to_numpy(dtype=np.float64)).all():
        raise ValueError("Feature columns contain missing or non-finite values")
    if not np.isfinite(labels.to_numpy(dtype=np.float64)).all():
        raise ValueError("Class contains missing or non-finite values")
    if not set(labels.unique()).issubset({0, 1}):
        raise ValueError("Class must contain only the binary labels 0 and 1")

    data = features
    data["Class"] = labels.to_numpy()
    return data


def _svd_rank(singular_values: np.ndarray, maximum_loss: float) -> int:
    squared = np.square(singular_values)
    total = squared.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Training features have no finite variance for SVD")

    retained_fraction = np.cumsum(squared) / total
    rank = int(np.searchsorted(retained_fraction, 1.0 - maximum_loss) + 1)
    return min(rank, len(singular_values))


def preprocess(
    dataset_path: Path = DATASET_PATH,
    raw_path: Path = RAW_PATH,
    training_path: Path = TRAINING_PATH,
    testing_path: Path = TESTING_PATH,
) -> tuple[int, int, int, float, float]:
    """Create chronological, transformed training and testing CSVs.

    Returns training/testing row counts, component count, actual SVD loss, and
    actual PCA explained-variance fraction.
    """
    _validate_settings()
    dataset_path = Path(dataset_path).resolve()
    raw_path = Path(raw_path)
    training_path = Path(training_path)
    testing_path = Path(testing_path)
    output_paths = (raw_path, training_path, testing_path)
    resolved_outputs = [path.resolve() for path in output_paths]
    if len(set(resolved_outputs)) != len(resolved_outputs):
        raise ValueError("Raw, training, and testing output paths must be distinct")
    for output_path in resolved_outputs:
        if output_path == dataset_path:
            raise ValueError("Output paths must not overwrite the source dataset")

    data = _load_dataset(dataset_path)

    # Save the cleaned and chronologically ordered source data as a separate
    # staging file before splitting; never write to creditcard.csv.
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(raw_path, index=False)

    split_index = int(len(data) * 0.70)
    if split_index < 2 or split_index >= len(data):
        raise ValueError("Dataset needs enough rows to create non-empty 70/30 splits")

    feature_columns = [column for column in data.columns if column != "Class"]
    train_features = data.iloc[:split_index][feature_columns].to_numpy(dtype=np.float64)
    test_features = data.iloc[split_index:][feature_columns].to_numpy(dtype=np.float64)
    train_labels = data.iloc[:split_index]["Class"].to_numpy()
    test_labels = data.iloc[split_index:]["Class"].to_numpy()

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_features)
    test_scaled = scaler.transform(test_features)

    # The SVD supplies the right singular vectors used for projection. Its
    # left vectors are not needed after the decomposition is complete.
    left_vectors, singular_values, right_vectors = np.linalg.svd(
        train_scaled, full_matrices=False
    )
    del left_vectors
    rank = _svd_rank(singular_values, float(loss))
    squared_singular_values = np.square(singular_values)
    actual_loss = float(
        squared_singular_values[rank:].sum() / squared_singular_values.sum()
    )
    svd_basis = right_vectors[:rank]
    train_denoised = train_scaled @ svd_basis.T
    test_denoised = test_scaled @ svd_basis.T

    pca = PCA(n_components=float(prcis), svd_solver="full")
    train_reduced = pca.fit_transform(train_denoised)
    test_reduced = pca.transform(test_denoised)
    actual_precision = float(pca.explained_variance_ratio_.sum())
    component_names = [f"PC{i + 1}" for i in range(train_reduced.shape[1])]

    training = pd.DataFrame(train_reduced, columns=component_names)
    training["Class"] = train_labels
    testing = pd.DataFrame(test_reduced, columns=component_names)
    testing["Class"] = test_labels

    training_path.parent.mkdir(parents=True, exist_ok=True)
    testing_path.parent.mkdir(parents=True, exist_ok=True)
    training.to_csv(training_path, index=False)
    testing.to_csv(testing_path, index=False)

    return (
        len(training),
        len(testing),
        len(component_names),
        actual_loss,
        actual_precision,
    )


def main() -> None:
    training_rows, testing_rows, component_count, actual_loss, actual_precision = preprocess()
    print(f"Training rows: {training_rows}")
    print(f"Testing rows: {testing_rows}")
    print(f"PCA components: {component_count}")
    print(f"Actual SVD relative squared Frobenius loss: {actual_loss:.6f}")
    print(f"Actual PCA explained variance retained: {actual_precision:.6f}")
    print(f"Raw data output: {RAW_PATH}")
    print(f"Training output: {TRAINING_PATH}")
    print(f"Testing output: {TESTING_PATH}")


if __name__ == "__main__":
    main()
