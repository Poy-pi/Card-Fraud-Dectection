"""Interactive menu for project scripts and required course scenarios.

Run from the repository root with ``.venv/bin/python run_project.py``. The
    script menu launches each standalone program; scenario menus run the
    mathematical examples, implementation comparisons, and E0--E6 workflows.
"""
from __future__ import annotations

import argparse
import csv
from fractions import Fraction
import math
from pathlib import Path
import shlex
import subprocess
import sys
from typing import Sequence
from src.param_config import read_config_section, resolve_project_path

ROOT = Path(__file__).resolve().parent
PROJECT_CONFIG = read_config_section("run_project")
COMPARISON_CONFIG = read_config_section("implementation_comparisons")
TRAIN = resolve_project_path(PROJECT_CONFIG["training_csv"])
TEST = resolve_project_path(PROJECT_CONFIG["testing_csv"])
RAW = resolve_project_path(PROJECT_CONFIG["raw_source"])
SCENARIO_DIR = resolve_project_path(PROJECT_CONFIG["scenario_output_dir"])
K_GRID = PROJECT_CONFIG["knn_grid"]
COMPARE_K = int(COMPARISON_CONFIG["k"])
COMPARE_GROUP_SIZE = int(COMPARISON_CONFIG["group_size"])
COMPARE_ROUNDS = int(COMPARISON_CONFIG["rounds"])
COMPARE_DISTANCE = COMPARISON_CONFIG["mode_distance"]
COMPARE_DISTANCE_P = COMPARISON_CONFIG["p"]
COMPARE_WEIGHTS = COMPARISON_CONFIG["weights"]
COMPARE_SCALE = COMPARISON_CONFIG["scale"]
COMPARE_VALIDATION_FRACTION = COMPARISON_CONFIG["validation_fraction"]
COMPARE_SEED = COMPARISON_CONFIG["seed"]
PCA_COMPONENTS = COMPARISON_CONFIG["components"]
PCA_TRAIN_FRACTION = COMPARISON_CONFIG["train_fraction"]
PCA_VALIDATION_FRACTION = COMPARISON_CONFIG["pca_validation_fraction"]
COMPARE_INPUT = resolve_project_path(COMPARISON_CONFIG["input"])
COMPARE_TEST = resolve_project_path(COMPARISON_CONFIG["test"])
COMPARE_RAW = resolve_project_path(COMPARISON_CONFIG["raw_source"])

SCRIPTS: list[tuple[str, str, tuple[str, ...]]] = [
    ("PCA NumPy walkthrough", "src/PCA_numpy.py", ()),
    ("SVD walkthrough", "src/SVD.py", ()),
    ("Library KNN", "KNN/KNN.py", ()),
    ("NumPy KNN", "KNN/KNN_numpy.py", ()),
    ("Library Decision Tree", "Decision_tree/Decision_tree.py", ()),
    ("NumPy Decision Tree stump", "Decision_tree/decision_tree_numpy.py", ()),
    ("Lowercase Decision Tree alias", "Decision_tree/decision_tree.py", ()),
    ("Random Forest", "Decision_tree/Random_forest/Random_forest.py", ()),
    ("Optional Gradient Boosted Tree", "Decision_tree/Gradient_boosted_forest/Gradient_boosted_tree.py", ()),
    ("Graph results", "src/graph_results.py", ()),
]


def build_report() -> int:
    """Build the combined PDF from report.docx and available model JSONs."""
    return launch("src/build_report.py")


def launch(script: str, arguments: Sequence[str] = ()) -> int:
    """Run one script with the active Python interpreter from the repo root."""
    path = ROOT / script
    if not path.is_file():
        print(f"Cannot run {script}: file not found.")
        return 127
    print(f"\n$ {Path(sys.executable).name} {script} {' '.join(map(shlex.quote, arguments))}".rstrip(), flush=True)
    try:
        result = subprocess.run([sys.executable, str(path), *arguments], cwd=ROOT, check=False)
    except KeyboardInterrupt:
        print("\nRun interrupted.")
        return 130
    if result.returncode:
        print(f"Script exited with status {result.returncode}.")
    return result.returncode


def optional_arguments() -> list[str]:
    """Read additional script arguments without invoking a shell."""
    raw = input("Additional arguments (blank for defaults): ").strip()
    try:
        return shlex.split(raw)
    except ValueError as exc:
        print(f"Could not parse arguments: {exc}")
        return []


def menu(title: str, choices: Sequence[str]) -> int | None:
    print(f"\n{title}")
    for number, choice in enumerate(choices, 1):
        print(f"  {number}. {choice}")
    print("  0. Back")
    value = input("Select: ").strip()
    if value in {"0", "q", "Q"}:
        return None
    try:
        index = int(value) - 1
    except ValueError:
        print("Enter a listed number.")
        return -1
    if not 0 <= index < len(choices):
        print("Enter a listed number.")
        return -1
    return index


def run_script_menu() -> None:
    while True:
        selected = menu("Standalone scripts", [entry[0] for entry in SCRIPTS])
        if selected is None:
            return
        if selected < 0:
            continue
        _, script, defaults = SCRIPTS[selected]
        extra = optional_arguments()
        launch(script, [*defaults, *extra])


def exact_system_and_eigenproblem() -> None:
    """Show the fixed exact problem and its floating-point counterpart."""
    augmented = [[Fraction(2), Fraction(1), Fraction(5)],
                 [Fraction(1), Fraction(3), Fraction(5)]]
    pivot = augmented[0][0]
    augmented[0] = [value / pivot for value in augmented[0]]
    factor = augmented[1][0]
    augmented[1] = [b - factor * a for a, b in zip(augmented[0], augmented[1])]
    w2 = augmented[1][2] / augmented[1][1]
    w1 = augmented[0][2] - augmented[0][1] * w2
    verified = 2 * w1 + w2 == 5 and w1 + 3 * w2 == 5
    print("Exact linear system: 2w1 + w2 = 5; w1 + 3w2 = 5")
    print(f"Fraction elimination gives (w1, w2) = ({w1}, {w2}).")
    print(f"Exact substitution check: {'passed' if verified else 'failed'}.")

    import numpy as np

    matrix = np.array([[2.0, 1.0], [1.0, 3.0]])
    rhs = np.array([5.0, 5.0])
    floating_solution = np.linalg.solve(matrix, rhs)
    fixed_covariance = np.array([[2.0, 1.0], [1.0, 2.0]])
    eigenvalues, eigenvectors = np.linalg.eigh(fixed_covariance)
    print(f"NumPy solution: {floating_solution.tolist()}; residual norm: {np.linalg.norm(matrix @ floating_solution - rhs):.3g}")
    print("Fixed symmetric matrix [[2,1],[1,2]] has exact eigenvalues 1 and 3.")
    print(f"NumPy eigenvalues ascending: {eigenvalues.tolist()}")
    print(f"NumPy eigenvectors (columns):\n{eigenvectors}")
    print("Exact normalized directions are (1,-1)/sqrt(2) for 1 and (1,1)/sqrt(2) for 3.")


def fitted_pca_scenario() -> None:
    print("This runs the project's sample-fitted PCA comparison and shared held-out reconstruction exercise.")
    launch("src/PCA_numpy.py")


def gini(labels: Sequence[int]) -> float:
    if not labels:
        return 0.0
    p = sum(labels) / len(labels)
    return 2 * p * (1 - p)


def evaluate_toy_fraud(points: list[tuple[float, float, int]], title: str) -> None:
    query = (2.0, 2.0)
    ranked = sorted(
        ((math.dist(query, (x1, x2)), index, label) for index, (x1, x2, label) in enumerate(points)),
        key=lambda item: (item[0], item[1]),
    )
    print(f"\n{title}: query {query}; ties use distance then original row order.")
    print("Distances by row:", [round(math.dist(query, point[:2]), 6) for point in points])
    for k in (1, 3, 5):
        neighbors = ranked[:k]
        fraud_score = sum(row[2] for row in neighbors) / k
        print(f"K={k}: neighbor rows={[row[1] + 1 for row in neighbors]}, score={fraud_score:.4f}, prediction={int(fraud_score >= 0.5)}")

    parent = gini([point[2] for point in points])
    print(f"Parent Gini: {parent:.4f}")
    gains: list[tuple[float, str, float]] = []
    for feature, name in ((0, "x1"), (1, "x2")):
        for threshold in (0.5, 2.0, 3.5):
            left = [point[2] for point in points if point[feature] <= threshold]
            right = [point[2] for point in points if point[feature] > threshold]
            if not left or not right:
                print(f"{name} <= {threshold:g}: infeasible (empty child)")
                continue
            weighted = len(left) / len(points) * gini(left) + len(right) / len(points) * gini(right)
            print(f"{name} <= {threshold:g}: weighted Gini={weighted:.4f}, gain={parent - weighted:.4f}")
            gains.append((parent - weighted, name, threshold))
    if gains:
        best_gain = max(gain for gain, _, _ in gains)
        best_splits = [(name, threshold) for gain, name, threshold in gains
                       if math.isclose(gain, best_gain, rel_tol=0.0, abs_tol=1e-12)]
        rendered = ", ".join(f"{name} <= {threshold:g}" for name, threshold in best_splits)
        print(f"Best feasible listed split(s): {rendered}; gain={best_gain:.4f}.")


def synthetic_fraud_scenario() -> None:
    """Run the required five-point KNN/stump exercise and its perturbation."""
    points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (3, 3, 1), (4, 3, 1)]
    evaluate_toy_fraud(points, "Specified five-point example")
    evaluate_toy_fraud([*points, (3.2, 3.0, 0)], "After adding a legitimate point near the fraud cluster")


def forest_small_example() -> None:
    """Illustrate a small bootstrap draw, omission probability, and score averaging."""
    import numpy as np

    row_count = 5
    rng = np.random.default_rng(42)
    sample = rng.integers(0, row_count, size=row_count)
    omitted = sorted(set(range(row_count)) - set(sample.tolist()))
    omission_probability = (1 - 1 / row_count) ** row_count
    tree_scores = np.array([[0.10, 0.80], [0.30, 0.60], [0.20, 0.90]])
    print(f"Bootstrap draw from rows 0..{row_count - 1}: {sample.tolist()}")
    print(f"Omitted rows in this draw: {omitted}; theoretical omission probability per row: {omission_probability:.4f}")
    print(f"Three illustrative trees' fraud scores: {tree_scores.tolist()}")
    print(f"Averaged forest scores: {tree_scores.mean(axis=0).tolist()}")


def math_scenario_menu() -> None:
    actions = [
        ("Fixed exact system/eigenproblem and fitted-sample PCA (instruction §7.3)",
         lambda: (exact_system_and_eigenproblem(), fitted_pca_scenario())),
        ("Five-point fraud KNN/stump and perturbation (instruction §7.4)", synthetic_fraud_scenario),
        ("Small bootstrap and score averaging illustration (instruction §6.2)", forest_small_example),
        ("Compare NumPy and library KNN scores", lambda: launch(
            "src/implementation_comparisons.py", ["--mode", "knn", "--input", str(COMPARE_INPUT),
                "--test", str(COMPARE_TEST), "-k", str(COMPARE_K), "--group-size", str(COMPARE_GROUP_SIZE),
                "--rounds", str(COMPARE_ROUNDS), "--mode-distance", COMPARE_DISTANCE,
                "--p", COMPARE_DISTANCE_P, "--weights", COMPARE_WEIGHTS, "--scale", COMPARE_SCALE,
                "--validation-fraction", COMPARE_VALIDATION_FRACTION, "--seed", COMPARE_SEED,
                "--output-dir", str(SCENARIO_DIR / "knn_implementation_comparison")])),
        ("Compare NumPy stump with library depth-one tree", lambda: launch(
            "src/implementation_comparisons.py", ["--mode", "stump", "--seed", COMPARE_SEED,
                "--output-dir", str(SCENARIO_DIR / "stump_implementation_comparison")])),
        ("Fit PCA on raw transactions using training rows only", lambda: launch(
            "src/implementation_comparisons.py", ["--mode", "pca", "--raw-source", str(COMPARE_RAW),
                "--components", PCA_COMPONENTS, "--train-fraction", PCA_TRAIN_FRACTION,
                "--pca-validation-fraction", PCA_VALIDATION_FRACTION, "--scale", COMPARE_SCALE,
                "--seed", COMPARE_SEED, "--output-dir", str(SCENARIO_DIR / "train_only_pca")])),
    ]
    while True:
        selected = menu("Mathematical and implementation comparison scenarios", [item[0] for item in actions])
        if selected is None:
            return
        if selected >= 0:
            actions[selected][1]()


def make_raw_split() -> tuple[Path, Path]:
    """Recover raw feature rows using the prepared split's source_row IDs."""
    if not RAW.is_file() or not TRAIN.is_file() or not TEST.is_file():
        raise FileNotFoundError("raw source and prepared training/testing CSVs are required for raw-feature scenarios")
    split_dir = SCENARIO_DIR / "raw_features"
    split_dir.mkdir(parents=True, exist_ok=True)
    outputs = (split_dir / "training.csv", split_dir / "testing.csv")
    source_ids: list[set[int]] = []
    for split_path in (TRAIN, TEST):
        with split_path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames or "source_row" not in reader.fieldnames:
                raise ValueError(f"{split_path} must contain source_row for matching raw transactions")
            source_ids.append({int(row["source_row"]) for row in reader})
    found = [0, 0]
    with RAW.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames or "Class" not in reader.fieldnames:
            raise ValueError(f"{RAW} must contain the Class label")
        fields = list(reader.fieldnames)
        for output in outputs:
            output.parent.mkdir(parents=True, exist_ok=True)
        with outputs[0].open("w", newline="", encoding="utf-8") as train_stream, \
             outputs[1].open("w", newline="", encoding="utf-8") as test_stream:
            writers = [csv.DictWriter(train_stream, fieldnames=fields), csv.DictWriter(test_stream, fieldnames=fields)]
            for writer in writers:
                writer.writeheader()
            for row_id, row in enumerate(reader):
                for index, ids in enumerate(source_ids):
                    if row_id in ids:
                        writers[index].writerow(row)
                        found[index] += 1
    if found != [len(ids) for ids in source_ids]:
        raise ValueError(f"could not match every source_row to {RAW}; matched {found}")
    print(f"Raw-feature split written to {outputs[0]} and {outputs[1]} ({found[0]} train, {found[1]} test rows).")
    return outputs


def e0_baseline() -> None:
    if not TEST.is_file():
        print(f"Missing held-out data: {TEST}")
        return
    with TEST.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or "Class" not in reader.fieldnames:
            print("Testing CSV has no Class column.")
            return
        labels = [int(float(row["Class"])) for row in reader]
    tp = 0
    fp = 0
    tn = sum(label == 0 for label in labels)
    fn = sum(label == 1 for label in labels)
    total = len(labels)
    print(f"E0 always-legitimate baseline on testing.csv: n={total}, fraud prevalence={sum(labels) / total:.6%}")
    print(f"TP={tp}, FP={fp}, TN={tn}, FN={fn}; accuracy={tn / total:.6%}, precision=0, recall=0, F1=0, FPR=0")


def run_pair(title: str, script: str, input_path: Path, test_path: Path, output_dir: Path,
             flags: Sequence[str] = ()) -> None:
    print(f"\n{title}")
    launch(script, ["--input", str(input_path), "--test", str(test_path), *flags, "--output-dir", str(output_dir)])


def experiment_scenario(name: str) -> None:
    """Run one recommended E0--E6 comparison using matched prepared splits."""
    try:
        if name == "E0":
            e0_baseline()
            return
        if name in {"E1", "E3", "E4"}:
            raw_train, raw_test = make_raw_split()
            if name == "E1":
                for title, script, folder in (
                    ("Library KNN on scaled raw features", "KNN/KNN.py", "E1_knn_library"),
                    ("NumPy KNN on scaled raw features", "KNN/KNN_numpy.py", "E1_knn_numpy"),
                ):
                    run_pair(title, script, raw_train, raw_test, SCENARIO_DIR / folder,
                             ("--k-grid", K_GRID))
            elif name == "E3":
                launch("Decision_tree/Decision_tree.py", ["--input", str(raw_train), "--test", str(raw_test),
                    "--select-depth", "--output-dir", str(SCENARIO_DIR / "E3_decision_tree")])
            else:
                launch("Decision_tree/Random_forest/Random_forest.py", ["--input", str(raw_train), "--test", str(raw_test),
                    "--current", str(SCENARIO_DIR / "E4_current.csv"), "--forest-dir", str(SCENARIO_DIR / "E4_random_forest")])
            return
        if name == "E2":
            if not TRAIN.is_file() or not TEST.is_file():
                raise FileNotFoundError("prepared PCA training/testing CSVs are required")
            for title, script, folder in (
                ("Library KNN on prepared PCA features", "KNN/KNN.py", "E2_knn_library"),
                ("NumPy KNN on prepared PCA features", "KNN/KNN_numpy.py", "E2_knn_numpy"),
            ):
                run_pair(title, script, TRAIN, TEST, SCENARIO_DIR / folder,
                         ("--k-grid", K_GRID))
            return
        if name == "E5":
            launch("Decision_tree/Decision_tree.py", ["--input", str(TRAIN), "--test", str(TEST),
                "--select-depth", "--output-dir", str(SCENARIO_DIR / "E5_pca_decision_tree")])
            launch("Decision_tree/Random_forest/Random_forest.py", ["--input", str(TRAIN), "--test", str(TEST),
                "--current", str(SCENARIO_DIR / "E5_current.csv"), "--forest-dir", str(SCENARIO_DIR / "E5_pca_random_forest")])
            return
        if name == "E6":
            launch("Decision_tree/Gradient_boosted_forest/Gradient_boosted_tree.py", ["--input", str(TRAIN),
                "--test", str(TEST), "--gradient-data", str(SCENARIO_DIR / "E6_gradient_training.csv"),
                "--forest-dir", str(SCENARIO_DIR / "E6_gradient_boosted_forest")])
            return
    except (OSError, ValueError) as exc:
        print(f"Scenario could not start: {exc}")


def experiment_menu() -> None:
    descriptions = [
        "E0 — always-legitimate baseline",
        "E1 — scaled raw features + KNN (library and NumPy)",
        "E2 — prepared PCA features + KNN (library and NumPy)",
        "E3 — decision tree on raw features",
        "E4 — random forest on raw features",
        "E5 — decision tree and random forest on prepared PCA features",
        "E6 — optional gradient boosting on prepared PCA features",
    ]
    while True:
        selected = menu("Recommended experiment scenarios", descriptions)
        if selected is None:
            return
        if selected >= 0:
            experiment_scenario(f"E{selected}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="store_true",
                        help="build report.pdf from report.docx and available model results, then exit")
    parser.add_argument("--scenario", choices=tuple(f"E{i}" for i in range(7)),
                        help="run one configured E0-E6 experiment scenario and exit")
    args = parser.parse_args()
    if args.report and args.scenario:
        parser.error("--report and --scenario cannot be used together")
    if args.report:
        raise SystemExit(build_report())
    if args.scenario:
        experiment_scenario(args.scenario)
        return
    while True:
        selected = menu("Credit Card Fraud Detection", [
            "Run one standalone script",
            "Run a required mathematical scenario",
            "Run one experiment scenario (E0-E6)",
            "Generate graphs from existing score files",
            "Build report.pdf from report.docx and available script results",
        ])
        if selected is None:
            return
        if selected == 0:
            run_script_menu()
        elif selected == 1:
            math_scenario_menu()
        elif selected == 2:
            experiment_menu()
        elif selected == 3:
            launch("src/graph_results.py")
        elif selected == 4:
            build_report()


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print("\nExiting project menu.")
