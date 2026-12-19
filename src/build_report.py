"""Combine the project Word report and available script results into report.pdf."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from pypdf import PdfReader, PdfWriter

from param_config import ROOT, apply_config_defaults, read_config_section, resolve_project_path

PAGE_WIDTH = 8.5
PAGE_HEIGHT = 11.0
LEFT = 0.075
RIGHT = 0.925
TOP = 0.94
BOTTOM = 0.075


def model_reports() -> list[tuple[str, Path]]:
    """Return the configured latest-result report paths in presentation order."""
    mapping = (
        ("Library KNN", "knn_library", "output_dir", "knn_report.json"),
        ("NumPy KNN", "knn_numpy", "output_dir", "knn_report.json"),
        ("Decision Tree", "decision_tree", "output_dir", "report.json"),
        ("Random Forest", "random_forest", "forest_dir", "random_forest_report.json"),
        ("Gradient Boosted Tree", "gradient_boosted_tree", "forest_dir", "gradient_boosted_forest_report.json"),
    )
    reports = []
    for label, section, key, filename in mapping:
        settings = read_config_section(section)
        reports.append((label, resolve_project_path(settings[key]) / filename))
    return reports


def normalized_metrics(report: dict, label: str) -> dict:
    if label == "Random Forest":
        metrics = report.get("ensemble_test_metrics", {})
        threshold = report.get("validation_selection", {}).get("threshold")
    elif label == "Gradient Boosted Tree":
        test = report.get("test", {})
        metrics = test.get("metrics", {})
        threshold = test.get("threshold_from_validation")
    else:
        metrics = report.get("test_metrics", {}) or {}
        threshold = report.get("threshold_from_validation",
                               report.get("parameters", {}).get("selected_threshold"))
    return {**metrics, "threshold_from_validation": threshold}


def metrics_rows() -> tuple[list[list[str]], list[list[str]], list[tuple[str, str]]]:
    """Load available current reports and return a comparison table and detail list."""
    ranking_rows = [["Model", "Average precision", "ROC-AUC", "TP / FP / TN / FN"]]
    threshold_rows = [["Model", "Precision", "Recall", "F1", "FPR", "Validation threshold"]]
    details: list[tuple[str, str]] = []
    available = 0
    for label, path in model_reports():
        if not path.is_file():
            details.append((label, f"No result JSON found at {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}."))
            continue
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            details.append((label, f"Could not read {path}: {exc}"))
            continue
        metrics = normalized_metrics(report, label)
        available += 1

        def value(key: str) -> str:
            item = metrics.get(key)
            if item is None:
                return "—"
            if isinstance(item, (float, int)):
                return f"{item:.4f}"
            return str(item)

        confusion = " / ".join(str(metrics.get(key, "—")) for key in ("TP", "FP", "TN", "FN"))
        ranking_rows.append([label, value("average_precision"), value("roc_auc"), confusion])
        threshold_rows.append([label, value("precision"), value("recall"), value("f1"),
                               value("fpr"), value("threshold_from_validation")])
        params = {key: value for key, value in report.get("parameters", {}).items()
                  if key not in {"feature_names", "input_matrix_shape"}}
        details.append((label, f"Source: {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}. "
                        f"Rows: {report.get('test_rows', report.get('parameters', {}).get('test_rows', 'recorded in source JSON'))}. "
                        f"Settings: {', '.join(f'{key}={val}' for key, val in params.items()) or 'see source JSON'}. "
                        f"Fit time: {report.get('fit_seconds', 'not recorded')} s; "
                        f"inference time: {report.get('inference_seconds', report.get('test_inference_seconds', 'not recorded'))} s."))
    if available == 0:
        details.append(("Result availability", "No configured model result JSON files were available when this PDF was built."))
    return ranking_rows, threshold_rows, details


class PdfDocument:
    def __init__(self, pdf: PdfPages, page_offset: int = 0):
        self.pdf = pdf
        self.fig = None
        self.y = TOP
        self.page_number = page_offset
        self._start_page()

    def _start_page(self) -> None:
        self.page_number += 1
        self.fig = plt.figure(figsize=(PAGE_WIDTH, PAGE_HEIGHT))
        self.y = TOP

    def _save_page(self) -> None:
        self.fig.text(LEFT, 0.045, "Credit Card Fraud Detection Project Report", fontsize=7, color="#5b6470")
        self.fig.text(RIGHT, 0.045, f"Page {self.page_number}", fontsize=7, color="#5b6470", ha="right")
        self.pdf.savefig(self.fig)
        plt.close(self.fig)

    def new_page(self) -> None:
        self._save_page()
        self._start_page()

    def ensure(self, height: float) -> None:
        if self.y - height < BOTTOM:
            self.new_page()

    def heading(self, text: str, level: int = 1) -> None:
        size = {1: 15, 2: 11.5, 3: 10}.get(level, 10)
        height = 0.040 if level == 1 else 0.030
        self.ensure(height + 0.012)
        self.y -= 0.008
        self.fig.text(LEFT, self.y, text, fontsize=size, weight="bold", color="#17365d", va="top")
        self.y -= height

    def paragraph(self, text: str, style: str = "Normal") -> None:
        if not text.strip():
            self.y -= 0.008
            return
        heading_styles = {"Title": (20, 0.024), "Subtitle": (13, 0.018)}
        size, extra = heading_styles.get(style, (8.4, 0.0))
        line_height = size / 72 / PAGE_HEIGHT * 1.35
        char_width = max(48, int((RIGHT - LEFT) * PAGE_WIDTH * 72 / (size * 0.53)))
        lines = []
        for source_line in text.splitlines() or [text]:
            lines.extend(textwrap.wrap(source_line, width=char_width, break_long_words=True,
                                       break_on_hyphens=False) or [""])
        required = line_height * len(lines) + extra + 0.005
        self.ensure(min(required, TOP - BOTTOM))
        if style == "Title":
            self.fig.text((LEFT + RIGHT) / 2, self.y, "\n".join(lines), fontsize=size,
                          weight="bold", color="#17365d", ha="center", va="top", linespacing=1.1)
        elif style == "Subtitle":
            self.fig.text((LEFT + RIGHT) / 2, self.y, "\n".join(lines), fontsize=size,
                          color="#3b536d", ha="center", va="top", linespacing=1.1)
        else:
            is_heading = style.startswith("Heading")
            self.fig.text(LEFT, self.y, "\n".join(lines), fontsize=size,
                          weight="bold" if is_heading else "normal",
                          color="#17365d" if is_heading else "#20252b", va="top", linespacing=1.2)
        self.y -= line_height * len(lines) + extra + 0.005

    def table(self, rows: list[list[str]]) -> None:
        if not rows:
            return
        columns = max(len(row) for row in rows)
        widths = [(RIGHT - LEFT) / columns] * columns
        font_size = 6.4 if columns >= 7 else (7.0 if columns >= 5 else 7.7)
        chars_per_col = max(8, int((RIGHT - LEFT) * PAGE_WIDTH * 72 / (font_size * 0.52 * columns)))
        prepared = [[textwrap.wrap(str(cell), width=chars_per_col, break_long_words=True,
                                   break_on_hyphens=False) or [""] for cell in row] for row in rows]
        index = 0
        while index < len(prepared):
            row = prepared[index]
            line_count = max(len(cell) for cell in row)
            row_height = max(0.025, line_count * (font_size / 72 / PAGE_HEIGHT * 1.25) + 0.009)
            if self.y - row_height < BOTTOM:
                self.new_page()
                if index > 0 and rows[0] and row is not prepared[0]:
                    self._draw_table_row(prepared[0], widths, chars_per_col, font_size, header=True)
                    self.y -= max(0.025, max(len(cell) for cell in prepared[0]) *
                                  (font_size / 72 / PAGE_HEIGHT * 1.25) + 0.009)
                continue
            self._draw_table_row(row, widths, chars_per_col, font_size, header=index == 0)
            self.y -= row_height
            index += 1
        self.y -= 0.012

    def _draw_table_row(self, row, widths, chars_per_col, font_size, header=False) -> None:
        line_count = max(len(cell) for cell in row)
        row_height = max(0.025, line_count * (font_size / 72 / PAGE_HEIGHT * 1.25) + 0.009)
        x = LEFT
        for column, width in enumerate(widths):
            self.fig.add_artist(Rectangle((x, self.y - row_height), width, row_height,
                transform=self.fig.transFigure, facecolor="#d9e5f2" if header else "#ffffff",
                edgecolor="#8393a5", linewidth=0.45))
            text = "\n".join(row[column] if column < len(row) else [""])
            self.fig.text(x + 0.004, self.y - 0.004, text, fontsize=font_size,
                weight="bold" if header else "normal", color="#17212b", va="top", linespacing=1.15)
            x += width

    def finish(self) -> None:
        self._save_page()


def append_results(writer: PdfDocument) -> None:
    writer.heading("Current Script Results", 1)
    writer.paragraph("This section is assembled from the latest result JSON files available at build time. "
        "The source narrative and tables above come from report.docx. Missing result files are identified below; "
        "this command does not rerun model training.")
    writer.paragraph(f"PDF generated: {datetime.now().astimezone().isoformat(timespec='seconds')}")
    ranking_rows, threshold_rows, details = metrics_rows()
    writer.heading("Ranking and confusion counts", 2)
    writer.table(ranking_rows)
    writer.paragraph("Confusion counts are ordered TP / FP / TN / FN. Average precision is the ranking metric.")
    writer.heading("Metrics at the validation-selected cutoff", 2)
    writer.table(threshold_rows)
    writer.paragraph("Thresholded values use the cutoff selected from validation when that information is recorded.")
    writer.heading("Run artifact details", 2)
    for label, detail in details:
        writer.ensure(0.13)
        writer.paragraph(label, "Heading 3")
        writer.paragraph(detail)
    writer.paragraph("Configured report locations are resolved from param.config. Each model JSON remains the "
        "authoritative detailed record, including the full parameters and metrics.")
    append_comparison_results(writer)


def append_comparison_results(writer: PdfDocument) -> None:
    """Summarize available NumPy/library comparison and train-only PCA artifacts."""
    roots = (ROOT / "figures" / "comparisons", ROOT / "figures" / "scenarios")
    report_paths = sorted({path for directory in roots if directory.exists()
                           for path in directory.rglob("*.json")
                           if path.name in {"knn_implementation_comparison.json",
                               "stump_implementation_comparison.json",
                               "pca_preprocessing_report.json"}})
    writer.heading("Implementation Comparison Results", 2)
    if not report_paths:
        writer.paragraph("No implementation comparison JSON files were available at build time.")
        return
    for path in report_paths:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            writer.paragraph(f"Could not read {path.relative_to(ROOT)}: {exc}")
            continue
        writer.ensure(0.13)
        writer.paragraph(path.stem.replace("_", " ").title(), "Heading 3")
        writer.paragraph(f"Artifact: {path.relative_to(ROOT)}")
        if path.name == "knn_implementation_comparison.json":
            settings = data.get("settings", {})
            validation = data.get("validation", {})
            test = data.get("test", {})
            writer.paragraph(
                f"Matched settings: K={settings.get('k')}, group size={settings.get('group_size')}, "
                f"rounds={settings.get('rounds')}, distance={settings.get('mode')}, "
                f"weights={settings.get('weights')}, scaling={settings.get('scaling')}. "
                f"Validation AP: NumPy={validation.get('numpy_average_precision')}, "
                f"library={validation.get('library_average_precision')}. "
                f"Test AP: NumPy={test.get('numpy_average_precision')}, "
                f"library={test.get('library_average_precision')}; max absolute score difference="
                f"{test.get('max_absolute_score_difference')}.")
        elif path.name == "stump_implementation_comparison.json":
            split = data.get("library_split", {})
            writer.paragraph(
                f"NumPy best split candidates: {data.get('numpy_best_splits')}. "
                f"Library split: {split.get('feature_name')} <= {split.get('threshold')}; "
                f"same partition as a NumPy best candidate: "
                f"{data.get('same_partition_as_numpy_best')}; gain difference="
                f"{data.get('gain_absolute_difference')}.")
        else:
            rows = data.get("split_rows", {})
            geometry = data.get("neighbor_geometry_example", {})
            knn_comparison = data.get("knn_performance_comparison", {})
            summary = ", ".join(
                f"{name}: {values.get('rows')} rows, {values.get('fraud_rows')} frauds"
                for name, values in rows.items())
            writer.paragraph(
                f"Train-only PCA: {data.get('components')} components; cumulative explained "
                f"variance ratio={data.get('cumulative_explained_variance_ratio')}; "
                f"preprocessing fit rows={data.get('preprocessing_fit_rows')}. Splits: {summary}. "
                f"For the recorded validation query, scaling changed the sampled KNN neighbor order: "
                f"{geometry.get('scaling_changed_neighbor_order')}; PCA projection changed it: "
                f"{geometry.get('projection_changed_neighbor_order')}.")
            for representation, result in knn_comparison.get("representations", {}).items():
                validation = result.get("validation_metrics", {})
                test = result.get("test_metrics", {})
                writer.paragraph(
                    f"KNN on {representation.replace('_', ' ')} features: validation AP="
                    f"{validation.get('average_precision')}; validation-selected threshold="
                    f"{result.get('threshold_selection', {}).get('threshold')}; test AP="
                    f"{test.get('average_precision')}; test ROC-AUC={test.get('roc_auc')}; "
                    f"test F1={test.get('f1')}; TP/FP/TN/FN="
                    f"{test.get('TP')}/{test.get('FP')}/{test.get('TN')}/{test.get('FN')}; "
                    f"scoring time={result.get('scoring_seconds')} s.")

    writer.heading("KNN Without and With Additional PCA", 2)
    ablation_reports = []
    for pipeline in ("E1_knn_library", "E1_knn_numpy", "E2_knn_library", "E2_knn_numpy"):
        path = ROOT / "figures" / "scenarios" / pipeline / "knn_report.json"
        if path.is_file():
            ablation_reports.append((pipeline, path))
    if not ablation_reports:
        writer.paragraph("No E1/E2 KNN ablation reports were available. Run make knn-pca-ablation to generate them.")
        return
    for pipeline, path in ablation_reports:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            writer.paragraph(f"Could not read {path.relative_to(ROOT)}: {exc}")
            continue
        test = data.get("test_metrics", {})
        params = data.get("parameters", {})
        writer.ensure(0.13)
        writer.paragraph(pipeline.replace("_", " "), "Heading 3")
        writer.paragraph(
            f"Average precision={test.get('average_precision')}; ROC-AUC={test.get('roc_auc')}; "
            f"precision={test.get('precision')}; recall={test.get('recall')}; "
            f"F1={test.get('f1')}; false positives={test.get('FP')}; missed frauds={test.get('FN')}; "
            f"validation-selected threshold={data.get('threshold_from_validation')}; "
            f"K={params.get('selected_k')}, scaling={params.get('scale')}, "
            f"reference rows per group={params.get('group_size')}, repeats={params.get('rounds')}. "
            f"Artifact: {path.relative_to(ROOT)}")


def render_docx_to_pdf(source: Path, destination: Path, renderer: str, flatpak_app: str) -> None:
    """Use LibreOffice's document layout engine to preserve DOCX pagination and spacing."""
    office = shutil.which("libreoffice") or shutil.which("soffice")
    if renderer == "system" and office is None:
        raise FileNotFoundError("renderer=system requires libreoffice or soffice on PATH")
    if renderer == "auto" and office:
        command = [office]
    elif renderer in {"auto", "flatpak"}:
        flatpak = shutil.which("flatpak")
        if flatpak is None:
            raise FileNotFoundError("no system LibreOffice found and flatpak is unavailable")
        command = [flatpak, "run", "--user", "--command=/app/libreoffice/program/soffice", flatpak_app]
    else:
        command = [office]
    subprocess.run([*command, "--headless", "--convert-to", "pdf", "--outdir", str(destination.parent), str(source)],
                   check=True, capture_output=True, text=True)
    converted = destination.parent / f"{source.stem}.pdf"
    if not converted.is_file():
        raise FileNotFoundError(f"document renderer did not create {converted}")
    if converted != destination:
        converted.replace(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-docx", type=Path, default=ROOT / "report" / "report.docx",
                        help="Word report whose text and tables are included")
    parser.add_argument("--output", dest="output_pdf", type=Path, default=ROOT / "report.pdf",
                        help="combined PDF destination")
    parser.add_argument("--include-model-results", choices=("true", "false"), default="true",
                        help="append currently available model results")
    parser.add_argument("--renderer", choices=("auto", "system", "flatpak"), default="auto",
                        help="DOCX renderer: system LibreOffice, Flatpak LibreOffice, or automatic detection")
    parser.add_argument("--flatpak-app", default="org.libreoffice.LibreOffice",
                        help="Flatpak application ID used when renderer=flatpak")
    apply_config_defaults(parser, "report")
    args = parser.parse_args()
    source = resolve_project_path(args.source_docx)
    output = resolve_project_path(args.output_pdf)
    if not source.is_file():
        parser.error(f"source Word report does not exist: {source}")
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(prefix="report-build-", dir=ROOT) as temp_name:
            temp_dir = Path(temp_name)
            source_pdf = temp_dir / "source_report.pdf"
            render_docx_to_pdf(source, source_pdf, args.renderer, args.flatpak_app)
            appendix_pdf = temp_dir / "results_appendix.pdf"
            include_results = args.include_model_results == "true"
            if include_results:
                with PdfPages(appendix_pdf, metadata={"Title": "Current Model Results"}) as pdf:
                    appendix = PdfDocument(pdf, page_offset=len(PdfReader(source_pdf).pages))
                    append_results(appendix)
                    appendix.finish()
            writer = PdfWriter()
            with source_pdf.open("rb") as stream:
                writer.append(stream)
            if include_results:
                with appendix_pdf.open("rb") as stream:
                    writer.append(stream)
            writer.add_metadata({"/Title": "Credit Card Fraud Detection Project Report",
                                 "/Subject": "Original Word report layout with current model results"})
            temporary_output = temp_dir / "combined_report.pdf"
            with temporary_output.open("wb") as stream:
                writer.write(stream)
            shutil.move(str(temporary_output), str(output))
    except (OSError, subprocess.CalledProcessError, ValueError) as exc:
        parser.error(f"could not build report PDF: {exc}")
    print(f"Combined report written to {output.resolve()}")


if __name__ == "__main__":
    main()
