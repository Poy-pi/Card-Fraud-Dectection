# Part 10 deliverables

This folder contains the Word report source and working analyses for the six deliverables in Part 10 of `instruction.pdf`. The existing `report.docx` was moved here without editing its contents. The combined PDF remains at the repository root as `report.pdf`.

| Part 10 deliverable | Current material |
| --- | --- |
| Mathematical report: derivations, proofs, geometry | [`../mathematics.pdf`](../mathematics.pdf) and [`report.docx`](report.docx) |
| Dataset documentation | [`../dataset.md`](../dataset.md) and [`../archive/dataset.md`](../archive/dataset.md) |
| Source code: NumPy implementations and reproducible library pipelines | [`../src/`](../src/), [`../KNN/`](../KNN/), and [`../Decision_tree/`](../Decision_tree/) |
| Training analysis: PCA, KNN voting, split criteria, ensembles | [`training_analysis.md`](training_analysis.md), with derivations in `mathematics.pdf` |
| Experimental results: ablations, metrics, curves, computational costs | [`../figures.md`](../figures.md), current model reports and plots under [`../figures/`](../figures/) |
| Comparative analysis: exact solving, learning, limits, generalization | [`comparative_analysis.md`](comparative_analysis.md), supported by `mathematics.pdf` and saved comparison reports |

The two Markdown analyses are working drafts based on the result JSON and CSV files currently present. Their values describe those saved artifacts; rerun the relevant Make targets after changing configuration or code. Peak memory measurements and a fresh complete E0–E6 result set are not present in the saved reports yet.
