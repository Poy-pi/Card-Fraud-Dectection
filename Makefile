VENV := .venv
PYTHON := $(VENV)/bin/python
PIP := $(PYTHON) -m pip
TRAIN := archive/training.csv
TEST := archive/testing.csv

.PHONY: setup install all required pca svd knn knn-pca-ablation decision-tree numpy-stump random-forest \
	gradient-boosted-tree implementation-comparisons graphs report clean

setup:
	python3 -m venv $(VENV)
	$(MAKE) install

install:
	@test -x "$(PYTHON)" || (echo "Virtual environment not found; run 'make setup' first." && exit 1)
	$(PIP) install -r requirements.txt

all: required svd

required: pca knn-pca-ablation decision-tree numpy-stump random-forest implementation-comparisons

pca:
	$(PYTHON) src/PCA_numpy.py

svd:
	$(PYTHON) src/SVD.py

knn:
	$(PYTHON) KNN/KNN.py --input $(TRAIN) --test $(TEST) --k-grid 1,3,5,11,21
	$(PYTHON) KNN/KNN_numpy.py --input $(TRAIN) --test $(TEST) --k-grid 1,3,5,11,21

knn-pca-ablation:
	$(PYTHON) run_project.py --scenario E1
	$(PYTHON) run_project.py --scenario E2

decision-tree:
	$(PYTHON) Decision_tree/Decision_tree.py --input $(TRAIN) --test $(TEST) --select-depth

numpy-stump:
	mkdir -p figures/comparisons
	printf 'x1,x2,Class\n0,0,0\n1,0,0\n0,1,0\n3,3,1\n4,3,1\n' > figures/comparisons/five_point_stump.csv
	$(PYTHON) Decision_tree/decision_tree_numpy.py --input figures/comparisons/five_point_stump.csv

random-forest:
	$(PYTHON) Decision_tree/Random_forest/Random_forest.py --input $(TRAIN) --test $(TEST)

gradient-boosted-tree:
	$(PYTHON) Decision_tree/Gradient_boosted_forest/Gradient_boosted_tree.py --input $(TRAIN) --test $(TEST)

implementation-comparisons:
	$(PYTHON) src/implementation_comparisons.py --mode knn --output-dir figures/comparisons/knn
	$(PYTHON) src/implementation_comparisons.py --mode stump --output-dir figures/comparisons/stump
	$(PYTHON) src/implementation_comparisons.py --mode pca --components 10 --output-dir figures/comparisons/pca_10
	$(PYTHON) src/implementation_comparisons.py --mode pca --components 20 --output-dir figures/comparisons/pca_20
	$(PYTHON) src/implementation_comparisons.py --mode pca --components 29 --output-dir figures/comparisons/pca_29

# Render graph PDFs and their source-data CSVs under figures/.
graphs: required gradient-boosted-tree
	$(PYTHON) src/graph_results.py

# Run the required modules and comparisons before creating the report PDF.
# The DOCX remains an input and is never modified.
report: required
	$(PYTHON) run_project.py --report

clean:
	rm -rf figures/knn figures/knn_numpy figures/decision_tree figures/decision_tree_numpy \
		figures/random_forest figures/gradient_boosted_tree figures/gradient_boosting \
		figures/comparisons figures/scenarios figures/precision_recall.pdf \
		figures/precision_recall.csv figures/model_metrics.pdf figures/model_metrics.csv \
		figures/threshold_sensitivity.pdf figures/threshold_sensitivity.csv \
		figures/gradient_boosted_log_loss.pdf figures/gradient_boosted_log_loss.csv \
		figures/pca_numpy_walkthrough.json figures/svd_walkthrough.json report.pdf
