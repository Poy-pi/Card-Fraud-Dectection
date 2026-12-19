VENV := .venv
PYTHON := $(VENV)/bin/python
PIP := $(PYTHON) -m pip
PCA_COMPONENTS := $(shell awk -F= 'BEGIN { in_section=0 } /^\[make\]$$/ { in_section=1; next } /^\[/ { in_section=0 } in_section && /^pca_component_grid[[:space:]]*=/ { gsub(/[[:space:]]/, "", $$2); gsub(/,/, " ", $$2); print $$2 }' param.config)
STUMP_INPUT := $(shell awk -F= 'BEGIN { in_section=0 } /^\[make\]$$/ { in_section=1; next } /^\[/ { in_section=0 } in_section && /^stump_input[[:space:]]*=/ { sub(/^[[:space:]]*/, "", $$2); print $$2 }' param.config)
COMPARISON_DIR := $(shell awk -F= 'BEGIN { in_section=0 } /^\[implementation_comparisons\]$$/ { in_section=1; next } /^\[/ { in_section=0 } in_section && /^output_dir[[:space:]]*=/ { sub(/^[[:space:]]*/, "", $$2); print $$2 }' param.config)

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
	$(PYTHON) KNN/KNN.py
	$(PYTHON) KNN/KNN_numpy.py

knn-pca-ablation:
	$(PYTHON) run_project.py --scenario E1
	$(PYTHON) run_project.py --scenario E2

decision-tree:
	$(PYTHON) Decision_tree/Decision_tree.py

numpy-stump:
	mkdir -p $(dir $(STUMP_INPUT))
	printf 'x1,x2,Class\n0,0,0\n1,0,0\n0,1,0\n3,3,1\n4,3,1\n' > $(STUMP_INPUT)
	$(PYTHON) Decision_tree/decision_tree_numpy.py --input $(STUMP_INPUT)

random-forest:
	$(PYTHON) Decision_tree/Random_forest/Random_forest.py

gradient-boosted-tree:
	$(PYTHON) Decision_tree/Gradient_boosted_forest/Gradient_boosted_tree.py

implementation-comparisons:
	$(PYTHON) src/implementation_comparisons.py --mode knn --output-dir $(COMPARISON_DIR)/knn
	$(PYTHON) src/implementation_comparisons.py --mode stump --output-dir $(COMPARISON_DIR)/stump
	@for component in $(PCA_COMPONENTS); do \
		$(PYTHON) src/implementation_comparisons.py --mode pca --components $$component --output-dir $(COMPARISON_DIR)/pca_$$component || exit $$?; \
	done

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
