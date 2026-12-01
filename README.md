# Genomic Variant Pathogenicity Classifier
**CS 184A / 284A Final Project — Fall 2026**  
**Team Members:** Angel Ding (`ayding1@uci.edu`), Irene Wang (`ireneyw1@uci.edu`)

---

## File Names & Descriptions

* **`project.ipynb`**: Interactive Jupyter demonstration notebook running end-to-end data loading, model training, evaluation, and case studies.
* **`project.html`**: Exported HTML version of `project.ipynb` showing all executed cell outputs, evaluation tables, and ROC/PR curves.
* **`requirements.txt`**: List of required Python libraries (numpy, pandas, scikit-learn, matplotlib, torch, pyfaidx).
* **`README.md`**: Project overview, file manifest, and reproduction instructions.
* **`src/__init__.py`**: Python package initialization file for the core source module.
* **`src/tokenization.py`**: Sequence decomposition routines for $k$-mer extraction (3-mers), mutation deltas ($\Delta = \text{alt} - \text{ref}$), and 1D CNN spatial one-hot tensors.
* **`src/evaluate.py`**: Evaluation module computing 5-fold Stratified cross-validation metrics (Mean ± Std) for Accuracy, Precision, Recall, F1-Score, and ROC-AUC.
* **`src/models/__init__.py`**: Model package initialization exposing Decision Tree and 1D CNN model classes.
* **`src/models/baseline_model.py`**: Method 1 — Gradient Boosted Decision Tree classifier (`HistGradientBoostingClassifier` from scikit-learn) trained on $k$-mer frequency and mutation-delta features.
* **`src/models/cnn_1d.py`**: Method 2 — Dual-head 1D Convolutional Neural Network (PyTorch) scanning spatial sequence windows and center mutation sites.
* **`src/extract_chr17_dataset.py`**: Data extraction and preprocessing pipeline filtering ClinVar SNVs on Chromosome 17 and extracting 101 bp context windows from GRCh38.
* **`data/processed/chr17_balanced_5k.csv`**: Curated, balanced dataset of 5,000 real ClinVar mutations on Chromosome 17 with 101 bp context windows.

---

## How to Run the Project
1. Open **`project.ipynb`** in VS Code, JupyterLab, or Google Colab.
2. Select your Python 3 kernel.
3. Click **"Run All"** — the entire demonstration runs in ~20 seconds.
4. Alternatively, view the pre-rendered **`project.html`** in any web browser.
