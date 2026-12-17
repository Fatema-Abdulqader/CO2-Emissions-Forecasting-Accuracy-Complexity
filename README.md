# CO2 emissions forecasting: accuracy-complexity trade-offs

**Status: PREPUBLICATION AUDIT SNAPSHOT. Not yet validated as a fully reproducible release.**

Research implementation associated with *The Price of Simplicity: Quantifying Accuracy-Complexity Trade-Offs in Explainable CO2 Emissions Forecasting*.

## Contents
- `code/run_experiment.py`: experimental driver.
- `code/co2ml/`: dataset handling, feature construction, feature selection, model registry, evaluation, explainability, and table/figure generation.
- `code/make_paper.py`, `code/check_paper.py`, lint utilities: manuscript artifact tooling; require additional manuscript files and result artifacts not provided in this package.

## Dataset inputs (not redistributed)
The code expects public source files at these paths relative to the repository root:
- `data/raw/ccpp/CCPP/Folds5x2_pp.xlsx`
- `data/raw/gasturbine/gt_2011.csv` through `gt_2015.csv`
- `data/raw/steel/Steel_industry_data.csv`
- `data/raw/gppd.csv`
See `code/co2ml/datasets.py` for expected columns and derivations. Verify source permissions and versions before downloading.

## Installation
Create a Python 3.10+ virtual environment and install packages from `requirements.txt`. Package versions are not pinned because the original execution environment was not supplied. Full reproduction is not verified.

## Execution
From the repository root, the intended entry point is `python code/run_experiment.py --stage all --datasets D1_CCPP,D2_GT,D3_IND,D4_PLANT`. This may require substantial CPU time and data preparation. Do not interpret successful execution as verification of manuscript results.

## Methodological issues requiring resolution before publication
1. `run_experiment.py` sets `NFOLDS=4`, while older launch scripts supplied separately set 5; `tune()` defaults to using 3 folds, and `selection.py` uses 3-fold wrapper CV and `LassoCV(cv=4)`.
2. Selection functions receive the full feature frame and target, which may expose held-out targets to feature selection. Refit all supervised selection steps inside training partitions and regenerate results.
3. Plant-panel lag and target shifts must be grouped by plant, and chronological train/test logic verified for the intended next-year forecasting claim.
4. Conformal calibration uses in-sample training residuals, not an independent calibration partition.
5. `run_experiment.py` has a `significance` stage function but the `STAGES` dispatch map does not include it. Verify the generated significance outputs.
6. Dataset and preprocessing scripts use some hard-coded paths and assumptions; raw data, exact dependency versions, result CSV/JSON files and manuscript LaTeX sources were not supplied.
7. The uploaded plotting code labels some cross-dataset raw RMSE plots as normalized; review all generated labels and calculations.

**Do not cite this archive as a verified reproducibility release until the audit items are addressed and results are regenerated.**

## Authors and citation
Fatema A. Albalooshi and collaborators. Confirm the final author list, licensing permissions, repository URL, release tag, and DOI before publication.
