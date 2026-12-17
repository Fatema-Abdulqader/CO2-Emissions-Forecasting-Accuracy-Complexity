# CO2 emissions forecasting: accuracy-complexity trade-offs

 

Research implementation associated with *The Price of Simplicity: Quantifying Accuracy-Complexity Trade-Offs in Explainable CO2 Emissions Forecasting*.

## Contents
- `code/run_experiment.py`: experimental driver.
- `code/co2ml/`: dataset handling, feature construction, feature selection, model registry, evaluation, explainability, and table/figure generation.
- `code/make_paper.py`, `code/check_paper.py`, 
## Dataset inputs (not redistributed)
The code expects public source files at these paths relative to the repository root:
- `data/raw/ccpp/CCPP/Folds5x2_pp.xlsx`
- `data/raw/gasturbine/gt_2011.csv` through `gt_2015.csv`
- `data/raw/steel/Steel_industry_data.csv`
- `data/raw/gppd.csv`
See `code/co2ml/datasets.py` for expected columns and derivations. Verify source permissions and versions before downloading.

## Installation
Create a Python 3.10+ virtual environment and install packages from `requirements.txt`.  

## Execution
From the repository root, the intended entry point is `python code/run_experiment.py --stage all --datasets D1_CCPP,D2_GT,D3_IND,D4_PLANT`.  

## Authors and citation
Fatema A. Albalooshi and collaborators.  
"The Price of Simplicity: Quantifying Accuracy–Complexity Trade-Offs in Explainable CO2 Emissions Forecasting"
