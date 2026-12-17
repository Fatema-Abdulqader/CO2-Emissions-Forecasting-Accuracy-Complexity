"""co2ml -- Multi-stage feature selection + explainable ML framework for
forecasting power-station CO2 emissions.

Modules
-------
datasets    : loading / harmonisation of the four public benchmarks
features    : preprocessing, temporal forecasting-window construction, splits
selection   : Stage-1 filter, Stage-2 wrapper, Stage-3 embedded, rank fusion
models      : model registry (sklearn / XGBoost / LightGBM / CNN-LSTM)
explain     : SHAP, permutation importance, PDP, feature-stability analysis
analysis    : regression diagnostics, banded confusion matrices, timings
tables      : LaTeX table emission
figures     : publication-quality figures (PDF + 600 dpi PNG)
"""

__all__ = ["datasets", "features", "selection", "models", "explain",
           "analysis", "tables", "figures"]
