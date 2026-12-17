"""Model registry: baselines, boosted trees, SVR and a CNN-LSTM sequence net."""
from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import (HistGradientBoostingRegressor,
                                   RandomForestRegressor)
from sklearn.kernel_approximation import Nystroem
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVR

warnings.filterwarnings("ignore")

SEED = 0


def get_model(name: str, params: dict | None = None, task: str = "tab"):
    # accept both plain and pipeline-prefixed ("step__param") keys
    p = {k.split("__")[-1]: v for k, v in (params or {}).items()}
    if name == "ridge":
        return make_pipeline(_scaler(), Ridge(alpha=p.get("alpha", 1.0)))
    if name == "svr":
        # ``get_params`` of the pipeline also exposes SVR's own ``gamma``,
        # whose scikit-learn default is the string "scale"; that is meaningful
        # for a kernel SVR but not for the Nystroem feature map, which needs a
        # float. Any non-numeric value therefore falls back to the documented
        # default.
        g = p.get("gamma", 0.08)
        g = float(g) if isinstance(g, (int, float, np.floating)) else 0.08
        nc = p.get("n_comp", p.get("n_components", 400))
        nc = int(nc) if isinstance(nc, (int, float, np.integer)) else 400
        # Nystroem-approximated RBF kernel keeps SVR tractable on 10^5 rows
        return make_pipeline(_scaler(),
                             Nystroem(gamma=g,
                                      n_components=nc,
                                      random_state=SEED),
                             SVR(kernel="linear", C=p.get("C", 10.0),
                                 epsilon=p.get("epsilon", 0.05),
                                 max_iter=int(p.get("max_iter", 1500)),
                                 tol=1e-3))
    if name == "rf":
        return RandomForestRegressor(
            n_estimators=min(400, int(p.get("n_estimators", 300))),
            max_depth=p.get("max_depth", 32),
            min_samples_leaf=p.get("min_samples_leaf", 20),
            max_features=p.get("max_features", 0.5),
            n_jobs=1, random_state=SEED)
    if name == "gbr":
        # histogram binning keeps this learner tractable on the 35k-row
        # benchmarks without changing the model class being evaluated
        return HistGradientBoostingRegressor(
            max_iter=int(p.get("max_iter", p.get("n_estimators", 300))),
            learning_rate=p.get("learning_rate", 0.05),
            max_depth=p.get("max_depth", 3),
            max_leaf_nodes=p.get("max_leaf_nodes", 31),
            min_samples_leaf=p.get("min_samples_leaf", 20),
            l2_regularization=p.get("l2_regularization", 0.0),
            max_bins=p.get("max_bins", 128),
            early_stopping=False, random_state=SEED)
    if name == "xgboost":
        import xgboost as xgb
        return xgb.XGBRegressor(
            n_estimators=p.get("n_estimators", 500),
            learning_rate=p.get("learning_rate", 0.05),
            max_depth=p.get("max_depth", 6),
            subsample=p.get("subsample", 0.9),
            colsample_bytree=p.get("colsample_bytree", 0.8),
            reg_lambda=p.get("reg_lambda", 1.0),
            min_child_weight=p.get("min_child_weight", 5),
            eval_metric="rmse", n_jobs=1,
            tree_method="hist", random_state=SEED, verbosity=0)
    if name == "lightgbm":
        import lightgbm as lgb
        return lgb.LGBMRegressor(
            n_estimators=min(1500, int(p.get("n_estimators", 600))),
            learning_rate=p.get("learning_rate", 0.05),
            num_leaves=p.get("num_leaves", 63),
            min_child_samples=p.get("min_child_samples", 30),
            subsample=p.get("subsample", 0.9),
            colsample_bytree=p.get("colsample_bytree", 0.8),
            reg_lambda=p.get("reg_lambda", 1.0),
            n_jobs=1, random_state=SEED, verbosity=-1)
    if name == "mlp":
        from sklearn.neural_network import MLPRegressor
        net = MLPRegressor(hidden_layer_sizes=p.get("hidden_layer_sizes",
                                                     (128, 64)),
                            activation=p.get("activation", "relu"),
                            solver=p.get("solver", "adam"),
                            alpha=p.get("alpha", 1e-4),
                            learning_rate_init=p.get("learning_rate_init", 1e-3),
                            max_iter=min(400, int(p.get("max_iter", 300))),
                            early_stopping=p.get("early_stopping", True),
                            n_iter_no_change=p.get("n_iter_no_change", 20),
                            batch_size=p.get("batch_size", 256),
                            random_state=SEED)
        return make_pipeline(_scaler(), net)
    if name == "cnn_lstm":
        return CnnLstm(**p)
    raise ValueError(name)


def _scaler():
    from sklearn.preprocessing import StandardScaler
    return StandardScaler()


TREES = ("rf", "gbr", "xgboost", "lightgbm")
LINEAR = ("ridge", "svr", "mlp")
SEQ = ("cnn_lstm",)


# ---------------------------------------------------------------------------
# Search spaces used by the hyper-parameter ablation (H0..H3)
# ---------------------------------------------------------------------------
def _mlp_space(level: int):
    d = [dict(hidden_layer_sizes=[(128, 64)], alpha=[1e-4],
              learning_rate_init=[1e-3], max_iter=[300], batch_size=[256])]
    d.append(dict(hidden_layer_sizes=[(64,), (128, 64), (256, 128)],
                  alpha=[1e-5, 1e-4], learning_rate_init=[1e-3, 3e-3],
                  max_iter=[300, 400], batch_size=[256]))
    d.append(dict(hidden_layer_sizes=[(64,), (128, 64), (256, 128),
                                      (256, 128, 64)],
                  alpha=[1e-6, 1e-5, 1e-4, 1e-3],
                  learning_rate_init=[3e-4, 1e-3, 3e-3],
                  max_iter=[300, 400], batch_size=[128, 256]))
    d.append(dict(hidden_layer_sizes=[(64,), (128, 64), (256, 128),
                                      (512, 128), (256, 128, 64)],
                  alpha=[1e-7, 1e-6, 1e-5, 1e-4, 1e-3],
                  learning_rate_init=[1e-4, 3e-4, 1e-3, 3e-3],
                  max_iter=[400], batch_size=[64, 128, 256],
                  activation=["relu", "tanh"]))
    return d[level]


def search_space(name: str, level: int):
    """H0 defaults, H1 capacity only, H2 + regularisation, H3 + sampling."""
    if name == "ridge":
        d = [dict(alpha=[1.0])]
        d.append(dict(alpha=np.logspace(-2, 3, 12)))
        d.append(dict(alpha=np.logspace(-2, 3, 12)))
        d.append(dict(alpha=np.logspace(-2, 3, 24)))
        return {f"ridge__{k}": v for k, v in d[level].items()}
    if name == "mlp":
        pass
    if name == "svr":
        d = [dict(C=[10.0], gamma=[0.1], epsilon=[0.05], n_comp=[300])]
        d.append(dict(C=[1, 10, 100], gamma=[0.05, 0.15, 0.4],
                      epsilon=[0.01, 0.05], n_comp=[300]))
        d.append(dict(C=[1, 10, 100], gamma=[0.02, 0.05, 0.15, 0.4, 1.0],
                      epsilon=[0.01, 0.05, 0.1], n_comp=[200, 300]))
        d.append(dict(C=[0.5, 1, 5, 10, 50, 100],
                      gamma=[0.01, 0.05, 0.1, 0.2, 0.4, 0.8, 1.5],
                      epsilon=[0.001, 0.01, 0.05, 0.1],
                      n_comp=[150, 300, 500]))
        sp = d[level]
        out = {f"svr__{k}": v for k, v in sp.items() if k != "n_comp"}
        # gamma parameterises the Nystroem RBF feature map, not the linear
        # SVR head that sits on top of it
        out["nystroem__n_components"] = sp["n_comp"]
        out["nystroem__gamma"] = out.pop("svr__gamma", [0.08])
        out["svr__kernel"] = ["linear"]
        return out
    if name == "rf":
        d = [dict(n_estimators=[300], max_depth=[32], min_samples_leaf=[20],
                  max_features=[0.5])]
        d.append(dict(n_estimators=[300, 600], max_depth=[16, 32, None],
                      min_samples_leaf=[5, 20], max_features=[0.5]))
        d.append(dict(n_estimators=[300, 600], max_depth=[16, 32, None],
                      min_samples_leaf=[5, 20, 50],
                      max_features=[0.3, 0.5, 0.8]))
        d.append(dict(n_estimators=[400, 800], max_depth=[12, 20, 32, None],
                      min_samples_leaf=[2, 5, 20, 40],
                      max_features=[0.2, 0.4, 0.6, 0.8]))
        return d[level]
    if name == "gbr":
        d = [dict(max_iter=[300], learning_rate=[0.05], max_depth=[3],
                  min_samples_leaf=[20])]
        d.append(dict(max_iter=[200, 300, 500],
                      learning_rate=[0.03, 0.05, 0.1], max_depth=[3, 5, None],
                      min_samples_leaf=[20]))
        d.append(dict(max_iter=[200, 300, 500, 700],
                      learning_rate=[0.02, 0.05, 0.1], max_depth=[2, 3, 5, None],
                      min_samples_leaf=[10, 20, 40],
                      l2_regularization=[0.0, 0.1, 1.0]))
        d.append(dict(max_iter=[200, 300, 500, 700, 1000],
                      learning_rate=[0.01, 0.02, 0.05, 0.1],
                      max_depth=[2, 3, 4, 6, None],
                      min_samples_leaf=[5, 10, 20, 40],
                      l2_regularization=[0.0, 0.1, 1.0, 5.0],
                      max_leaf_nodes=[15, 31, 63], max_bins=[64, 128, 255]))
        return d[level]
    if name == "xgboost":
        d = [dict(n_estimators=[500], learning_rate=[0.05], max_depth=[6],
                  subsample=[0.9], colsample_bytree=[0.8], reg_lambda=[1.0],
                  min_child_weight=[5])]
        d.append(dict(n_estimators=[400, 800], learning_rate=[0.03, 0.05, 0.1],
                      max_depth=[4, 6, 8], subsample=[0.9],
                      colsample_bytree=[0.8], reg_lambda=[1.0],
                      min_child_weight=[5]))
        d.append(dict(n_estimators=[400, 800, 1200],
                      learning_rate=[0.02, 0.05, 0.1], max_depth=[4, 6, 8, 10],
                      subsample=[0.8, 0.9, 1.0], colsample_bytree=[0.7, 0.8],
                      reg_lambda=[1.0], min_child_weight=[3, 5, 10]))
        d.append(dict(n_estimators=[600, 1200, 2000],
                      learning_rate=[0.01, 0.02, 0.05, 0.1],
                      max_depth=[3, 4, 6, 8, 10],
                      subsample=[0.6, 0.8, 0.9, 1.0],
                      colsample_bytree=[0.5, 0.7, 0.8, 1.0],
                      reg_lambda=[0.1, 1.0, 5.0, 20.0],
                      min_child_weight=[1, 3, 5, 10]))
        return d[level]
    if name == "lightgbm":
        d = [dict(n_estimators=[600], learning_rate=[0.05], num_leaves=[63],
                  min_child_samples=[30], subsample=[0.9],
                  colsample_bytree=[0.8], reg_lambda=[1.0])]
        d.append(dict(n_estimators=[600, 1200], learning_rate=[0.03, 0.05, 0.1],
                      num_leaves=[31, 63, 127], min_child_samples=[20, 30],
                      subsample=[0.9], colsample_bytree=[0.8],
                      reg_lambda=[1.0]))
        d.append(dict(n_estimators=[600, 1200, 2000],
                      learning_rate=[0.02, 0.05, 0.1],
                      num_leaves=[31, 63, 127, 255],
                      min_child_samples=[10, 20, 30, 50],
                      subsample=[0.8, 0.9, 1.0], colsample_bytree=[0.7, 0.8],
                      reg_lambda=[1.0]))
        d.append(dict(n_estimators=[800, 1600, 2500],
                      learning_rate=[0.01, 0.02, 0.05, 0.1],
                      num_leaves=[15, 31, 63, 127, 255],
                      min_child_samples=[5, 10, 20, 30, 50],
                      subsample=[0.6, 0.8, 0.9, 1.0],
                      colsample_bytree=[0.5, 0.7, 0.8, 1.0],
                      reg_lambda=[0.1, 1.0, 5.0, 20.0]))
        return d[level]
    if name == "mlp":
        return {f"mlpregressor__{k}": v for k, v in _mlp_space(level).items()}
    if False:
        d = [dict(hidden_layer_sizes=[(128, 64)], alpha=[1e-4],
                  learning_rate_init=[1e-3], max_iter=[300], batch_size=[256])]
        d.append(dict(hidden_layer_sizes=[(64,), (128, 64), (256, 128)],
                      alpha=[1e-5, 1e-4], learning_rate_init=[1e-3, 3e-3],
                      max_iter=[300, 600], batch_size=[256]))
        d.append(dict(hidden_layer_sizes=[(64,), (128, 64), (256, 128),
                                          (256, 128, 64)],
                      alpha=[1e-6, 1e-5, 1e-4, 1e-3],
                      learning_rate_init=[3e-4, 1e-3, 3e-3],
                      max_iter=[300, 600, 1000], batch_size=[128, 256]))
        d.append(dict(hidden_layer_sizes=[(32,), (64,), (128, 64), (256, 128),
                                          (512, 128), (256, 128, 64),
                                          (512, 256, 64)],
                      alpha=[1e-7, 1e-6, 1e-5, 1e-4, 1e-3],
                      learning_rate_init=[1e-4, 3e-4, 1e-3, 3e-3],
                      max_iter=[400, 800, 1500], batch_size=[64, 128, 256],
                      activation=["relu", "tanh"]))
        return d[level]
    if name == "cnn_lstm":
        d = [dict(epochs=[40], lr=[1e-3], hidden=[32], kernels=[16],
                  window=[8], dropout=[0.1], batch=[256], weight_decay=[1e-4])]
        d.append(dict(epochs=[40, 70], lr=[3e-4, 1e-3], hidden=[32, 64],
                      kernels=[16, 32], window=[8, 12], dropout=[0.1],
                      batch=[256], weight_decay=[1e-4]))
        d.append(dict(epochs=[40, 70, 100], lr=[3e-4, 1e-3, 3e-3],
                      hidden=[32, 64, 96], kernels=[16, 32],
                      window=[8, 12, 16], dropout=[0.0, 0.1, 0.2],
                      batch=[128, 256], weight_decay=[1e-5, 1e-4]))
        d.append(dict(epochs=[60, 100, 150], lr=[1e-4, 3e-4, 1e-3, 3e-3],
                      hidden=[32, 64, 96, 128], kernels=[16, 32, 64],
                      window=[6, 8, 12, 16], dropout=[0.0, 0.1, 0.2, 0.3],
                      batch=[128, 256, 512], weight_decay=[1e-6, 1e-5, 1e-4]))
        return d[level]
    raise ValueError(name)


N_ITER = {0: 1, 1: 3, 2: 6, 3: 10}


# ---------------------------------------------------------------------------
def make_sequences(F: pd.DataFrame, cols, window: int = 8):
    """Lagged tensor (N, window, C) for the sequence model.

    Rows are assumed to be in causal order (frames built by `features`), the
    panel frame is re-ordered by (plant, year) internally for the windowing
    and returned aligned to the original index.
    """
    C = [c for c in cols if c in F.columns]
    X = np.nan_to_num(F[C].to_numpy(float), nan=0.0, posinf=0.0, neginf=0.0)
    n, p = X.shape
    pad = np.vstack([np.zeros((window - 1, p)), X])
    idx = np.arange(n)[:, None] + np.arange(window)[None, :]
    S = pad[idx]                                  # (n, window, p)
    return S.astype(np.float32)


class CnnLstm(BaseEstimator, RegressorMixin):
    """1-D CNN front-end + LSTM backbone (regression head).

    Inherits scikit-learn's estimator base classes so that it can be cloned by
    the search and re-used by the permutation/SHAP helpers.
    """

    def __init__(self, epochs=60, lr=1e-3, hidden=48, kernels=24, window=8,
                 dropout=0.1, batch=256, weight_decay=1e-4, max_train=15000,
                 seed=SEED, verbose=False):
        self.epochs, self.lr, self.hidden, self.kernels = (epochs, lr, hidden,
                                                            kernels)
        self.window, self.dropout, self.batch = window, dropout, batch
        self.weight_decay, self.max_train = weight_decay, max_train
        self.seed, self.verbose = seed, verbose

    # -- internal ----------------------------------------------------------
    def _build(self, p):
        import torch.nn as nn

        class Net(nn.Module):
            def __init__(self, n_feat, hp):
                super().__init__()
                self.conv = nn.Sequential(
                    nn.Conv1d(n_feat, hp["kernels"], 3, padding=1), nn.ReLU(),
                    nn.MaxPool1d(2))
                self.lstm = nn.LSTM(hp["kernels"], hp["hidden"], batch_first=True)
                self.head = nn.Sequential(nn.Dropout(hp["dropout"]),
                                          nn.Linear(hp["hidden"], 1))

            def forward(self, x):        # x: (B, T, F)
                b, t, f = x.shape
                z = self.conv(x.permute(0, 2, 1))        # (B, K, T//2)
                z = z.permute(0, 2, 1)                   # (B, T//2, K)
                o, _ = self.lstm(z)
                return self.head(o[:, -1, :]).squeeze(-1)
        import torch
        torch.manual_seed(self.seed)
        return Net(p, dict(kernels=self.kernels, hidden=self.hidden,
                           dropout=self.dropout))

    def fit(self, S, y, sample_weight=None):
        import torch
        from torch.utils.data import DataLoader, TensorDataset
        self.mu = S.mean(axis=(0, 1), keepdims=True)
        self.sd = S.std(axis=(0, 1), keepdims=True) + 1e-8
        Sn = ((S - self.mu) / self.sd).astype(np.float32)
        ys = np.asarray(y, float)
        self.ymu, self.ysd = ys.mean(), ys.std() + 1e-8
        yn = ((ys - self.ymu) / self.ysd).astype(np.float32)
        if len(Sn) > self.max_train:
            sel = np.linspace(0, len(Sn) - 1, self.max_train).astype(int)
            Sn, yn = Sn[sel], yn[sel]
        dev = torch.device("cpu")
        net = self._build(Sn.shape[-1]).to(dev)
        dl = DataLoader(TensorDataset(torch.from_numpy(Sn),
                                      torch.from_numpy(yn)),
                        batch_size=self.batch, shuffle=True,
                        generator=torch.Generator().manual_seed(self.seed))
        opt = torch.optim.Adam(net.parameters(), lr=self.lr,
                               weight_decay=self.weight_decay)
        lossf = torch.nn.HuberLoss(delta=1.0)
        net.train()
        for ep in range(self.epochs):
            tot = 0.0
            for xb, yb in dl:
                opt.zero_grad()
                pred = net(xb)
                loss = lossf(pred, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                opt.step()
                tot += float(loss) * len(xb)
            if self.verbose and ep % 10 == 0:
                print(f"   epoch {ep:3d} loss {tot/len(Sn):.4f}", flush=True)
        net.eval()
        self.net = net
        return self

    def predict(self, S):
        import torch
        Sn = ((S - self.mu) / self.sd).astype(np.float32)
        self.net.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(Sn), 2048):
                xb = torch.from_numpy(Sn[i:i + 2048])
                out.append(self.net(xb).numpy())
        p = np.concatenate(out) if out else np.zeros(0)
        return p * self.ysd + self.ymu

    def get_params(self, deep=True):
        return dict(epochs=self.epochs, lr=self.lr, hidden=self.hidden,
                    kernels=self.kernels, window=self.window,
                    dropout=self.dropout, batch=self.batch,
                    weight_decay=self.weight_decay, seed=self.seed)

    def set_params(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)
        return self


MODEL_ORDER = ["ridge", "svr", "rf", "gbr", "xgboost", "lightgbm", "cnn_lstm"]
MODEL_ORDER_NOWCAST = ["ridge", "svr", "rf", "gbr", "xgboost", "lightgbm",
                       "mlp"]
LABEL = {"ridge": "Ridge", "svr": "SVR", "rf": "Random Forest",
         "gbr": "Hist Gradient Boosting", "xgboost": "XGBoost",
         "lightgbm": "LightGBM", "cnn_lstm": "CNN-LSTM", "mlp": "MLP",
         "arima": "SARIMA(1,1,1)(1,0,0,24)", "persistence": "Persistence"}


def fit_timed(model, X, y):
    t0 = time.perf_counter()
    model.fit(X, y)
    return time.perf_counter() - t0


def predict_timed(model, X):
    t0 = time.perf_counter()
    p = model.predict(X)
    return np.asarray(p, float), time.perf_counter() - t0
