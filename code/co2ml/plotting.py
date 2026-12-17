"""Publication-quality figures (PDF vector + 600 dpi PNG).

Every figure is generated from the artefacts written by run_experiment.py, so
the manuscript and the plots always describe the same numbers.
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "figure.autolayout": False,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})

ACCENT = "#1f4e79"
ACCENT2 = "#c0504d"
ACCENT3 = "#4f81bd"
GREEN = "#3d8b37"
DATASET_LABEL = {"D1_CCPP": "D1 CCPP-CO2", "D2_GT": "D2 GT-CO2",
                 "D3_IND": "D3 IND-CO2", "D4_PLANT": "D4 PLANT-CO2"}
MODEL_LABEL = {"ridge": "Ridge", "svr": "SVR", "rf": "RF", "gbr": "GBR",
               "xgboost": "XGBoost", "lightgbm": "LightGBM",
               "cnn_lstm": "CNN-LSTM", "mlp": "MLP", "sarima": "SARIMA",
               "persistence": "Persistence", "seasonal_persistence": "SP",
               "mean": "Mean", "ols_instruments": "OLS"}


class Saver:
    def __init__(self, fig_dir, png_dir, dpi=600):
        self.f, self.p, self.dpi = fig_dir, png_dir, dpi
        os.makedirs(self.f, exist_ok=True)
        os.makedirs(self.p, exist_ok=True)
        self.made = []

    MAX_PX = 30000

    def _raster_dpi(self, fig):
        """Dpi to use for the PNG, reduced if the canvas would be huge.

        ``bbox="tight"`` sizes the raster to the artists, so a single
        out-of-range patch can push the request to gigapixel territory and the
        save dies in ``std::bad_alloc`` instead of producing a figure. The
        vector PDF is always written at full quality.
        """
        dpi = float(self.dpi)
        for _ in range(4):
            try:
                w, h = fig.get_size_inches()
                if max(w, h) * dpi <= self.MAX_PX:
                    break
            except Exception:
                break
            dpi = max(60.0, dpi / 2.0)
        return dpi

    def save(self, name, fig):
        fig.savefig(os.path.join(self.f, f"{name}.pdf"))
        fig.savefig(os.path.join(self.p, f"{name}.png"), dpi=self._raster_dpi(fig))
        plt.close(fig)
        self.made.append(name)
        return name


def _read(csv_dir, base, sub=""):
    p = os.path.join(csv_dir, f"{base}{sub}.csv")
    return pd.read_csv(p) if os.path.exists(p) else None


def _json(res_dir, name):
    p = os.path.join(res_dir, f"{name}.json")
    return json.load(open(p)) if os.path.exists(p) else None


# ---------------------------------------------------------------------------
def fig_frameworkOverview(sv: Saver):
    """Snake schematic of the executed three-stage selection + XAI pipeline."""
    fig, ax = plt.subplots(figsize=(7.1, 2.55))
    ax.set_axis_off()
    ax.set_xlim(0, 7.2)
    ax.set_ylim(0, 2.6)
    steps = [
        ("Public\nbenchmarks\nD1\u2013D4", "#f5f5f5", ACCENT),
        ("Causal frames\nfeatures at t,\ntarget at t+h", "#eaf1f8", ACCENT),
        ("Engineered pool\nup to 164\ncandidates", "#eaf1f8", ACCENT),
        ("Stage 1\nrank-fused filter\n+ redundancy prune", "#e8f3e8", GREEN),
        ("Stage 2\nwrapper RFE\nknee stopping", "#e8f3e8", GREEN),
        ("Stage 3\nembedded L1\n1-SE rule", "#e8f3e8", GREEN),
        ("Selected subset\n6\u201318 physical\npredictors", "#eaf1f8", ACCENT),
        ("7 learners + 4\nreferences, nested\nH0\u2013H3 tuning", "#fdeee9", ACCENT2),
        ("Pre-chained folds\n+ 25% temporal\nhold-out metrics", "#fdeee9", ACCENT2),
        ("SHAP / PDP / bands\nconformal intervals\nresidual diagnostics",
         "#fff4d6", "#b8860b"),
    ]
    w, h, gap = 1.30, 0.86, 0.13
    pos = []
    for i in range(5):                       # top row, left to right
        pos.append((0.05 + i * (w + gap), 1.55))
    for i in range(5):                       # bottom row, right to left
        pos.append((0.05 + (4 - i) * (w + gap), 0.20))
    for (x, y), (txt, fc, ec) in zip(pos, steps):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0.045",
                                    fc=fc, ec=ec, lw=1.05))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center",
                fontsize=6.3, linespacing=1.25)
    def arrow(x1, y1, x2, y2, rad=0.0):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=10, lw=1.0, color="#4a4a4a",
                                     connectionstyle=f"arc3,rad={rad}"))
    for i in range(4):                       # top row links
        x, y = pos[i]
        arrow(x + w, y + h / 2, x + w + gap, y + h / 2)
    x, y = pos[4]                            # turn down at the right edge
    arrow(x + w / 2, y, x + w / 2, y - 0.35 + 0.06)
    for i in range(6, 10):                   # bottom row links (right to left)
        x, y = pos[i - 1]
        arrow(x, y + h / 2, x - gap, y + h / 2)
    ax.text(3.0, 2.48, "multi-stage feature selection", ha="center",
            fontsize=6.8, style="italic", color=GREEN)
    ax.text(3.0, 0.03, "modelling, validation and explanation", ha="center",
            fontsize=6.8, style="italic", color=ACCENT2)
    fig.tight_layout()
    sv.save("fig_framework_overview", fig)


# ---------------------------------------------------------------------------
def fig_target_distributions(sv, res_dir, tasks):
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.4))
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from co2ml import datasets as D, features as FE
    for ax, k in zip(axes.ravel(), tasks):
        F = FE.build_frame(k)
        y = F["__y__"].to_numpy(float)
        ax.hist(y, bins=70, color=ACCENT3, alpha=0.85)
        ax.set_title(f"{DATASET_LABEL[k]}  (n={len(F):,})", fontsize=8.5)
        ax.set_xlabel(D.get(k).attrs["units"], fontsize=7.5)
        ax.set_ylabel("count", fontsize=7.5)
    fig.suptitle("Target (CO$_2$) distributions of the four benchmarks",
                 fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    sv.save("fig_target_distributions", fig)


def fig_correlation_heatmaps(sv, res_dir, tasks, topk=18):
    for k in tasks:
        cm = _read(res_dir, "corrmat", f"_{k}")
        if cm is None:
            continue
        if "Unnamed: 0" in cm.columns:
            cm = cm.set_index("Unnamed: 0")
        cm = cm.drop(columns=[c for c in cm.columns if c.startswith("__")],
                     errors="ignore")
        cm = cm.loc[[i for i in cm.index if not str(i).startswith("__")]]
        sh = _read(res_dir, "shap_summary", f"_{k}")
        order = (sh["feature"].tolist() if sh is not None else cm.columns[:topk])
        order = [c for c in order if c in cm.columns][:topk]
        sub = cm.loc[order, order]
        fig, ax = plt.subplots(figsize=(6.4, 5.2))
        im = ax.imshow(sub.values, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(order)))
        ax.set_yticks(range(len(order)))
        ax.set_xticklabels(order, rotation=90, fontsize=6)
        ax.set_yticklabels(order, fontsize=6)
        for i in range(len(order)):
            for j in range(len(order)):
                v = sub.values[i, j]
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=4.6,
                        color="white" if abs(v) > 0.6 else "black")
        fig.colorbar(im, ax=ax, fraction=0.045, label="Spearman $\\rho$")
        ax.set_title(f"{DATASET_LABEL[k]}: retained-predictor correlation",
                     fontsize=9)
        fig.tight_layout()
        sv.save(f"fig_corr_heatmap_{k}", fig)


# ---------------------------------------------------------------------------
def fig_selection_funnel(sv, res_dir, tasks):
    fig, axes = plt.subplots(1, len(tasks), figsize=(7.0, 2.5), sharey=False)
    if len(tasks) == 1:
        axes = [axes]
    for ax, k in zip(axes, tasks):
        s = _json(res_dir, f"sel_summary_{k}")
        if not s:
            continue
        names = ["pool", "filter", "wrapper", "embedded"]
        vals = [s["pool"], s["stage1"], s["stage2"], s["stage3"]]
        b = ax.bar(names, vals, color=[ACCENT3, GREEN, ACCENT, ACCENT2])
        ax.bar_label(b, fontsize=7)
        ax.set_title(DATASET_LABEL[k], fontsize=8.5)
        ax.set_ylabel("# candidate predictors", fontsize=7.5)
        ax.tick_params(axis="x", rotation=30, labelsize=7)
    fig.suptitle("Multi-stage feature-selection funnel", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    sv.save("fig_selection_funnel", fig)


def fig_wrapper_curve(sv, res_dir, tasks):
    for k in tasks:
        lg = _read(res_dir, "sel_stage2log", f"_{k}")
        if lg is None or len(lg) < 3:
            continue
        fig, ax = plt.subplots(figsize=(4.0, 2.5))
        ax.plot(lg["n_features"], lg["cv_rmse"], marker="o", ms=3.2, lw=1.1,
                color=ACCENT)
        ax.set_xlabel("features retained by backward elimination", fontsize=7.5)
        ax.set_ylabel("CV RMSE", fontsize=7.5)
        ax.set_title(f"{DATASET_LABEL[k]} — Stage-2 wrapper trace", fontsize=8.5)
        fig.tight_layout()
        sv.save(f"fig_wrapper_curve_{k}", fig)


def fig_feature_ranking(sv, res_dir, tasks, topk=15):
    for k in tasks:
        sc = _read(res_dir, "sel_stage1", f"_{k}")
        if sc is None:
            continue
        sc = sc.head(topk)
        fig, ax = plt.subplots(figsize=(6.4, 3.1))
        ypos = np.arange(len(sc))[::-1]
        ax.barh(ypos + 0.26, sc["pearson"].values, height=0.25,
                color=ACCENT3, label="|Pearson r|")
        ax.barh(ypos, sc["spearman"].values, height=0.25, color=GREEN,
                label="|Spearman $\\rho$|")
        ax.barh(ypos - 0.26, sc["mutual_info"].values / max(
            1e-9, sc["mutual_info"].max()), height=0.25, color=ACCENT2,
            label="MI (normalised)")
        ax.set_yticks(ypos)
        ax.set_yticklabels(sc["feature"], fontsize=6.5)
        ax.set_xlabel("screening score", fontsize=7.5)
        ax.legend(fontsize=6.2, ncol=3, frameon=False, loc="upper center",
                  bbox_to_anchor=(0.5, -0.14))
        ax.set_title(f"{DATASET_LABEL[k]} \u2014 Stage-1 filter scores "
                     f"(top {topk})", fontsize=8.5)
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        sv.save(f"fig_feature_ranking_{k}", fig)


# ---------------------------------------------------------------------------
def _beeswarm(ax, S, X, names, top=14):
    order = np.argsort(-np.abs(S).mean(0))[:top][::-1]
    rng = np.random.default_rng(0)
    vmax = np.abs(S[:, order]).max() or 1.0
    for i, j in enumerate(order):
        col = X[:, j]
        c = (col - col.min()) / (np.ptp(col) or 1.0)
        y = i + rng.uniform(-0.26, 0.26, size=len(S))
        sc = ax.scatter(S[:, j], y, c=c, cmap="RdBu_r", vmin=0, vmax=1,
                        s=5, edgecolors="none")
    ax.axvline(0, color="k", lw=0.7)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([names[j] for j in order], fontsize=6.2)
    ax.set_xlim(-1.08 * vmax, 1.08 * vmax)
    ax.set_xlabel("SHAP value (effect on predicted CO$_2$)", fontsize=7.5)
    return sc, [names[j] for j in order]


def fig_shap(sv, art_dir, res_dir, tasks, top=14):
    for k in tasks:
        p = os.path.join(art_dir, f"shap_{k}.npy")
        px = os.path.join(art_dir, f"shapX_{k}.npy")
        if not (os.path.exists(p) and os.path.exists(px)):
            continue
        S, X = np.load(p), np.load(px)
        names = pd.read_csv(os.path.join(art_dir, f"shapfeat_{k}.csv"),
                            header=None)[0].tolist()
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        sc, lab = _beeswarm(ax, S, X, names, top=top)
        ax.set_title(f"{DATASET_LABEL[k]} — SHAP beeswarm (top {top})",
                     fontsize=9)
        cb = fig.colorbar(sc, ax=ax, fraction=0.035, pad=0.02)
        cb.set_label("normalised feature value", fontsize=7)
        fig.tight_layout()
        sv.save(f"fig_shap_beeswarm_{k}", fig)

        sh = _read(res_dir, "shap_summary", f"_{k}")
        if sh is None:
            continue
        t = sh.head(top)[::-1]
        fig, ax = plt.subplots(figsize=(6.4, 3.2))
        b = ax.barh(t["feature"], t["mean_abs_shap"],
                    color=np.where(t["shap_sign"] >= 0, ACCENT3, ACCENT2))
        ax.set_xscale("log")
        ax.set_xlabel("mean |SHAP| (log scale)", fontsize=7.5)
        ax.tick_params(axis="y", labelsize=6.2)
        ax.set_title(f"{DATASET_LABEL[k]} — global feature attribution",
                     fontsize=9)
        fig.tight_layout()
        sv.save(f"fig_shap_bar_{k}", fig)


def fig_importance(sv, res_dir, tasks, top=14):
    for k in tasks:
        im = _read(res_dir, "importance", f"_{k}")
        if im is None:
            continue
        t = im.head(top)[::-1]
        fig, ax = plt.subplots(figsize=(6.4, 3.2))
        ax.barh(t["feature"], t["perm_importance_rmse"],
                xerr=t["perm_importance_std"], color=ACCENT, alpha=0.85,
                error_kw=dict(lw=0.6))
        ax.set_xlabel("permutation importance ($\\Delta$RMSE, log scale)",
                      fontsize=7.5)
        ax.set_xscale("symlog", linthresh=1e-4)
        ax.tick_params(axis="y", labelsize=6.2)
        ax.set_title(f"{DATASET_LABEL[k]} — permutation importance", fontsize=9)
        fig.tight_layout()
        sv.save(f"fig_permutation_importance_{k}", fig)


def fig_pdp(sv, res_dir, tasks, n=4):
    for k in tasks:
        d = _json(res_dir, f"pdp_{k}")
        if not d:
            continue
        keys = list(d.keys())[:n]
        if not keys:
            continue
        fig, axes = plt.subplots(1, len(keys), figsize=(7.0, 2.3),
                                 sharex=False)
        if len(keys) == 1:
            axes = [axes]
        for ax, f in zip(axes, keys):
            v = d[f]
            ax.plot(v["axis"], v["curve"], color=ACCENT, lw=1.4)
            ax.set_xlabel(f, fontsize=6.5)
            ax.tick_params(axis="x", labelsize=6.5, rotation=30)
            ax.tick_params(axis="y", labelsize=6.5)
        fig.suptitle(f"{DATASET_LABEL[k]} — partial dependence of predicted "
                     "CO$_2$ on top drivers", fontsize=9)
        fig.tight_layout(rect=[0, 0, 1, 0.9])
        sv.save(f"fig_pdp_{k}", fig)


def fig_stability(sv, res_dir, tasks, top=12):
    fig, axes = plt.subplots(1, min(2, len(tasks)), figsize=(7.0, 2.7))
    if len(tasks) == 1:
        axes = [axes]
    for ax, k in zip(axes, tasks[:2]):
        st = _read(res_dir, "stability", f"_{k}")
        if st is None:
            continue
        t = st.sort_values("selection_frequency", ascending=False).head(top)
        b = ax.bar(range(len(t)), t["selection_frequency"], color=GREEN)
        ax.bar_label(b, fmt="%.2f", fontsize=6.5)
        ax.set_xticks(range(len(t)))
        ax.set_xticklabels(t["feature"], rotation=90, fontsize=6)
        j = _json(res_dir, f"stability_{k}") or {}
        ax.set_title(f"{DATASET_LABEL[k]}  (fold Jaccard "
                     f"{j.get('jaccard', float('nan')):.3f})", fontsize=8)
        ax.set_ylabel("selection frequency", fontsize=7.5)
        ax.set_ylim(0, 1.05)
    fig.tight_layout()
    sv.save("fig_selection_stability", fig)


# ---------------------------------------------------------------------------
def fig_predictions(sv, res_dir, tasks):
    for k in tasks:
        pr = _json(res_dir, f"preds_{k}")
        if not pr:
            continue
        import sys
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from co2ml import features as FE
        F = FE.build_frame(k)
        names = list(pr.keys())
        ncol = min(4, len(names))
        nrow = int(np.ceil(len(names) / ncol))
        fig, axes = plt.subplots(nrow, ncol,
                                 figsize=(7.0, 2.1 * nrow), squeeze=False)
        for ax, nm in zip(axes.ravel(), names):
            idx = np.asarray(pr[nm]["idx"], int)
            p = np.asarray(pr[nm]["pred"], float)
            y = F.iloc[idx]["__y__"].to_numpy(float)
            lo = min(y.min(), p.min())
            hi = max(y.max(), p.max())
            ax.scatter(y, p, s=4, alpha=0.4, color=ACCENT3,
                       edgecolors="none")
            ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
            r2 = 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)
            rmse = float(np.sqrt(np.mean((y - p) ** 2)))
            ax.set_title(f"{MODEL_LABEL.get(nm, nm)}  $R^2$={r2:.3f}",
                         fontsize=7.5)
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.set_xlabel("actual", fontsize=6.5)
            ax.set_ylabel("predicted", fontsize=6.5)
            ax.tick_params(labelsize=6)
            ax.text(0.03, 0.95, f"RMSE {rmse:.3g}", transform=ax.transAxes,
                    fontsize=6.2, va="top", color=ACCENT2)
        for ax in axes.ravel()[len(names):]:
            ax.set_visible(False)
        fig.suptitle(f"{DATASET_LABEL[k]} — predicted vs actual CO$_2$ "
                     "(temporal hold-out)", fontsize=9)
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        sv.save(f"fig_pred_vs_actual_{k}", fig)


def fig_residual_diagnostics(sv, res_dir, tasks, best_only=True):
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from co2ml import analysis as AN, features as FE
    for k in tasks:
        pr = _json(res_dir, f"preds_{k}")
        if not pr:
            continue
        dg = _read(res_dir, "diagnostics", f"_{k}")
        names = list(pr.keys())
        if best_only and len(names) > 1:
            best = dg.sort_values("rmse").iloc[0]["model"]
            names = [best]
        for nm in names:
            idx = np.asarray(pr[nm]["idx"], int)
            F = FE.build_frame(k)
            y = F.iloc[idx]["__y__"].to_numpy(float)
            p = np.asarray(pr[nm]["pred"], float)
            r = y - p
            fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.6))
            ax = axes[0, 0]
            ax.hist(r, bins=60, color=ACCENT3)
            ax.set_title("residual histogram", fontsize=8)
            ax.set_xlabel("residual", fontsize=7)
            ax.set_ylabel("count", fontsize=7)
            ax = axes[0, 1]
            th, sm = AN.qq_points(y, p)
            ax.plot(th, sm, ".", ms=2.5, color=ACCENT)
            lim = [min(th.min(), sm.min()), max(th.max(), sm.max())]
            ax.plot(lim, lim, "k--", lw=0.8)
            ax.set_title("normal Q–Q", fontsize=8)
            ax.set_xlabel("theoretical quantile", fontsize=7)
            ax.set_ylabel("sample quantile", fontsize=7)
            ax = axes[1, 0]
            e, t, rv = AN.pp_points(y, p)
            ax.plot(t, e, "-", color=ACCENT2, lw=1.4)
            ax.plot([0, 1], [0, 1], "k--", lw=0.8)
            ax.set_title("P–P plot (residual normality)", fontsize=8)
            ax.set_xlabel("expected cumulative prob.", fontsize=7)
            ax.set_ylabel("observed cumulative prob.", fontsize=7)
            ax = axes[1, 1]
            ax.scatter(p, r, s=3, alpha=0.35, color=GREEN, edgecolors="none")
            ax.axhline(0, color="k", lw=0.8)
            o = np.argsort(p)
            w = max(50, len(p) // 40)
            ax.plot(p[o][::w], pd.Series(r[o]).rolling(w, min_periods=1).mean()[::w],
                    color=ACCENT2, lw=1.3)
            ax.set_title("residuals vs prediction", fontsize=8)
            ax.set_xlabel("predicted", fontsize=7)
            ax.set_ylabel("residual", fontsize=7)
            row = dg[dg.model == nm].iloc[0] if dg is not None else None
            if row is not None:
                fig.suptitle(
                    f"{DATASET_LABEL[k]} — {MODEL_LABEL.get(nm, nm)} residual "
                    f"analysis   (skew {row['resid_skew']:.2f}, "
                    f"DW {row['durbin_watson']:.2f})", fontsize=9.5)
            fig.tight_layout(rect=[0, 0, 1, 0.94])
            sv.save(f"fig_residuals_{k}_{nm}", fig)
            if best_only:
                fig.savefig(os.path.join(sv.f, f"fig_residuals_{k}_best.pdf"))
                fig.savefig(os.path.join(sv.p, f"fig_residuals_{k}_best.png"),
                            dpi=sv.dpi)


def fig_error_by_band(sv, res_dir, tasks):
    for k in tasks:
        pr = _json(res_dir, f"preds_{k}")
        if not pr:
            continue
        rows = []
        for nm in pr:
            b = _read(res_dir, "error_by_band", f"_{k}_{nm}")
            if b is None:
                continue
            rows.append(b.assign(model=nm))
        if not rows:
            continue
        df = pd.concat(rows, ignore_index=True)
        fig, ax = plt.subplots(figsize=(6.2, 2.6))
        piv = df.pivot_table(index="band", columns="model", values="RMSE")
        piv = piv[[c for c in piv.columns if c in MODEL_LABEL]]
        piv.plot(kind="bar", ax=ax, color=ACCENT3, rot=0, width=0.8, lw=0.4)
        ax.set_ylabel("RMSE", fontsize=7.5)
        ax.set_xlabel("actual-value quintile band", fontsize=7.5)
        ax.set_title(f"{DATASET_LABEL[k]} — error stratification", fontsize=9)
        ax.legend(fontsize=6.2, ncol=min(7, len(piv.columns)),
                  loc="upper center", bbox_to_anchor=(0.5, -0.14))
        fig.tight_layout()
        sv.save(f"fig_error_by_band_{k}", fig)


def fig_confusion(sv, res_dir, tasks, models=("lightgbm", "svr", "ridge")):
    for k in tasks:
        # the panel must show the methods that actually compete on this
        # benchmark, so the ranking comes from the SOTA artefact rather than
        # from a fixed model list that ignores which learner won
        so = _read(res_dir, "sota", f"_{k}")
        ranked = (so.sort_values("rmse")["model"].astype(str).tolist()
                  if so is not None and "model" in so.columns
                  else [str(m) for m in models])
        sel = [m for m in ranked
               if _read(res_dir, "confusion_norm", f"_{k}_{m}") is not None][:3]
        if not sel:
            continue
        fig, axes = plt.subplots(1, len(sel),
                                 figsize=(2.5 * len(sel) + 1.2, 2.6))
        if len(sel) == 1:
            axes = [axes]
        for ax, m in zip(axes, sel):
            cmn = _read(res_dir, "confusion_norm", f"_{k}_{m}")
            cm = _read(res_dir, "confusion", f"_{k}_{m}")
            Z = cmn.set_index(cmn.columns[0]).iloc[:, 1:].astype(float).values
            im = ax.imshow(Z, cmap="Blues", vmin=0, vmax=1)
            # a hold-out block whose quintiles are not all populated yields a
            # matrix smaller than 5x5, so the geometry follows the artefact
            nb = int(min(Z.shape))
            lab = ["Low", "L-Mid", "Mid", "U-Mid", "High"][:nb]
            ax.set_xticks(range(nb))
            ax.set_yticks(range(nb))
            ax.set_xticklabels(lab, fontsize=6)
            ax.set_yticklabels(lab, fontsize=6)
            ax.set_xlabel("predicted band", fontsize=7)
            ax.set_ylabel("actual band", fontsize=7)
            dg = cm.set_index(cm.columns[0]).iloc[:, 1:]
            dgz = dg.values.astype(float)
            for i in range(nb):
                for j in range(nb):
                    ax.text(j, i, f"{Z[i, j]:.2f}\n{int(dgz[i, j])}",
                            ha="center", va="center", fontsize=4.6,
                            color="black" if Z[i, j] < 0.6 else "white")
            ax.set_title(f"{MODEL_LABEL.get(m, m)}", fontsize=8)
        fig.suptitle(f"{DATASET_LABEL[k]} — quintile-band concordance "
                     "(probability / raw count)", fontsize=9)
        fig.tight_layout(rect=[0, 0, 1, 0.92])
        sv.save(f"fig_confusion_{k}", fig)


# ---------------------------------------------------------------------------
def fig_forecast_tracks(sv, res_dir, tasks, npts=240):
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from co2ml import features as FE
    for k in tasks:
        pr = _json(res_dir, f"preds_{k}")
        if not pr or "lightgbm" not in pr:
            continue
        dg = _read(res_dir, "diagnostics", f"_{k}")
        best = (dg.sort_values("rmse").iloc[0]["model"] if dg is not None
                else "lightgbm")
        F = FE.build_frame(k)
        idx = np.asarray(pr[best]["idx"], int)
        y = F.iloc[idx]["__y__"].to_numpy(float)
        p = np.asarray(pr[best]["pred"], float)
        sl = slice(max(0, len(y) - npts), len(y))
        fig, ax = plt.subplots(figsize=(7.0, 2.4))
        ax.plot(y[sl], label="actual CO$_2$", color=ACCENT, lw=1.2)
        ax.plot(p[sl], label=f"forecast ({MODEL_LABEL.get(best, best)})",
                color=ACCENT2, lw=1.0, alpha=0.9)
        ax.fill_between(np.arange(sl.start, len(y)),
                        p[sl] - (y[sl] - p[sl]).std(),
                        p[sl] + (y[sl] - p[sl]).std(),
                        color=ACCENT2, alpha=0.12, label="$\\pm1\\sigma$ error band")
        ax.set_xlabel("test-step index (hold-out tail)", fontsize=7.5)
        ax.set_ylabel(F.attrs["units"], fontsize=7.5)
        ax.legend(fontsize=6.5, ncol=3)
        ax.set_title(f"{DATASET_LABEL[k]} — out-of-sample forecast track",
                     fontsize=9)
        fig.tight_layout()
        sv.save(f"fig_forecast_track_{k}", fig)


def fig_prediction_intervals(sv, res_dir, tasks, npts=200):
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from co2ml import analysis as AN, features as FE
    for k in tasks:
        pr = _json(res_dir, f"preds_{k}")
        dg = _read(res_dir, "diagnostics", f"_{k}")
        if not pr or dg is None:
            continue
        best = dg.sort_values("rmse").iloc[0]["model"]
        if best not in pr:
            continue
        F = FE.build_frame(k)
        tr, te = FE.holdout_split(F)
        ytr = F.iloc[tr]["__y__"].to_numpy(float)
        yte = F.iloc[te]["__y__"].to_numpy(float)
        p = np.asarray(pr[best]["pred"], float)
        half = float(dg[dg.model == best]["pi_halfwidth"].iloc[0])
        sl = slice(max(0, len(p) - npts), len(p))
        x = np.arange(sl.start, len(p))
        fig, ax = plt.subplots(figsize=(7.0, 2.3))
        ax.plot(x, yte[sl], color=ACCENT, lw=1.0, label="actual")
        ax.plot(x, p[sl], color=ACCENT2, lw=0.9, label="forecast")
        ax.fill_between(x, p[sl] - half, p[sl] + half, color="#f2c9c4",
                        alpha=0.65, label="90 % conformal interval")
        cov = float(dg[dg.model == best]["pi_coverage"].iloc[0])
        ax.set_title(f"{DATASET_LABEL[k]} — prediction interval coverage "
                     f"{100*cov:.1f} % (nominal 90 %)", fontsize=9)
        ax.set_xlabel("test-step index", fontsize=7.5)
        ax.set_ylabel(F.attrs["units"], fontsize=7.5)
        ax.legend(fontsize=6.5, ncol=3)
        fig.tight_layout()
        sv.save(f"fig_pred_intervals_{k}", fig)


# ---------------------------------------------------------------------------
def fig_sample_cases(sv, res_dir, tasks, models=("lightgbm",)):
    """Five representative per-dataset cases rendered as verification cards."""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from co2ml import features as FE
    for k in tasks:
        smp = _read(res_dir, "samples", f"_{k}")
        pr = _json(res_dir, f"preds_{k}")
        if smp is None or pr is None:
            continue
        dg = _read(res_dir, "diagnostics", f"_{k}")
        best = dg.sort_values("rmse").iloc[0]["model"] if dg is not None else "lightgbm"
        if best not in pr:
            best = list(pr.keys())[0]
        idx = np.asarray(pr[best]["idx"], int)
        pos = {int(r): i for i, r in enumerate(idx)}
        F = FE.build_frame(k)
        sel = _json(res_dir, f"sel_summary_{k}") or {}
        key_feats = (sel.get("selected") or [])[:3]
        rows = smp[smp.model == best].head(5)
        fig, axes = plt.subplots(1, 5, figsize=(7.0, 2.5))
        for ax, (_, r) in zip(axes, rows.iterrows()):
            i = pos.get(int(r["row"]))
            if i is None:
                ax.set_visible(False)
                continue
            y = float(F.iloc[int(r["row"])]["__y__"])
            p = float(pr[best]["pred"][i])
            band = int(r["band"])
            _cut = np.quantile(F.iloc[idx]["__y__"].to_numpy(float),
                               [.2, .4, .6, .8])
            if p < 0:
                # a negative emission rate lies outside the physical domain, so
                # its quintile position carries no information; quoting
                # "correct band" for it would flatter the model unfairly
                verdict, ok = "NON-PHYSICAL", False
            else:
                ok = int(np.digitize(p, _cut)) == band
                verdict = "CORRECT BAND" if ok else "BAND SHIFT"
            ax.bar(["actual", "pred"], [y, p],
                   color=[ACCENT, ACCENT2 if not ok else GREEN], width=0.55)
            ax.set_title(f"case {int(r['row'])}\n{verdict}", fontsize=6.5,
                         color="#333")
            top = max(y, p, 0.0)
            bot = min(y, p, 0.0)
            span = (top - bot) or abs(top) or 1.0
            for j, v in enumerate([y, p]):
                ax.text(j, v, f"{v:.3g}", ha="center",
                        va="bottom" if v >= bot else "top", fontsize=5.8)
            # the view has to contain both bars: clipping a negative prediction
            # at y=0 instead makes the patch extent astronomically large
            ax.set_ylim(bot - 0.12 * span, top + 0.18 * span)
            if bot < 0:
                ax.axhline(0, color="#888888", lw=0.6)
            ax.tick_params(labelsize=5.8)
            ax.set_xlabel(f"rel. err. {r['rel_err_pct']:+.2f} %", fontsize=5.8)
        fig.suptitle(f"{DATASET_LABEL[k]} — five real sample instances with "
                     f"{MODEL_LABEL.get(best, best)} band classification",
                     fontsize=9)
        fig.tight_layout(rect=[0, 0, 1, 0.9])
        sv.save(f"fig_sample_cases_{k}", fig)


def fig_sample_record_cards(sv, res_dir, tasks, n=5):
    """Tabular 'record cards' of five real rows: inputs, target, prediction."""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from co2ml import features as FE
    for k in tasks:
        pr = _json(res_dir, f"preds_{k}")
        if not pr:
            continue
        dg = _read(res_dir, "diagnostics", f"_{k}")
        best = (dg.sort_values("rmse").iloc[0]["model"] if dg is not None
                else "lightgbm")
        if best not in pr:
            best = list(pr.keys())[0]
        idx = np.asarray(pr[best]["idx"], int)
        pos = {int(r): i for i, r in enumerate(idx)}
        F = FE.build_frame(k)
        sel = (_json(res_dir, f"sel_summary_{k}") or {}).get("selected") or []
        show = [c for c in sel if c in F.columns][:5]
        if not show:
            show = list(F.attrs["features"])[:5]
        pick = np.linspace(0, len(idx) - 1, n).astype(int)
        cell = []
        for q in pick:
            r = idx[q]
            vals = [f"{float(F.iloc[r][c]):.3g}" for c in show]
            y = float(F.iloc[r]["__y__"])
            p = float(pr[best]["pred"][q])
            band = int(np.digitize(y, np.quantile(
                F.iloc[idx]["__y__"].to_numpy(float), [.2, .4, .6, .8])))
            # a negative prediction has no band: report it as non-physical
            # instead of scoring its position against the quintiles
            pb = -1 if p < 0 else int(np.digitize(p, np.quantile(
                F.iloc[idx]["__y__"].to_numpy(float), [.2, .4, .6, .8])))
            cell.append([f"row {r}"] + vals + [f"{y:.4g}", f"{p:.4g}",
                                                f"{F.attrs['units'].split()[0]}"
                                                f" band {band}->{pb}",
                                                "non-physical" if pb < 0 else
                                                ("match" if band == pb
                                                 else "shift")])
        header = ["instance"] + show + ["actual CO$_2$", "predicted",
                                        "band", "verdict"]
        fig, ax = plt.subplots(figsize=(7.0, 0.42 * n + 0.9))
        ax.axis("off")
        tbl = ax.table(cellText=cell, colLabels=header, loc="center",
                       cellLoc="center")
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(5.6)
        tbl.scale(1.0, 1.45)
        for (rr, cc), el in tbl.get_celld().items():
            el.set_edgecolor("#cfcfcf")
            if rr == 0:
                el.set_facecolor("#dce6f2")
                el.set_text_props(fontweight="bold")
            if cc == len(header) - 1 and rr > 0:
                el.set_facecolor("#e2f0d9" if el.get_text().get_text() == "match"
                                 else "#fbe5d6")
        ax.set_title(f"{DATASET_LABEL[k]} — five real records, inputs and "
                     f"{MODEL_LABEL.get(best, best)} verdict", fontsize=8.5,
                     pad=6)
        fig.tight_layout()
        sv.save(f"fig_sample_records_{k}", fig)


# ---------------------------------------------------------------------------
def fig_ablation(sv, res_dir, tasks):
    parts = [_read(res_dir, "ablation_pipeline", f"_{t}") for t in tasks]
    parts = [x for x in parts if x is not None]
    if not parts:
        return
    ab = pd.concat(parts, ignore_index=True).dropna(subset=["rmse"])
    order = ["none", "filter", "fw", "fe", "full"]
    names = {"none": "no selection", "filter": "S1 filter",
             "fw": "S1+S2 wrapper", "fe": "S1+S3 embedded",
             "full": "S1+S2+S3 (ours)"}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=False)
    for ax, mn in zip(axes, sorted(ab.model.unique())):
        d = ab[ab.model == mn]
        piv = d.pivot_table(index="variant", columns="dataset", values="rmse")
        piv = piv.reindex([o for o in order if o in piv.index])
        piv.rename(index=names).plot(kind="bar", ax=ax, rot=0, width=0.8,
                                     lw=0.4, color=ACCENT3)
        ax.set_ylabel("RMSE", fontsize=7.5)
        ax.set_xlabel("selection variant", fontsize=7.5)
        ax.set_title(mn, fontsize=8.5)
        ax.tick_params(labelsize=6.5)
        ax.legend(fontsize=6)
    fig.suptitle("Pipeline ablation — effect of the selection stages",
                 fontsize=9.5)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    sv.save("fig_ablation_pipeline", fig)


def fig_ablation_hp(sv, res_dir, tasks):
    parts = [_read(res_dir, "ablation_hp", f"_{t}") for t in tasks]
    parts = [x for x in parts if x is not None]
    if not parts:
        return
    hp = pd.concat(parts, ignore_index=True).dropna(subset=["rmse"])
    lv = {0: "H1 defaults", 1: "H2 capacity", 2: "H3 + reg.",
          3: "H4 full search"}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for ax, mn in zip(axes, sorted(hp.model.unique())[:2]):
        d = hp[hp.model == mn]
        piv = d.pivot_table(index="level", columns="dataset", values="rmse")
        piv.index = [lv.get(i, str(i)) for i in piv.index]
        piv.plot(kind="bar", ax=ax, rot=0, width=0.8, lw=0.4, color=ACCENT2)
        ax.set_ylabel("RMSE", fontsize=7.5)
        ax.set_title(f"hyper-parameter ablation: {mn}", fontsize=8.5)
        ax.tick_params(labelsize=6.5)
        ax.legend(fontsize=6)
    fig.tight_layout()
    sv.save("fig_ablation_hp", fig)


def fig_runtime(sv, res_dir, tasks):
    """Training / inference cost and accuracy trade-off."""
    _parts = []
    for k in tasks:
        _d = _read(res_dir, "sota", f"_{k}")
        if _d is not None and len(_d):
            if "dataset" not in _d.columns:
                _d = _d.copy()
                _d["dataset"] = k
            _parts.append(_d)
    all_sota = pd.concat(_parts, ignore_index=True)
    if not len(all_sota):
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    ax = axes[0]
    g = all_sota.groupby("model")[["train_s", "predict_s"]].mean()
    g = g.reindex(g["train_s"].sort_values().index)
    ypos = np.arange(len(g))
    ax.barh(ypos + 0.2, g["train_s"], height=0.38, color=ACCENT,
            label="training /s")
    ax.barh(ypos - 0.2, g["predict_s"], height=0.38, color=ACCENT3,
            label="inference /s")
    ax.set_xscale("log")
    ax.set_yticks(ypos)
    ax.set_yticklabels([MODEL_LABEL.get(m, m) for m in g.index], fontsize=7)
    ax.set_xlabel("wall-clock seconds (log scale)", fontsize=7.5)
    ax.legend(fontsize=6.5, loc="lower right")
    ax.set_title("mean training / inference cost", fontsize=8.5)
    ax = axes[1]
    for k in tasks:
        d = all_sota[all_sota.dataset == k]
        ax.scatter(d["train_s"], d["rmse"], s=22, label=DATASET_LABEL[k],
                   alpha=0.85)
        for _, r in d.iterrows():
            ax.annotate(MODEL_LABEL.get(r["model"], r["model"]),
                        (r["train_s"], r["rmse"]), fontsize=5.4,
                        xytext=(2, 2), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("training time (s, log)", fontsize=7.5)
    ax.set_ylabel("RMSE (normalised units)", fontsize=7.5)
    ax.set_title("accuracy vs computational cost", fontsize=8.5)
    ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    sv.save("fig_runtime_comparison", fig)


def fig_runtime_pareto(sv, res_dir, tasks):
    """Accuracy-cost frontier on the log scale."""
    parts = []
    for k in tasks:
        d0 = _read(res_dir, "sota", f"_{k}")
        if d0 is not None and len(d0):
            if "dataset" not in d0.columns:
                d0 = d0.copy()
                d0["dataset"] = k
            parts.append(d0)
    if not parts:
        return
    d = pd.concat(parts, ignore_index=True)
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    mk = {"D1_CCPP": "o", "D2_GT": "s", "D3_IND": "^", "D4_PLANT": "D"}
    for k in tasks:
        dd = d[d.dataset == k]
        ax.scatter(dd["train_s"].clip(lower=1e-3), dd["rmse"],
                   marker=mk.get(k, "o"), s=26, label=DATASET_LABEL[k],
                   alpha=0.9, edgecolors="none")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("training time per fold (s, log)", fontsize=7.5)
    ax.set_ylabel("RMSE (normalised, log)", fontsize=7.5)
    ax.legend(fontsize=5.8, ncol=2)
    ax.set_title("accuracy / cost frontier", fontsize=8.5)
    fig.tight_layout()
    sv.save("fig_runtime_pareto", fig)


def fig_model_comparison(sv, res_dir, tasks):
    rows = []
    for k in tasks:
        d = _read(res_dir, "sota", f"_{k}")
        r = _read(res_dir, "references", f"_{k}")
        if d is None:
            continue
        rows.append(d.assign(dataset=k))
        if r is not None:
            rows.append(r.assign(dataset=k))
    if not rows:
        return
    df = pd.concat(rows, ignore_index=True)
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.6))
    for ax, k in zip(axes.ravel(), tasks):
        d = df[df.dataset == k].sort_values("rmse")
        lab = [MODEL_LABEL.get(m, m) for m in d.model]
        b = ax.barh(range(len(d)), d["rmse"], color=ACCENT3)
        ax.bar_label(b, fmt="%.3f", fontsize=6)
        ax.set_yticks(range(len(d)))
        ax.set_yticklabels(lab, fontsize=6.8)
        ax.invert_yaxis()
        ax.set_xlabel("RMSE (test)", fontsize=7)
        ax.set_title(DATASET_LABEL[k], fontsize=8.5)
    fig.suptitle("Per-model RMSE on the held-out block (all benchmarks)",
                 fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    sv.save("fig_model_comparison_rmse", fig)

    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    piv = df.pivot_table(index="model", columns="dataset", values="r2")
    piv = piv.reindex(columns=[k for k in tasks if k in piv.columns])
    piv.index = [MODEL_LABEL.get(m, m) for m in piv.index]
    piv.plot(kind="bar", ax=ax, rot=0, width=0.85, lw=0.4)
    ax.set_ylabel("$R^2$ (test)", fontsize=7.5)
    ax.set_title("Explanatory power across benchmarks", fontsize=9)
    ax.tick_params(labelsize=6.5)
    ax.legend(fontsize=6.2, ncol=4)
    ax.axhline(0, color="k", lw=0.6)
    fig.tight_layout()
    sv.save("fig_model_comparison_r2", fig)


# ---------------------------------------------------------------------------
def _safe(name, *a, **kw):
    """Run one figure builder, skipping it when its inputs are missing.

    Figures are produced in one process over four benchmarks, and several
    builders materialise the engineered frame of a benchmark; without an
    explicit release the run accumulates those frames and dies in
    ``std::bad_alloc`` on the last figures of the list, so the allocator and
    the matplotlib figure registry are both cleared around every builder.
    """
    import gc
    try:
        globals()[name](*a, **kw)
    except Exception as exc:            # partial runs must not abort
        print(f"[figures] skip {name}: {type(exc).__name__}: {exc}", flush=True)
        return None
    finally:
        plt.close("all")
        gc.collect()


def make_all(root, tasks, dpi=600, png=True, include_raw=False):
    res = os.path.join(root, "results")
    art = os.path.join(root, "artifacts")
    fig_dir = os.path.join(root, "figures")
    png_dir = fig_dir if png else os.path.join(root, "_no_png")
    sv = Saver(fig_dir, png_dir, dpi)
    _safe("fig_frameworkOverview", sv)
    if include_raw:
        _safe("fig_target_distributions", sv, res, tasks)
    _safe("fig_selection_funnel", sv, res, tasks)
    for k in tasks:
        _safe("fig_wrapper_curve", sv, res, [k])
        _safe("fig_feature_ranking", sv, res, [k])
    _safe("fig_shap", sv, art, res, tasks)
    _safe("fig_importance", sv, res, tasks)
    for k in tasks:
        _safe("fig_pdp", sv, res, [k])
        _safe("fig_correlation_heatmaps", sv, res, [k])
    _safe("fig_stability", sv, res, tasks)
    _safe("fig_predictions", sv, res, tasks)
    _safe("fig_residual_diagnostics", sv, res, tasks)
    _safe("fig_error_by_band", sv, res, tasks)
    _safe("fig_confusion", sv, res, tasks)
    _safe("fig_forecast_tracks", sv, res, [k for k in tasks
                                          if k != "D1_CCPP"])
    _safe("fig_prediction_intervals", sv, res, tasks)
    _safe("fig_sample_cases", sv, res, tasks)
    _safe("fig_sample_record_cards", sv, res, tasks)
    _safe("fig_ablation", sv, res, tasks)
    _safe("fig_ablation_hp", sv, res, tasks)
    _safe("fig_runtime", sv, res, tasks)
    _safe("fig_runtime_pareto", sv, res, tasks)
    _safe("fig_model_comparison", sv, res, tasks)
    print(f"[figures] {len(sv.made)} figures -> {fig_dir}", flush=True)
    return sv.made
