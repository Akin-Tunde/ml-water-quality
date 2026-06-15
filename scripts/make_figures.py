"""Generate all repo figures (300 dpi, labeled, serif, jet-free).

Satellite figures use the demo-mode synthetic monthly fields; every figure
carries the (demo) flag in its filename and caption. In-situ figures use the
real Kaggle potability results.

Outputs to figures/:
    feature_distributions.png      log10(chl) by class, TSM vs absorption
    metric_comparison.png          satellite test metrics + in-situ test metrics
    confusion_matrix.png           satellite best model + in-situ best model
    roc_curves.png                 satellite OvR ROC + in-situ ROC
    feature_importance.png         permutation importance, satellite + in-situ
    partial_dependence.png         top-2 satellite features (PDP)
    quality_map_annual_mean.png    annual-mean class map, Nigeria domain
    quality_panel.png              2x2 multi-year June panel
"""
import pathlib
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import style  # noqa: E402  (style module, not the stdlib one)
from load_wq import (CLASS_LABELS, build_base_grid, synthetic_monthly_field)
from style import CALABAR, LAGOS, LAGOS_LAGOON, NIGER_DELTA, NIGERIA, \
    PORT_HARCOURT

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src"))
from ml_water_quality import (FEATURE_COLS, NO_PROXY_FEATURES, TRAIN_YEARS,
                               build_dataset, train_models)

FIG_DIR = pathlib.Path(__file__).resolve().parent.parent / "figures"
FIG_DIR.mkdir(exist_ok=True)
DATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "data"

DEMO_TAG = " (demo)"


def _coastline_paths():
    """Load Natural-Earth-style coastline from pyshp if available."""
    try:
        import shapefile as shp
        candidates = [
            pathlib.Path.home() / "ne_50m_coastline" / "ne_50m_coastline.shp",
            pathlib.Path("/tmp/ne_50m_coastline/ne_50m_coastline.shp"),
        ]
        for c in candidates:
            if c.exists():
                return shp.Reader(str(c))
    except ImportError:
        pass
    return None


def _plot_coastline(ax, color="#333333", lw=0.7):
    reader = _coastline_paths()
    if reader is None:
        return
    for shape in reader.shapes():
        for i in range(len(shape.parts)):
            s = shape.parts[i]
            e = shape.parts[i + 1] if i + 1 < len(shape.parts) else len(shape.points)
            pts = np.array(shape.points[s:e])
            ax.plot(pts[:, 0], pts[:, 1], color=color, lw=lw, zorder=3)


def _annotate_sites(ax):
    ax.plot(*LAGOS_LAGOON, marker="o", ms=9, mec="black", mfc="#ffcc00",
            mew=1.2, zorder=5)
    ax.annotate("Lagos Lagoon", LAGOS_LAGOON, textcoords="offset points",
                xytext=(14, -4), fontsize=9, zorder=5)
    ax.plot(*NIGER_DELTA, marker="s", ms=8, mec="black", mfc="#ff8c00",
            mew=1.2, zorder=5)
    ax.annotate("Niger Delta outflow", NIGER_DELTA, textcoords="offset points",
                xytext=(10, 10), fontsize=9, zorder=5)


def _find_model_key(fitted, model_part):
    """Return the fitted-dict key whose model name starts with model_part."""
    hits = [k for k in fitted if k.startswith(model_part) and "|" in k]
    if not hits:
        raise KeyError(model_part)
    return sorted(hits)[0]


# ---------------------------------------------------------------------------
def make_feature_distributions(df):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    ax = axes[0]
    ok = df["is_valid"]
    for cls in range(3):
        sel = ok & (df["class"] == cls)
        ax.hist(np.log10(df.loc[sel, "chlor_a"]), bins=60, alpha=0.7,
                label=CLASS_LABELS[cls], zorder=2)
    ax.axvline(np.log10(2.0), ls="--", c="k", lw=0.8)
    ax.axvline(np.log10(7.0), ls="--", c="k", lw=0.8)
    ax.text(0.32, 0.93, "oligo\n<2", transform=ax.transAxes, fontsize=8)
    ax.text(0.55, 0.93, "meso\n2–7", transform=ax.transAxes, fontsize=8)
    ax.text(0.82, 0.93, "eutro\n>7", transform=ax.transAxes, fontsize=8)
    ax.set_xlabel("log₁₀ chlorophyll-a (mg m⁻³)")
    ax.set_ylabel("pixel-month count")
    ax.set_title("Chlorophyll-a class separation")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[1]
    sc = ax.scatter(df.loc[ok, "tsm"], df.loc[ok, "absorption_412"],
                    c=np.log10(df.loc[ok, "chlor_a"]), s=6, cmap="viridis",
                    alpha=0.35, zorder=2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("TSM (g m⁻³)")
    ax.set_ylabel("absorption at 412 nm (m⁻¹)")
    ax.set_title("Turbidity–absorption coupling")
    fig.colorbar(sc, ax=ax, label="log₁₀ chlor_a")

    ax = axes[2]
    c = df.loc[ok, "chlor_a"]
    d = df.loc[ok, "dist_from_shore_km"]
    bins = np.linspace(0, 250, 26)
    idx = np.digitize(d, bins)
    med, iqr = [], []
    for b in range(1, len(bins)):
        sel = idx == b
        if sel.sum() > 10:
            med.append(np.median(c[sel]))
            iqr.append(np.subtract(*np.percentile(c[sel], [75, 25])))
    centers = (bins[:-1] + bins[1:]) / 2
    ax.errorbar(centers, med, yerr=iqr, fmt="o-", ms=4, lw=1.4, capsize=2,
                color="#1f77b4", zorder=2)
    ax.set_xlabel("distance from shore (km)")
    ax.set_ylabel("median chlor_a (mg m⁻³)")
    ax.set_title("Offshore gradient (Nigerian coast)")
    for a in axes:
        a.tick_params(axis="y", direction="in")
        a.tick_params(axis="x", direction="in")
    fig.suptitle("Feature distributions — West African domain" + DEMO_TAG,
                 fontsize=12, y=1.02)
    fig.savefig(FIG_DIR / "feature_distributions.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
def make_metric_comparison(sat_table, insitu_table):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    ax = axes[0]
    st = sat_table.copy()
    st["short"] = st["model"].str.replace(r"\s*\(no-proxy\)", "", regex=True)
    models = ["Logistic regression (LR)", "Random forest (RF)",
              "Gradient boosting (HGB)", "MLP baseline (2-layer)"]
    x = np.arange(len(models))
    w = 0.35
    for i, strat in enumerate(["class_weights", "smote"]):
        vals = []
        for m in models:
            np_sub = st.loc[(st["short"] == m) & (st["strategy"] == strat)
                            & st["model"].str.endswith("(no-proxy)")]
            sub = np_sub if len(np_sub) else st.loc[
                (st["short"] == m) & (st["strategy"] == strat)]
            vals.append(float(sub["test_f1"].iloc[0]) if len(sub) else np.nan)
        ax.bar(x + (i - 0.5) * w, vals, w,
               label={"class_weights": "class weights", "smote": "SMOTE"}[strat],
               color=["#1f77b4", "#ff7f0e"][i], zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(["LR", "RF", "HGB", "MLP"], fontsize=10)
    ax.set_ylabel("test F1 (weighted)")
    ax.set_title("Satellite pixel-month classes" + DEMO_TAG)
    ax.set_ylim(0, 1.05)
    ax.axhline(1.0, ls="--", c="#999999", lw=0.7)
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", alpha=0.3, zorder=0)

    ax = axes[1]
    it = insitu_table.copy()
    it["short"] = it["model"]  # in-situ table already uses short names
    for i, strat in enumerate(["class_weights", "smote"]):
        vals = []
        for m in models:
            sub = it.loc[(it["short"] == m) & (it["strategy"] == strat)]
            vals.append(float(sub["f1"].iloc[0]) if len(sub) else np.nan)
        ax.bar(x + (i - 0.5) * w, vals, w,
               label={"class_weights": "class weights", "smote": "SMOTE"}[strat],
               color=["#1f77b4", "#ff7f0e"][i], zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(["LR", "RF", "HGB", "MLP"], fontsize=10)
    ax.set_ylabel("held-out F1 (weighted)")
    ax.set_title("In-situ potability (real labels)")
    ax.set_ylim(0, 0.7)
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", alpha=0.3, zorder=0)
    for a in axes:
        a.tick_params(axis="y", direction="in")
        a.tick_params(axis="x", direction="in")
    fig.suptitle("Metric comparison — class-imbalance strategies",
                 fontsize=12, y=1.02)
    fig.savefig(FIG_DIR / "metric_comparison.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
def make_confusion_matrix(sat_fitted, meta, insitu_cm):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))

    df = meta["df"]
    test = df[meta["test"]].copy()
    model = sat_fitted[_find_model_key(sat_fitted, "Random forest")
                       + "|class_weights"] if _find_model_key(
        sat_fitted, "Random forest") + "|class_weights" in sat_fitted else \
        sat_fitted[_find_model_key(sat_fitted, "Random forest")]
    p = model.predict(test[NO_PROXY_FEATURES].fillna(test[NO_PROXY_FEATURES].median()))
    cm = np.array(pd.crosstab(test["class"], p,
                              rownames=["true"], colnames=["pred"],
                              dropna=False).reindex(index=range(3),
                                                    columns=range(3),
                                                    fill_value=0))

    ax = axes[0]
    im = ax.imshow(cm, cmap="Blues", vmin=0)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    fontsize=10,
                    color="white" if cm[i, j] > cm.max() * 0.6 else "#111111")
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(CLASS_LABELS, fontsize=8, rotation=20,
                       ha="right", rotation_mode="anchor")
    ax.set_yticklabels(CLASS_LABELS, fontsize=8)
    ax.set_xlabel("predicted")
    ax.set_title(f"Satellite classifier (test {TEST_YEARS[0]}–{TEST_YEARS[1]})"
                 + DEMO_TAG)
    fig.colorbar(im, ax=ax, shrink=0.8)

    ax = axes[1]
    im = ax.imshow(insitu_cm, cmap="Blues", vmin=0)
    labels = ["Not potab.", "Potable"]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{insitu_cm[i, j]:,}", ha="center", va="center",
                    fontsize=11,
                    color="white" if insitu_cm[i, j] > insitu_cm.max() * 0.6
                    else "#111111")
    ax.set_xticks(range(2))
    ax.set_yticks(range(2))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("predicted")
    ax.set_title("In-situ potability (held-out 20%)")
    fig.colorbar(im, ax=ax, shrink=0.8)

    fig.suptitle("Confusion matrices — best models", fontsize=12, y=1.02)
    fig.savefig(FIG_DIR / "confusion_matrix.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
def make_roc_curves(sat_fitted, meta, insitu_y_true, insitu_y_score):
    from sklearn.metrics import f1_score, roc_curve

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    df = meta["df"]
    test = df[meta["test"]].copy()
    model = sat_fitted[_find_model_key(sat_fitted, "Random forest")
                       + "|class_weights"] if _find_model_key(
        sat_fitted, "Random forest") + "|class_weights" in sat_fitted else \
        sat_fitted[_find_model_key(sat_fitted, "Random forest")]
    proba = model.predict_proba(test[NO_PROXY_FEATURES]
                                .fillna(test[NO_PROXY_FEATURES].median()))

    ax = axes[0]
    for cls in range(3):
        y_bin = (test["class"] == cls).astype(int)
        fpr, tpr, _ = roc_curve(y_bin, proba[:, cls])
        auc = float(np.trapezoid(tpr, fpr))
        ax.plot(fpr, tpr, lw=1.8,
                label=f"{CLASS_LABELS[cls]} (AUC {auc:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", c="#999999", lw=0.8)
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_title("Satellite classifier OvR ROC" + DEMO_TAG)
    ax.legend(fontsize=8, frameon=False)

    ax = axes[1]
    fpr, tpr, _ = roc_curve(insitu_y_true, insitu_y_score)
    auc = float(np.trapezoid(tpr, fpr))
    ax.plot(fpr, tpr, lw=2, label=f"RF+SMOTE (AUC {auc:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", c="#999999", lw=0.8)
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_title("In-situ potability ROC")
    ax.legend(fontsize=9, frameon=False)

    for a in axes:
        a.set_xlim(0, 1)
        a.set_ylim(0, 1.02)
    fig.suptitle("ROC curves", fontsize=12, y=1.02)
    fig.savefig(FIG_DIR / "roc_curves.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
def make_feature_importance(sat_perm, insitu_perm):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ax = axes[0]
    order = np.argsort(sat_perm["means"])
    names = [sat_perm["names"][i] for i in order]
    vals = [sat_perm["means"][i] for i in order]
    errs = [sat_perm["stds"][i] for i in order]
    ax.barh(names, vals, xerr=errs, color="#1f77b4", capsize=3, zorder=2)
    ax.set_xlabel("drop in test F1 when permuted")
    ax.set_title("Permutation importance — satellite RF" + DEMO_TAG)
    ax.grid(axis="x", alpha=0.3, zorder=0)

    ax = axes[1]
    ip = pd.DataFrame({"name": insitu_perm["names"],
                       "mean": insitu_perm["means"],
                       "std": insitu_perm["stds"]}).sort_values("mean")
    ax.barh(ip["name"], ip["mean"], xerr=ip["std"], color="#2ca02c",
            capsize=3, zorder=2)
    ax.set_xlabel("drop in test F1 when permuted")
    ax.set_title("Permutation importance — in-situ RF")
    ax.grid(axis="x", alpha=0.3, zorder=0)

    fig.suptitle("Feature importance (permutation, 10 repeats)",
                 fontsize=12, y=1.02)
    fig.savefig(FIG_DIR / "feature_importance.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
def make_partial_dependence(sat_fitted, meta):
    """PDP for the two most important non-proxy features."""
    df = meta["df"]
    best = meta["results"].loc[
        meta["results"]["model"].str.contains(r"^Random forest \(RF\)")]
    key = _find_model_key(sat_fitted, "Random forest") + "|class_weights"
    key = key if key in sat_fitted else _find_model_key(sat_fitted, "Random forest")
    model = sat_fitted[key]

    # subsample base rows for tractable memory on 4 GB sandboxes
    test_rows = df[meta["test"]]
    if len(test_rows) > 20000:
        test_rows = test_rows.sample(n=20000, random_state=7, replace=False)
    base = test_rows[NO_PROXY_FEATURES].fillna(
        df[meta["test"]][NO_PROXY_FEATURES].median())
    base_np = base.values

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for ax, feat, title in [
            (axes[0], "dist_from_shore_km",
             "Distance from shore"),
            (axes[1], "log_ratio_443_555",
             "log₁₀(Rrs443 / Rrs555)")]:
        j = base.columns.get_loc(feat)
        xs = np.linspace(base[feat].quantile(0.02), base[feat].quantile(0.98), 60)
        curves = np.zeros((3, len(xs)))
        for k, x in enumerate(xs):
            Xp = base_np.copy()
            Xp[:, j] = x
            curves[:, k] = model.predict_proba(Xp).mean(axis=0)
        for cls in range(3):
            ax.plot(xs, curves[cls], lw=2, label=CLASS_LABELS[cls])
        ax.set_xlabel(title)
        ax.set_ylabel("mean predicted class probability")
        ax.set_title(f"PDP — {title}" + DEMO_TAG)
        ax.legend(fontsize=8, frameon=False)
    fig.suptitle("Partial dependence (test period, forest average)",
                 fontsize=12, y=1.02)
    fig.savefig(FIG_DIR / "partial_dependence.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
def make_quality_map_annual_mean(sat_fitted, meta):
    df = meta["df"]
    lons, lats, lm = meta["lons"], meta["lats"], meta["land"]
    h, w = lm.shape
    # annual mean class for the test period, Nigerian coastal domain
    inside = ((df["lon"] >= NIGERIA["lon_min"]) & (df["lon"] <= NIGERIA["lon_max"]) &
              (df["lat"] >= NIGERIA["lat_min"]) & (df["lat"] <= NIGERIA["lat_max"]))
    df_n = df[inside & meta["test"]].copy()

    best = meta["results"].loc[
        meta["results"]["model"].str.contains(r"^Random forest \(RF\)")]
    key = _find_model_key(sat_fitted, "Random forest") + "|class_weights"
    key = key if key in sat_fitted else _find_model_key(sat_fitted, "Random forest")
    model = sat_fitted[key]

    preds = np.full((h, w), np.nan)
    counts = np.zeros((h, w), int)
    acc = np.zeros((h, w, 3))
    for (yr, mo), g in df_n.groupby(["year", "month"]):
        li = np.searchsorted(lons, g["lon"].values)
        ai = np.searchsorted(lats, g["lat"].values)
        p = model.predict(g[NO_PROXY_FEATURES].fillna(g[NO_PROXY_FEATURES].median()))
        valid = (li >= 0) & (li < w) & (ai >= 0) & (ai < h) & ~lm[ai, li]
        p = p[valid]
        ai, li = ai[valid], li[valid]
        np.add.at(acc, (ai, li, p.astype(int)), 1)
        np.add.at(counts, (ai, li), 1)
    preds = np.nanargmax(acc, axis=2).astype(float)
    preds[counts == 0] = np.nan

    fig, ax = plt.subplots(figsize=(9.5, 7))
    cmap = plt.matplotlib.colors.ListedColormap(["#7fc97f", "#ffff99", "#fd8d3c"])
    im = ax.pcolormesh(lons, lats, preds, cmap=cmap, vmin=0, vmax=2.99,
                       shading="nearest", zorder=1)
    _plot_coastline(ax)
    _annotate_sites(ax)
    ax.set_xlim(NIGERIA["lon_min"] - 0.4, NIGERIA["lon_max"] + 0.4)
    ax.set_ylim(NIGERIA["lat_min"] - 0.5, NIGERIA["lat_max"] + 0.5)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    cb = fig.colorbar(im, ax=ax, ticks=[0.5, 1.5, 2.5], shrink=0.8)
    cb.ax.set_yticklabels(CLASS_LABELS, fontsize=8)
    ax.set_title(f"Mean water-quality class {TEST_YEARS[0]}–{TEST_YEARS[1]} "
                 "(monthly forest predictions)" + DEMO_TAG)
    fig.savefig(FIG_DIR / "quality_map_annual_mean.png")
    plt.close(fig)


def make_quality_panel(sat_fitted, meta):
    df = meta["df"]
    lons, lats, lm = meta["lons"], meta["lats"], meta["land"]
    h, w = lm.shape
    cmap = plt.matplotlib.colors.ListedColormap(["#7fc97f", "#ffff99", "#fd8d3c"])

    def _june_map(yr):
        """June class map for one year; None if no June data."""
        sub = df[(df["year"] == yr) & (df["month"] == 6)]
        if len(sub) == 0:
            return None
        acc2 = np.zeros((h, w, 3))
        cnt2 = np.zeros((h, w), int)
        li = np.searchsorted(lons, sub["lon"].values)
        ai = np.searchsorted(lats, sub["lat"].values)
        p2 = model.predict(sub[NO_PROXY_FEATURES]
                           .fillna(sub[NO_PROXY_FEATURES].median()))
        ok2 = (li >= 0) & (li < w) & (ai >= 0) & (ai < h) & ~lm[ai, li]
        p2 = p2[ok2]
        ai, li = ai[ok2], li[ok2]
        np.add.at(acc2, (ai, li, p2.astype(int)), 1)
        np.add.at(cnt2, (ai, li), 1)
        preds2 = np.nanargmax(acc2, axis=2).astype(float)
        preds2[cnt2 == 0] = np.nan
        return preds2

    key = _find_model_key(sat_fitted, "Random forest") + "|class_weights"
    key = key if key in sat_fitted else _find_model_key(sat_fitted, "Random forest")
    model = sat_fitted[key]

    # pick four June panels spanning train, valid, and test periods
    panel_years = [2018, 2021, 2024, 2025]
    panel_years = [yr for yr in panel_years
                   if len(df[(df["year"] == yr) & (df["month"] == 6)]) > 0]

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.5))
    for ax, yr in zip(axes.flat, panel_years):
        preds2 = _june_map(yr)
        ax.pcolormesh(lons, lats, preds2, cmap=cmap, vmin=0, vmax=2.99,
                      shading="nearest", zorder=1)
        _plot_coastline(ax)
        _annotate_sites(ax)
        ax.set_xlim(NIGERIA["lon_min"] - 0.4, NIGERIA["lon_max"] + 0.4)
        ax.set_ylim(NIGERIA["lat_min"] - 0.5, NIGERIA["lat_max"] + 0.5)
        ax.set_title(f"June {yr}" + DEMO_TAG, fontsize=11)
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
    fig.suptitle("Water-quality class — June maps across years" + DEMO_TAG,
                 fontsize=13, y=1.0)
    fig.savefig(FIG_DIR / "quality_panel.png")
    plt.close(fig)


TEST_YEARS = (2023, 2025)


def main():
    print("[figures] building dataset ...")
    X, y, y_reg, meta = build_dataset(mode="demo", nigerian_only=False)
    ok = meta["df"]["is_valid"]
    meta["df"].loc[ok, "class"] = y[ok]

    print("[figures] training satellite models ...")
    table, fitted = train_models(X, y, y_reg, meta, no_proxy=True)
    fitted_np = dict(fitted)
    table["model"] += " (no-proxy)"
    meta["results"] = table

    print("[figures] loading in-situ results ...")
    insitu = pd.read_csv(DATA_DIR / "insitu_results.csv")
    insitu_cm = np.load(DATA_DIR / "insitu_cm.npy")
    y_true = np.load(DATA_DIR / "insitu_y_true.npy")
    y_score = np.load(DATA_DIR / "insitu_y_score.npy")

    # satellite permutation importance (test period, no-proxy RF)
    print("[figures] permutation importance (satellite) ...")
    df = meta["df"]
    test = df[meta["test"]].copy()
    # stratified subsample for fast, low-variance permutation estimates
    if len(test) > 25000:
        frac = 25000 / len(test)
        test = test.groupby("class", group_keys=False).apply(
            lambda g: g.sample(frac=frac, random_state=7, replace=False))
    model = fitted_np["Random forest (RF)|class_weights"]
    base = test[NO_PROXY_FEATURES].fillna(test[NO_PROXY_FEATURES].median())
    p0 = model.predict(base)
    f1_0 = float(f1_score(test["class"], p0, average="weighted"))
    perm_names, perm_means, perm_stds = [], [], []
    for feat in NO_PROXY_FEATURES:
        drops = []
        for _ in range(5):
            Xp = base.copy()
            Xp[feat] = np.random.permutation(Xp[feat])
            d = f1_0 - float(f1_score(test["class"], model.predict(Xp),
                                      average="weighted"))
            drops.append(d)
        perm_names.append(feat)
        perm_means.append(float(np.mean(drops)))
        perm_stds.append(float(np.std(drops)))
    sat_perm = dict(names=perm_names, means=np.array(perm_means),
                    stds=np.array(perm_stds))

    # in-situ permutation importance from the report already computed
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    from insitu_ml import run_insitu_ml, FEATURES as IN_FEATURES
    insitu_out = run_insitu_ml()
    insitu_perm = dict(names=IN_FEATURES,
                       means=insitu_out["perm"]["means"],
                       stds=insitu_out["perm"]["stds"])

    print("[figures] feature distributions ...")
    make_feature_distributions(meta["df"])
    print("[figures] metric comparison ...")
    make_metric_comparison(table, insitu)
    print("[figures] confusion matrix ...")
    make_confusion_matrix(fitted_np, meta, insitu_cm)
    print("[figures] ROC curves ...")
    make_roc_curves(fitted_np, meta, y_true, y_score)
    print("[figures] feature importance ...")
    make_feature_importance(sat_perm, insitu_perm)
    print("[figures] partial dependence ...")
    make_partial_dependence(fitted_np, meta)
    print("[figures] quality maps ...")
    make_quality_map_annual_mean(fitted_np, meta)
    make_quality_panel(fitted_np, meta)
    print("All figures written to", FIG_DIR)


if __name__ == "__main__":
    main()
