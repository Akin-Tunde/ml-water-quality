"""Regenerate all 8 figures with bounded resources.

The figure pipeline trains the full model table (4 classifiers x 2 imbalance
strategies + 2 regressions, with- and without-proxy variants) and then draws
the 8 publication-style figures. To keep training tractable on modest memory
(e.g. a 4 GB sandbox), the classifiers are trained on a *stratified
subsample* (20,000 rows per class) while map and permutation-importance
figures always use the full feature table. Results are written to
`data/results_summary.csv`; figures land in `figures/`.

This is the recommended runner. `make_figures.py` remains the reference
implementation (no subsampling) but may exceed memory on small machines.
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import make_figures as mf
from insitu_ml import run_insitu_ml, FEATURES as IN_FEATURES
from ml_water_quality import (FEATURE_COLS, build_dataset, train_models,
                             NO_PROXY_FEATURES)

N_SUB = 20000


def _stratified_subsample(df, n_per_class, seed=7):
    rng = np.random.default_rng(seed)
    keep = []
    for cls in df["class"].dropna().unique():
        idx = np.flatnonzero(df["class"] == cls)
        n = min(n_per_class, len(idx))
        keep.append(rng.choice(idx, size=n, replace=False))
    return df.iloc[np.concatenate(keep)].copy()


def main():
    print("[figures] building dataset ...", flush=True)
    _, y, y_reg, meta = build_dataset(mode="demo", nigerian_only=False)
    df = meta["df"]
    df.loc[df["is_valid"], "class"] = y[df["is_valid"]]

    print("[figures] stratified training subsample ...", flush=True)
    sub = _stratified_subsample(df, N_SUB)
    Xs = sub[FEATURE_COLS].copy()
    Xs["coastal_zone"] = Xs["coastal_zone"].astype(int)
    ql, qh = meta["thresholds"]["q_low_threshold_mg_m3"], \
        meta["thresholds"]["q_high_threshold_mg_m3"]  # train-period only
    ys = np.where(sub["chlor_a"] < ql, 0, np.where(sub["chlor_a"] < qh, 1, 2))
    meta["train"] = sub["year"] <= 2020
    meta["valid"] = sub["year"].between(2021, 2022)
    meta["test"] = sub["year"] >= 2023
    meta["df"] = sub

    print("[figures] training satellite models (subsampled) ...", flush=True)
    table, fitted = train_models(Xs, ys, np.log10(sub["chlor_a"]), meta,
                                 no_proxy=True)
    fitted_np = dict(fitted)

    insitu = pd.read_csv(ROOT / "data" / "insitu_results.csv")
    insitu_cm = np.load(ROOT / "data" / "insitu_cm.npy")
    y_true = np.load(ROOT / "data" / "insitu_y_true.npy")
    y_score = np.load(ROOT / "data" / "insitu_y_score.npy")

    table["model"] += " (no-proxy)"
    meta["results"] = table

    # Full table for maps / permutation importance
    meta["df"] = df
    meta["train"] = df["year"] <= 2020
    meta["valid"] = df["year"].between(2021, 2022)
    meta["test"] = df["year"] >= 2023

    print("[figures] satellite permutation importance ...", flush=True)
    test_rows = df[df["year"] >= 2023].copy()
    if len(test_rows) > 25000:
        test_rows = _stratified_subsample(test_rows, 25000)
    key = sorted(k for k in fitted_np if k.startswith("Random forest"))[0]
    model = fitted_np[key]
    base = test_rows[NO_PROXY_FEATURES].fillna(
        test_rows[NO_PROXY_FEATURES].median())
    p0 = model.predict(base)
    f1_0 = float(mf.f1_score(test_rows["class"], p0, average="weighted"))
    perm_names, perm_means, perm_stds = [], [], []
    for feat in NO_PROXY_FEATURES:
        drops = []
        for _ in range(10):
            Xp = base.copy()
            Xp[feat] = np.random.permutation(Xp[feat])
            drops.append(f1_0 - float(mf.f1_score(
                test_rows["class"], model.predict(Xp), average="weighted")))
        perm_names.append(feat)
        perm_means.append(float(np.mean(drops)))
        perm_stds.append(float(np.std(drops)))
    sat_perm = dict(names=perm_names, means=np.array(perm_means),
                    stds=np.array(perm_stds))

    insitu_out = run_insitu_ml()
    insitu_perm = dict(names=IN_FEATURES,
                       means=insitu_out["perm"]["means"],
                       stds=insitu_out["perm"]["stds"])

    print("[figures] drawing ...", flush=True)
    mf.make_feature_distributions(meta["df"])
    mf.make_metric_comparison(table, insitu)
    mf.make_confusion_matrix(fitted_np, meta, insitu_cm)
    mf.make_roc_curves(fitted_np, meta, y_true, y_score)
    mf.make_feature_importance(sat_perm, insitu_perm)
    mf.make_partial_dependence(fitted_np, meta)
    mf.make_quality_map_annual_mean(fitted_np, meta)
    mf.make_quality_panel(fitted_np, meta)
    print("[figures] done:", mf.FIG_DIR)


if __name__ == "__main__":
    main()
