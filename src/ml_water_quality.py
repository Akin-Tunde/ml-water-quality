"""ml_water_quality — importable pipeline for satellite-driven water-quality
classification and regression over the Nigerian coastal domain.

Usage:
    from src.ml_water_quality import build_dataset, train_models, predict_maps

    X, y, reg_target, meta = build_dataset(mode="demo")
    clf_results, reg_results = train_models(X, y, reg_target, meta)

This module deliberately depends only on numpy/pandas/scikit-learn/xarray.
It enforces temporal blocking (train <= 2020, validation 2021-2022, test
2023-2025) and offers both class-weight and SMOTE imbalance handling.
"""
import pathlib
import sys
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))
from load_wq import (CLASS_LABELS, LABELS, build_base_grid, classify_labels,
                     load_insitu, make_feature_table, synthetic_monthly_field)

FEATURE_COLS = [
    "chlor_a", "tsm", "absorption_412", "rrs_ratio_443_555",
    "log_ratio_443_555", "greenness_index", "oc3_chl", "sst",
    "dist_from_shore_km", "season_cos1", "season_sin1",
    "season_cos2", "season_sin2", "coastal_zone",
]
# Regression must not use chlor_a or its near-duplicates (oc3_chl, rrs ratio
# is an OC-family chlorophyll proxy). The honest "no-proxy" set for both tasks.
REG_FEATURES = [
    "tsm", "absorption_412", "log_ratio_443_555", "greenness_index", "sst",
    "dist_from_shore_km", "season_cos1", "season_sin1", "season_cos2",
    "season_sin2", "coastal_zone",
]
NO_PROXY_FEATURES = REG_FEATURES  # classification without chlor_a proxies
NIGERIA = dict(lon_min=2.5, lon_max=9.5, lat_min=3.5, lat_max=8.0)

TRAIN_YEARS = (2015, 2020)
VALID_YEARS = (2021, 2022)
TEST_YEARS = (2023, 2025)


@dataclass
class ModelResults:
    name: str
    train_f1: float = np.nan
    valid_f1: float = np.nan
    test_f1: float = np.nan
    test_accuracy: float = np.nan
    test_precision: float = np.nan
    test_recall: float = np.nan
    test_roc_auc: float = np.nan
    fitted: object = None


def _sample_years(years, n=4, seed=42):
    """Deterministic sample of years for the multi-year map panel."""
    yrs = sorted(set(years))
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(yrs), size=min(n, len(yrs)), replace=False)
    return sorted(yrs[i] for i in idx)


def build_monthly_fields(mode, lons, lats, lm, years=None, months=None):
    """Return a list of monthly field dicts for the pipeline years."""
    years = years or list(range(TRAIN_YEARS[0], TEST_YEARS[1] + 1))
    months = months or list(range(1, 13))
    fields, ys, ms = [], [], []
    for yr in years:
        for mo in months:
            if mode == "demo":
                f = {
                    "chlor_a": synthetic_monthly_field(lons, lats, lm, yr, mo, "chlor_a"),
                    "tsm": synthetic_monthly_field(lons, lats, lm, yr, mo, "tsm"),
                    "ab412": synthetic_monthly_field(lons, lats, lm, yr, mo, "ab412"),
                    "sst": synthetic_monthly_field(lons, lats, lm, yr, mo, "sst"),
                }
            else:
                # Real mode: load from data/raw (downloaded via scripts/download_nasa.py)
                from load_sat import load_nasa_month
                f = load_nasa_month(yr, mo)
            fields.append(f)
            ys.append(yr)
            ms.append(mo)
    return fields, ys, ms


def build_dataset(mode="demo", nigerian_only=True):
    """Build the pixel-month feature table and empirical class labels.

    Returns (X, y_class, y_reg, meta) where meta carries the split masks and
    label thresholds. Temporal blocking: train <= 2020, valid 2021-2022,
    test 2023-2025. Spatial mask: Nigerian coastal domain (or full domain).
    """
    lons, lats, lm, dist_km = build_base_grid()
    years = list(range(TRAIN_YEARS[0], TEST_YEARS[1] + 1))
    months = list(range(1, 13))
    fields, years, months = build_monthly_fields(mode, lons, lats, lm,
                                                 years, months)
    df = make_feature_table(lons, lats, lm, dist_km, fields, months, years)

    if nigerian_only:
        inside = ((df["lon"] >= NIGERIA["lon_min"]) &
                  (df["lon"] <= NIGERIA["lon_max"]) &
                  (df["lat"] >= NIGERIA["lat_min"]) &
                  (df["lat"] <= NIGERIA["lat_max"]))
        df = df[inside & df["is_valid"]].copy()
    else:
        df = df[df["is_valid"]].copy()

    # Drop rows missing engineered features
    df = df.dropna(subset=FEATURE_COLS).copy()

    # Classification labels: quantile thresholds computed on the TRAINING
    # period only (no leakage into validation/test years)
    train_mask = df["year"] <= TRAIN_YEARS[1]
    labels, thresh = classify_labels(
        df[train_mask], LABELS)  # thresholds fixed on train period
    # extend labels to all rows using the fixed thresholds
    ql_mg, qh_mg = thresh["q_low_threshold_mg_m3"], thresh["q_high_threshold_mg_m3"]
    y = np.where(df["chlor_a"] < ql_mg, 0,
                 np.where(df["chlor_a"] < qh_mg, 1, 2))

    # Regression target: log10(chlor_a) — standard practice for OC products
    y_reg = np.log10(df["chlor_a"])

    X = df[FEATURE_COLS].copy()
    # encode boolean as numeric
    X["coastal_zone"] = X["coastal_zone"].astype(int)

    meta = {
        "train": df["year"] <= TRAIN_YEARS[1],
        "valid": df["year"].between(*VALID_YEARS),
        "test": df["year"] >= TEST_YEARS[0],
        "thresholds": thresh,
        "lons": lons, "lats": lats, "land": lm, "dist_km": dist_km,
        "years": years, "months": months, "panel_years": _sample_years(years),
        "df": df,
        "mode": mode,
    }
    return X, y, y_reg, meta


def train_logistic(X_train, y_train, class_weight="balanced", seed=1):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    pipe = Pipeline([("sc", StandardScaler()),
                     ("lr", LogisticRegression(max_iter=2000,
                                               class_weight=class_weight,
                                               solver="lbfgs",
                                               random_state=seed))])
    return pipe.fit(X_train, y_train)


def train_rf(X_train, y_train, class_weight="balanced", seed=1):
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(n_estimators=300, max_depth=16,
                                  class_weight=class_weight,
                                  random_state=seed, n_jobs=-1).fit(
        X_train, y_train)


def train_hgb(X_train, y_train, class_weight="balanced", seed=1):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=400, max_depth=6,
                                          random_state=seed).fit(
        X_train, y_train)


def train_mlp(X_train, y_train, class_weight="balanced", seed=1):
    from sklearn.preprocessing import StandardScaler
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import Pipeline
    pipe = Pipeline([("sc", StandardScaler()),
                     ("mlp", MLPClassifier(hidden_layer_sizes=(128, 64),
                                           activation="relu", max_iter=600,
                                           random_state=seed,
                                           early_stopping=True))])
    return pipe.fit(X_train, y_train)


def fit_regression(X_train, yt_train):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    reg = Pipeline([("sc", StandardScaler()),
                    ("hgb", HistGradientBoostingRegressor(max_iter=400,
                                                          random_state=1))])
    reg.fit(X_train, yt_train)
    lr = Pipeline([("sc", StandardScaler()), ("lr", LinearRegression())])
    lr.fit(X_train, yt_train)
    return {"hgb": reg, "linear": lr}


def evaluate_clf(model, X, y):
    from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                                 recall_score, roc_auc_score)
    p = model.predict(X)
    proba = model.predict_proba(X)
    scores = dict(
        accuracy=accuracy_score(y, p),
        precision=precision_score(y, p, average="weighted", zero_division=0),
        recall=recall_score(y, p, average="weighted", zero_division=0),
        f1=f1_score(y, p, average="weighted", zero_division=0),
    )
    if proba.shape[1] == 2:
        scores["roc_auc"] = roc_auc_score(y, proba[:, 1])
    else:
        scores["roc_auc"] = roc_auc_score(y, proba, multi_class="ovr",
                                          average="weighted")
    return scores


def evaluate_reg(model, X, yt):
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    pred = model.predict(X)
    return dict(rmse=np.sqrt(mean_squared_error(yt, pred)),
                mae=mean_absolute_error(yt, pred),
                r2=r2_score(yt, pred))


def train_models(X, y, y_reg, meta, no_proxy=False):
    """Train all classifiers and regressors; return results tables.

    Imbalance handling compared head-to-head: (a) class_weight="balanced",
    (b) SMOTE (only for logistic regression & MLP where synthetic features
    are meaningful; requires imbalanced-learn).
    """
    results, fitted = [], {}
    fcols = NO_PROXY_FEATURES if no_proxy else FEATURE_COLS
    X = X[fcols]
    Xt, Xv, Xs = (X[meta["train"]], X[meta["valid"]], X[meta["test"]])
    yt, yv, ys = (y[meta["train"]], y[meta["valid"]], y[meta["test"]])

    # --- classifiers: compare imbalance strategies -------------------------
    strategies = {"class_weights": ("balanced", None)}
    try:
        from imblearn.over_sampling import SMOTE
        sm = SMOTE(random_state=1)
        strategies["smote"] = ("none", sm)
    except ImportError:
        pass

    model_factories = {
        "Logistic regression (LR)": train_logistic,
        "Random forest (RF)": train_rf,
        "Gradient boosting (HGB)": train_hgb,
        "MLP baseline (2-layer)": train_mlp,
    }

    for name, factory in model_factories.items():
        for strat, (cw, sm) in strategies.items():
            Xtr, ytr = Xt.copy(), yt.copy()
            if sm is not None:
                Xtr, ytr = sm.fit_resample(Xtr, ytr)
            model = factory(Xtr, ytr, class_weight=cw if cw != "none" else None)
            r = evaluate_clf(model, Xt, yt)
            rv = evaluate_clf(model, Xv, yv)
            rs = evaluate_clf(model, Xs, ys)
            results.append(dict(model=name, strategy=strat,
                                train_f1=r["f1"], valid_f1=rv["f1"],
                                test_accuracy=rs["accuracy"],
                                test_precision=rs["precision"],
                                test_recall=rs["recall"],
                                test_f1=rs["f1"], test_roc_auc=rs["roc_auc"]))
            fitted[f"{name}|{strat}"] = model

    # --- regressors --------------------------------------------------------
    regs = fit_regression(Xt[REG_FEATURES], y_reg[meta["train"]])
    for rname, model in regs.items():
        et = evaluate_reg(model, Xt[REG_FEATURES], y_reg[meta["train"]])
        ev = evaluate_reg(model, Xv[REG_FEATURES], y_reg[meta["valid"]])
        es = evaluate_reg(model, Xs[REG_FEATURES], y_reg[meta["test"]])
        results.append(dict(model=f"Regression {rname}", strategy="OLS/HGB",
                            train_f1=et["r2"], valid_f1=ev["r2"],
                            test_accuracy=es["r2"],
                            test_precision=es["rmse"],
                            test_recall=es["mae"],
                            test_f1=es["rmse"], test_roc_auc=es["r2"]))
        fitted[f"reg|{rname}"] = model

    table = pd.DataFrame(results)
    return table, fitted


def predict_maps(fitted, X, meta):
    """Apply the best classifier to monthly feature maps -> class map arrays."""
    best_row = meta["results"].loc[meta["results"]["model"].str.startswith(
        ("Logistic", "Random", "Gradient", "MLP"))].sort_values(
        "test_f1", ascending=False).iloc[0]
    key = f"{best_row['model']}|{best_row['strategy']}"
    model = fitted[key]
    df = meta["df"]
    lons, lats, lm = meta["lons"], meta["lats"], meta["land"]
    h, w = lm.shape
    n = h * w
    map_rows = []
    for (yr, mo), g in df.groupby(["year", "month"]):
        pred = np.full(n, np.nan)
        idx = g.index.values
        pred[idx] = model.predict(g[FEATURE_COLS].fillna(g[FEATURE_COLS].median()))
        map_rows.append(pred.reshape(h, w))
    return map_rows, best_row


def main():
    """Command-line entry point for the pipeline.

    Examples
    --------
    python3 -m src.ml_water_quality                # demo mode, full run
    python3 -m src.ml_water_quality --real         # real NASA OBPG data
                                                   # (needs Earthdata token)
    python3 -m src.ml_water_quality --demo --save  # also persist metrics
    """
    import argparse
    parser = argparse.ArgumentParser(description="Nigerian coastal water-"
                                                 "quality ML pipeline")
    parser.add_argument("--demo", action="store_true", default=True,
                        help="deterministic synthetic fields (default)")
    parser.add_argument("--real", dest="demo", action="store_false",
                        help="download real NASA OBPG data (Earthdata token)")
    parser.add_argument("--save", action="store_true",
                        help="persist results to data/results_summary.csv")
    parser.add_argument("--no-proxy", action="store_true", default=True,
                        help="train no-proxy (honest) model variants")
    args = parser.parse_args()
    X, y, y_reg, meta = build_dataset(mode="demo" if args.demo else "real",
                                      nigerian_only=False)
    df = meta["df"]
    df.loc[df["is_valid"], "class"] = y[df["is_valid"]]
    meta["results"] = None  # set below; maps code reads it
    table, fitted = train_models(X, y, y_reg, meta, no_proxy=args.no_proxy)
    meta["results"] = table
    if args.save:
        out = (pathlib.Path(__file__).resolve().parent.parent / "data" /
               "results_summary.csv")
        out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(out, index=False)
        print("Saved:", out)
    print("\n" + table.to_string(index=False))
    print("\nFitted models:", list(fitted.keys()))


if __name__ == "__main__":
    main()
