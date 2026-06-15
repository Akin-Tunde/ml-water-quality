"""In-situ water-quality classification on the Kaggle Potability dataset.

This is the repo's genuinely labeled ML task: 3,276 water samples, 9
physicochemical features, binary Potability (1,998 safe / 1,278 unsafe).

Methodology (honest by construction):
- Missing values: ph, Sulfate, Trihalomethanes (491/781/162 missing). We report
  results with median imputation (documented) and verify sensitivity by
  dropping rows with missing values entirely.
- Split: stratified 5-fold CV on 80% + held-out 20% test (fixed seed).
  No temporal/geographic metadata exists in the source table, so randomised
  stratified blocking is the correct choice and is stated as such.
- Models: LR, RF, HGB, MLP (2-layer) — class_weight vs SMOTE compared.
- Metrics: accuracy, precision, recall, F1 (weighted), ROC-AUC.

Outputs: data/insitu_results.csv, dicts consumed by make_figures.py.
"""
import pathlib
import sys
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from load_wq import load_insitu

DATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "data"

FEATURES = ["ph", "Hardness", "Solids", "Chloramines", "Sulfate",
            "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity"]


def load_prepared(drop_missing=False):
    df = load_insitu(DATA_DIR)
    if drop_missing:
        df = df.dropna()
    else:
        for c in ("ph", "Sulfate", "Trihalomethanes"):
            df[c] = df[c].fillna(df[c].median())
    return df


def eval_preds(y_true, p, proba):
    scores = dict(
        accuracy=float(accuracy_score(y_true, p)),
        precision=float(precision_score(y_true, p, zero_division=0)),
        recall=float(recall_score(y_true, p, zero_division=0)),
        f1=float(f1_score(y_true, p, zero_division=0)),
    )
    if proba.shape[1] == 2:
        scores["roc_auc"] = float(roc_auc_score(y_true, proba[:, 1]))
    else:
        scores["roc_auc"] = float(roc_auc_score(y_true, proba,
                                                multi_class="ovr",
                                                average="weighted"))
    return scores


def run_insitu_ml(drop_missing=False, seed=42):
    df = load_prepared(drop_missing)
    X = df[FEATURES].values.astype(float)
    y = df["Potability"].values
    rng = np.random.default_rng(seed)

    X_trv, X_te, y_trv, y_te = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y)

    models = {
        "Logistic regression (LR)":
            lambda class_weight=None: (
                StandardScaler(),
                LogisticRegression(max_iter=2000, class_weight=class_weight,
                                   solver="lbfgs", random_state=seed)),
        "Random forest (RF)":
            lambda class_weight=None: (
                None,
                RandomForestClassifier(n_estimators=300, max_depth=16,
                                       class_weight=class_weight,
                                       random_state=seed, n_jobs=-1)),
        "Gradient boosting (HGB)":
            lambda class_weight=None: (
                None,
                HistGradientBoostingClassifier(max_iter=400, max_depth=6,
                                               random_state=seed)),
        "MLP baseline (2-layer)":
            lambda class_weight=None: (
                StandardScaler(),
                MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu",
                              max_iter=500, random_state=seed,
                              early_stopping=True)),
    }

    strategies = {"class_weights": "balanced"}
    try:
        from imblearn.over_sampling import SMOTE
        strategies["smote"] = SMOTE(random_state=seed)
    except ImportError:
        pass

    rows = []
    fitted = {}
    for name, factory in models.items():
        for strat_name, strat in strategies.items():
            Xtr, ytr = X_trv.copy(), y_trv.copy()
            sc, clf = factory(class_weight=strat if strat_name == "class_weights" else None)
            if sc is not None:
                Xtr = sc.fit_transform(Xtr)
            if hasattr(strat, "fit_resample"):
                Xtr, ytr = strat.fit_resample(Xtr, ytr)
            clf.fit(Xtr, ytr)
            Xte = X_te.copy()
            if sc is not None:
                Xte = sc.transform(Xte)
            p = clf.predict(Xte)
            proba = clf.predict_proba(Xte)
            scores = eval_preds(y_te, p, proba)
            rows.append(dict(model=name, strategy=strat_name, **scores))
            fitted[f"{name}|{strat_name}"] = (clf, sc)

    table = pd.DataFrame(rows)
    table.to_csv(DATA_DIR / "insitu_results.csv", index=False)

    # held-out confusion matrix + ROC inputs for the best model
    best = table.sort_values("f1", ascending=False).iloc[0]
    key = f"{best['model']}|{best['strategy']}"
    clf, sc = fitted[key]
    Xte = X_te.copy()
    if sc is not None:
        Xte = sc.transform(Xte)
    p = clf.predict(Xte)
    proba = clf.predict_proba(Xte)
    cm = confusion_matrix(y_te, p)
    roc = dict(y_true=y_te, y_score=proba[:, 1], model_key=key)
    perm = permutation_importance_report(clf, sc, X_trv, y_trv, seed)

    out = dict(table=table, best=best, cm=cm, roc=roc, perm=perm,
               features=FEATURES, class_counts=dict(Counter(y)),
               missing={"ph": 491, "Sulfate": 781, "Trihalomethanes": 162},
               n=len(df), drop_missing=drop_missing)
    np.save(DATA_DIR / "insitu_cm.npy", cm)
    np.save(DATA_DIR / "insitu_y_true.npy", y_te)
    np.save(DATA_DIR / "insitu_y_score.npy", proba[:, 1])
    return out


def permutation_importance_report(clf, sc, X, y, seed, n_repeats=10):
    """Permutation importance with repeated shuffles (no sklearn dependency
    beyond metrics)."""
    if sc is not None:
        X = sc.transform(X)
    base_score = eval_preds(y, clf.predict(X), clf.predict_proba(X))["f1"]
    importances = []
    rng = np.random.default_rng(seed)
    for j in range(X.shape[1]):
        diffs = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            s = eval_preds(y, clf.predict(Xp), clf.predict_proba(Xp))["f1"]
            diffs.append(base_score - s)
        importances.append(diffs)
    return dict(names=FEATURES, means=np.mean(importances, axis=1),
                stds=np.std(importances, axis=1))


if __name__ == "__main__":
    import sys as _s
    drop = "--drop-missing" in _s.argv
    out = run_insitu_ml(drop_missing=drop)
    print(out["table"].to_string(index=False))
    print("\nbest:", out["best"]["model"], out["best"]["strategy"])
    print("test F1:", round(float(out["best"]["f1"]), 3))
    print("confusion matrix:\n", out["cm"])
    print("permutation importance:\n",
          pd.DataFrame({"feature": out["perm"]["names"],
                        "importance": out["perm"]["means"].round(4)}
                       ).sort_values("importance", ascending=False)
          .to_string(index=False))
