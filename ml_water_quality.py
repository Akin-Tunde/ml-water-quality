#!/usr/bin/env python3
"""ml-water-quality — run the full pipeline from one command.

    python ml_water_quality.py --demo        # reproducible demo (no accounts)
    python ml_water_quality.py --real        # real NASA MODIS-Aqua data
                             --token <EDL>   # or export EDL_TOKEN
    python ml_water_quality.py --demo --notebooks   # also renders notebooks 01-06

Demo mode uses deterministic, physically plausible synthetic fields over the
West African domain (clearly labelled as synthetic in every output). Real
mode downloads MODIS-Aqua Level-3 monthly 9 km files via a free Earthdata
token (NASA no longer serves these anonymously).
"""
import argparse
import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "src"))

from ml_water_quality import (FEATURE_COLS, REG_FEATURES, TEST_YEARS,
                               TRAIN_YEARS, build_dataset, train_models,
                               evaluate_clf, evaluate_reg, NIGERIA)


def main():
    ap = argparse.ArgumentParser(description="ml-water-quality pipeline")
    ap.add_argument("--demo", action="store_true",
                    help="reproducible demo mode (synthetic fields, no login)")
    ap.add_argument("--real", action="store_true",
                    help="real-data mode: NASA MODIS-Aqua (needs EDL_TOKEN)")
    ap.add_argument("--notebooks", action="store_true",
                    help="also render notebooks/01-06 after the run")
    ap.add_argument("--out-dir", default="data")
    args = ap.parse_args()

    if args.real == args.demo:
        ap.error("specify exactly one of --demo or --real")

    mode = "demo" if args.demo else "real"
    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Building feature table ({mode} mode) ...")
    X, y, y_reg, meta = build_dataset(mode=mode, nigerian_only=True)
    print(f"      {len(X):,} pixel-months, {len(FEATURE_COLS)} features")
    print(f"      train {int(meta['train'].sum()):,}  valid "
          f"{int(meta['valid'].sum()):,}  test {int(meta['test'].sum()):,}")

    print("[2/4] Training classifiers + regression (temporal blocking, "
          "class-weights vs SMOTE; full-feature and no-proxy variants) ...")
    table, fitted = train_models(X, y, y_reg, meta)
    table_noproxy, fitted_np = train_models(X, y, y_reg, meta, no_proxy=True)
    table_noproxy["model"] += " (no-proxy)"
    table = pd.concat([table, table_noproxy], ignore_index=True)
    table.to_csv(out / "results_summary.csv", index=False)
    meta["results"] = table
    fitted.update(fitted_np)
    print(table.to_string(index=False))

    clf = table[table["model"] != "Regression linear"].sort_values(
        "test_f1", ascending=False).iloc[0]
    reg_hgb = table[table["model"] == "Regression hgb"].iloc[0]
    print("\nBest classifier:", clf["model"], "| strategy:", clf["strategy"])
    print("Best F1 (test):", round(float(clf["test_f1"]), 3))
    print("Regression HGB R2 (test):", round(float(reg_hgb["test_roc_auc"]), 3),
          "RMSE:", round(float(reg_hgb["test_precision"]), 3))

    print("[3/4] Saving feature table and label thresholds ...")
    df = meta["df"]
    df.to_csv(out / "feature_table.csv", index=False)
    thresh = meta["thresholds"]
    (out / "label_definitions.md").write_text(f"""# Label definitions

## Classification (satellite pixel-month domain)

Three empirical classes from **log10(chlor_a)** quantiles computed on the
**training period only** (train years {TRAIN_YEARS[0]}-{TRAIN_YEARS[1]},
Nigerian coastal domain), applied unchanged to validation and test years
({TEST_YEARS[0]}-{TEST_YEARS[1]}) to prevent leakage:

| Class | Label | Threshold (log10 chlor_a) | Threshold (chlor_a, mg m-3) |
|---|---|---|---|
| 0 | Clear (oligotrophic-like) | < {thresh['q_low_threshold_mg_m3']:.3f} | < {thresh['q_low_threshold_mg_m3']:.3f} |
| 1 | Moderate (mesotrophic-like) | {thresh['q_low_threshold_mg_m3']:.3f} – {thresh['q_high_threshold_mg_m3']:.3f} | {thresh['q_low_threshold_mg_m3']:.3f} – {thresh['q_high_threshold_mg_m3']:.3f} |
| 2 | Turbid (eutrophic/plume-like) | > {thresh['q_high_threshold_mg_m3']:.3f} | > {thresh['q_high_threshold_mg_m3']:.3f} |

## Regression target

log10(chlor_a) predicted from band ratios, absorption, SST, geometry and
season features.

## In-situ dataset labels (notebooks 02/03, separate task)

Potability (0/1) from the Kaggle "Water Quality (Potability)" dataset
(Kadiwal 2021, Kaggle, adityakadiwal/water-potability; mirror
Sarthak-1408/Water-Potability on GitHub). Class balance: 1,998 safe /
1,278 unsafe out of 3,276 samples (61/39).

NOTE (demo mode): monthly fields are deterministic synthetic fields over
the West African domain encoding the Niger Delta and Senegal plumes, the
Guinea Current coastal band, and Gulf of Guinea SST seasonality. They are
labelled synthetic in every figure and are for pipeline demonstration only.
""")

    print("[4/4] Done. Figures and notebooks follow in notebooks/.")


if __name__ == "__main__":
    main()
