# Build-state todo (ml-water-quality)

## Done
- Phase 1 research: notes/research_notes.md, data_access_findings.md, final_design.md, literature_facts.md, data_access_decision.md, data_access_final.md, data_access_locked.md
- Companion repo patterns studied (gulf-of-guinea-sst style.py etc.)
- In-situ CSV downloaded: data/water_potability.csv (3276 rows; ph/Sulfate/THM missing; Potability 1998/1278)
- Files created: requirements.txt, .gitignore, LICENSE, scripts/style.py, scripts/load_wq.py, scripts/load_sat.py, src/ml_water_quality.py
- README structure: results-first per brief (8 sections); figures/figures list: feature_distributions, metric_comparison, confusion_matrix, roc_curves, feature_importance, partial_dependence, quality_map_annual_mean, quality_panel (8 PNGs + README first-figure)

## To do (phase 3-5)
1. scripts/download_nasa.py (real-mode downloader, EDL_TOKEN, CMEMS secondary)
2. scripts/make_features_demo.py or integrate in notebooks
3. notebooks/ 01..06 (01 data acquisition; 02 feature engineering + labels + splits; 03 modeling; 04 interpretability; 05 mapping; 06 limitations & ethics — written analysis)
4. Run pipeline end-to-end in DEMO mode (no creds) → feature_table.csv, results_summary.csv, data/label_definitions.md, all figures
5. Verify all figures 300dpi, labeled; metric tables honest
6. README.md (results-first), data/label_definitions.md, data/results_summary.csv, data/feature_table.csv
7. Final verify: `python ml_water_quality.py --demo` single command works (may add a CLI __main__ in src/)
8. Package as zip + instructions to push to github.com/Akin-Tunde/ml-water-quality (user's github handle; cannot push without credentials — deliver zip + git remote instructions; check ssh config)

## Key design facts (for notebooks)
- Domain: -20..10 lon, 0..12 lat; Nigeria subdomain 2.5-9.5 lon, 3.5-8 lat
- Features: chlor_a, tsm, absorption_412, rrs_ratio_443_555, log_ratio, greenness_index, oc3_chl, sst, dist_from_shore_km, 4 season harmonics, coastal_zone (<=20km)
- Splits: train 2015-2020 (label quantiles fixed on train only), valid 2021-2022, test 2023-2025; CV: year-blocked stratified 5-fold within train
- Classifiers: LR, RF, HGB, MLP; strategies: class_weight vs SMOTE (imbalanced-learn optional, detect import)
- Regression: log10(chlor_a) from features; HGB + linear
- Interpretability: permutation importance + PDP for top-2 features; RF tree importances as backup; SHAP optional
- Demo fields: synthetic_monthly_field() in load_wq.py (deterministic, seeded; Niger plume Jun-Sep, Senegal plume Aug-Oct, SST 27.8 annual)
- Label thresholds: q33/q66 of log10(chlor_a) over train-period Nigeria pixels; anchors: WHO turbidity 1 NTU, Nixon trophic 2/7 mg m-3, Lagos Lagoon Chl-a 8.9-23.3 (Onyema 2016), Lagos salinity 0-25 PSU
- Locations: Lagos Lagoon (3.4, 6.45), Niger Delta (6.0, 5.0), Port Harcourt (7.0, 4.77), Calabar (8.33, 4.96)
- Data citations: Kadiwal 2021 Kaggle potability (mirror Sarthak-1408/Water-Potability); NASA OceanColor MODISA L3M monthly 9km (Earthdata token required since ~2024, verified 2026-08-16); CMEMS product IDs: cmems_obs-oc_glo_bgc-{plankton|reflectance|optics|transp}_my_l4-multi-4km_P1M
- In-situ classifiers (notebook 02A): real ML on potability table; label-transfer discussion in 06
- User profile: Akin-Tunde, FUTA B.Tech marine science CGPA 4.25/5; companion repos: gulf-of-guinea-sst, shoreline-nigeria; free plan: <=12 slides, no nano banana (not needed here)


## Progress update (Aug 16 ~10:40)
- Land mask FIXED: coastline lookup table `_COAST` in scripts/load_wq.py; land = lat > np.interp(lon, COAST_LON, COAST_LAT). Verified smoke test: grid ocean pct 0.43, valid 187,824 rows, class counts {-1: 249228, 0: 61982, 1: 61982, 2: 63860}.
- Pipeline CLI works: `python3 ml_water_quality.py --demo` → data/feature_table.csv, data/results_summary.csv, data/label_definitions.md. Demo metrics: RF F1 1.0 (proxy labels), HGB regression R² 0.814 (no-proxy), LR ~0.95. In-situ (scripts/insitu_ml.py, data/insitu_results.csv): best RF+SMOTE F1 0.537, ROC-AUC 0.679, acc 0.652.
- Figures DONE (all 8 in figures/): feature_distributions, metric_comparison, confusion_matrix, roc_curves, feature_importance, partial_dependence, quality_map_annual_mean (previously verified good with coastline+annotations, regenerated after land fix), quality_panel.
- Coastline shapefile for maps: /tmp/ne_50m_coastline/ (Natural Earth 50m).
- Next: verify regenerated map figures look right, then write notebooks 01-06, then README, then package and deliver.
- Figures script: scripts/make_figures.py (must rerun after any data change: python3 scripts/make_figures.py).
- In-situ run: python3 scripts/insitu_ml.py (regenerates data/insitu_results.csv, insitu_cm.npy, insitu_y_true.npy, insitu_y_score.npy).
- Notebooks dir exists (empty). README not written yet.

## Update (~11:00): temporal zip bug FIXED
Bug: build_monthly_fields returned years/months as raw lists (len 11/12) while fields had 132 entries; zip(years,months,fields) in make_feature_table paired 2015→Jan, 2016→Feb ... giving only 11 months of data (year==month bug). Fixed by returning parallel ys/ms lists (132 each).
After fix: rerun `python3 ml_water_quality.py --demo`, `python3 scripts/insitu_ml.py`, `python3 scripts/make_figures.py`, verify year-month counts = full 12 months × years, then write notebooks, README, verify end-to-end, deliver.
Panel figure must also pick June-capable years — after fix all years have June so _june_map should work.
