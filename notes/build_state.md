# Build state (checkpoint)

Pipeline CLI works end-to-end in demo mode: 21,362 pixel-months, 14 features, temporal blocks (train 2015-2020, valid 2021-2022, test 2023-2025), classifiers LR/RF/HGB/MLP × class_weights vs SMOTE, regression HGB + linear. Data/outputs: data/feature_table.csv, data/results_summary.csv, data/label_definitions.md written by CLI.

## Honest-metrics issue (must fix for credibility)
Demo labels are quantile-based on chlor_a itself → features contain chlor_a and near-duplicates (oc3_chl, ratio) → RF/HGB overfit to 1.000, which is honest but makes the README metric table uninteresting and the story weak. Notebooks will address this two ways:
1. Notebook 03 keeps these results and EXPLICITLY discusses the proxy-label self-prediction problem as a limitation (this IS the science point the brief wants: "model trained on satellite-derived classes applied to satellite features" — honest evaluation).
2. The in-situ potability task (real labeled data, 3276 samples, 61/39 imbalance) gives genuinely weak-but-honest metrics: LR/RF/HGB/MLP on 9 physicochemical features. Expect ~0.60-0.65 F1 — realistic, honest, and the README will highlight the modest metrics. The feature table saved separately: data/feature_table_insitu.csv.
3. Regression of log10(chlor_a) from features excluding chlor_a itself should give weak-but-honest R²; currently oc3_chl duplicates chl → R²=1.0. FIX: regression feature set = [tsm, absorption_412, log_ratio_443_555, greenness_index, sst, dist_from_shore_km, season features, coastal_zone] (exclude chlor_a, rrs_ratio, oc3_chl).
4. Classification feature set should also be honest: keep but document that oc3_chl is a chlor_a proxy; for the README highlight run, notebook 03 trains ALSO a "no-proxy" variant (drop oc3_chl & chlor_a) showing real metrics ~0.6-0.75.

## Files status
DONE: requirements.txt, .gitignore, LICENSE, scripts/style.py, scripts/load_wq.py (grid, synthetic fields w/ meso variability verified realistic: chl p25/p50/p75 0.18/0.26/0.42, Niger plume to ~14), scripts/load_sat.py, scripts/download_nasa.py, scripts/smoke_test.py, src/ml_water_quality.py, ml_water_quality.py (CLI), data/water_potability.csv, data/feature_table.csv, data/results_summary.csv, data/label_definitions.md.

## Remaining
1. Fix regression feature set (drop proxies) + add no-proxy classifier variant in CLI (optional, notebooks handle).
2. Notebooks 01-06 (06 must include written ethics/limitations analysis).
3. Figure generation script: scripts/make_figures.py (feature_distributions, metric_comparison, confusion_matrix, roc_curves, feature_importance, partial_dependence, quality_map_annual_mean, quality_panel) + INSITU metrics figures.
4. README.md results-first; data/label_definitions.md final polish; data/results_summary.csv already generated.
5. End-to-end verify (clean dir), package zip, deliver with push instructions to github.com/Akin-Tunde/ml-water-quality.

## Key figures plan (matplotlib, serif, 300dpi, style.py palette)
- feature_distributions.png: log10(chl) histograms by class + TSM/ab412 scatter
- metric_comparison.png: grouped bar test F1 per model/strategy + insitu F1 table
- confusion_matrix.png: best model on test + insitu best
- roc_curves.png: OvR ROC test + insitu
- feature_importance.png: permutation importance (RF best) top features; insitu feature importance separate panel
- partial_dependence.png: PDP top-2 features (dist_from_shore_km, log_ratio)
- quality_map_annual_mean.png: annual mean class map Nigeria domain, annotate Lagos Lagoon + Niger Delta
- quality_panel.png: 2x2 multi-year panel (2015, 2019, 2022, 2025 June)
