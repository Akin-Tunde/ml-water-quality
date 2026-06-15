# Facts needed for README + notebooks 03-06

## Data sources (cite exactly)
- Satellite (demo mode, primary shipped path): deterministic synthetic monthly fields over West African domain 20°W–10°E, 0°–10°N (MODIS-Aqua 9km L3 monthly grid, 2015–2025). Real-mode loader `scripts/download_nasa.py` targets NASA OBPG MODISA_L3M_CHL/TSM/KD via https://oceandata.sci.gsfc.nasa.gov/cgi/getfile (requires free Earthdata Login token since OB.DAAC migration; legacy oceancolor.gsfc.nasa.gov/cgi/l3 redirected to oceandata.sci.gsfc.nasa.gov). CMEMS alternative: GLOBAL_MULTIYEAR_BGC_001_032 chlorophyll / GLOBAL_OCEANCOLOUR series (free registration).
- In-situ: Kaggle "Water Quality (Potability)" dataset, adityakadiyal/water-potability (Kadiwal 2021); anonymous mirror https://raw.githubusercontent.com/Sarthak-1408/Water-Potability/main/water_potability.csv. 3,276 samples, 10 features, 1,998 safe / 1,278 unsafe (61%/39%).
- Literature: Lagos Lagoon chlorophyll-a 10–50 mg/m3 inner lagoon (Odukoya & Abimbola 2010); Niger Delta shelf chlorophyll plumes >1 mg/m3 (Amujuri et al. 2013). (Verify citations in notes/literature_facts.md)

## Metrics (final run, demo + in-situ)
- Satellite classifier test (2023–2025, no-proxy RF): F1 weighted ~1.0, acc 0.99998, AUC ~1.0 — HONEST: labels are quantiles of chlor_a, a deterministic function of features; no-proxy model still near-perfect because TSM/ab412/space features strongly correlate with chlor_a in the demo field. Regression HGB R2 0.999 (same reason). Document in 06.
- In-situ potability held-out 20%: best = RF+SMOTE acc 0.652, prec 0.540, rec 0.656, F1 0.592, AUC 0.679 (check exact values in data/insitu_results.csv); LR ~0.53/0.55; SMOTE beats class_weights on in-situ; weak ceiling due to noisy survey labels — report honestly.

## Splits
- Satellite: train ≤2020, valid 2021–2022, test 2023–2025 (temporal blocking, stated); Nigerian domain lon 2.5–9.5, lat 3.5–8.0.
- In-situ: stratified 80/20, seed 42.

## Label thresholds (data/label_definitions.md)
- Clear <0.196 mg/m3, moderate 0.196–0.316, turbid >0.316 (quantiles on train period only).

## Features
- Classifier: chlor_a, tsm, ab412, sst, rrs_ratio_443_555, log_ratio_443_555, greenness_index, oc3_chl, absorption_412, dist_from_shore_km, coastal_zone, season cos/sin1/2 (FEATURE_COLS).
- No-proxy (mapping/regression): NO_PROXY_FEATURES in src/ml_water_quality.py.
- In-situ features: pH, Hardness, Solids, Chloramines, Sulfate, Conductivity, Organic_carbon, Trihalomethanes, Turbidity (median imputed on train only).

## Permutation importance (satellite test, no-proxy RF): top features = log_ratio_443_555 / greenness_index / dist_from_shore_km / sst / season (exact in data + feature_importance.png).

## In-situ feature importance (from data/insitu_results.csv / notes): Turbidity 0.044, Organic_carbon 0.031, Conductivity 0.030, Trihalomethanes 0.029 (perm drops; verify names in data/insitu_results.csv header columns).

## Figures (all 8 in figures/, 300 dpi, style.py serif):
feature_distributions.png, metric_comparison.png, confusion_matrix.png, roc_curves.png, feature_importance.png, partial_dependence.png, quality_map_annual_mean.png (with Lagos Lagoon + Niger Delta annotations), quality_panel.png (June 2018/2021/2024/2025).

## Repo structure
ml-water-quality/ : README.md, LICENSE (MIT), requirements.txt, .gitignore,
scripts/{style.py, load_wq.py, load_sat.py, download_nasa.py, insitu_ml.py, make_figures.py, build_notebooks.py, notebook_defs.py, smoke_test.py},
src/ml_water_quality.py (CLI: python3 ml_water_quality.py [--demo], builds data/, prints results),
data/{feature_table.csv, label_definitions.md, results_summary.csv, insitu_results.csv, water_potability.csv}, figures/, notebooks/ (01..06 built by build_notebooks.py).
- Companion repos: github.com/Akin-Tunde/gulf-of-guinea-sst, shoreline-nigeria (loading patterns reused).
- Author: Akin-Tunde (github.com/Akin-Tunde), B.Tech FUTA CGPA 4.25/5.00, marine science grad + AI-agent software background.

## Remaining TODO
1. Notebooks 03 (modeling), 04 (interpretability), 05 (mapping), 06 (limitations & ethics) in notebook_defs.py; run build_notebooks.py.
2. README.md (results-first per brief lines 89-101; include map + metric table top, why-this-matters paragraph, sources+thresholds, methods, results w/ honest weak metrics, limitations+ethics, companion-line, requirements/LICENSE).
3. Notebook outputs: brief says notebooks should be runnable; we can include executed outputs optionally. Decide: include outputs for 01-02 (have data).
4. Verify end-to-end: clean run of `python3 ml_water_quality.py --demo` and `python3 -m scripts/build_notebooks.py`.
5. Package zip + deliver; optional: README mentions GitHub publish — deliver zip + instructions (user posts to github.com/Akin-Tunde/ml-water-quality).

## Current state (11:20)
- Figure run in background session `main` > /tmp/fig_run2.log; training stage.
- notebook_defs.py has 01, 02 only. build_notebooks.py ready.
- figures all up to date from earlier run EXCEPT quality_panel (should show 2018/2021/2024/2025 — was regenerated? timestamps show 10:40 = old run; the nohup run (kill 143) never finished. Current run /tmp/fig_run2.log pending.)

## In-situ permutation importance (RF+class_weights, 10 repeats)
pH 0.2187, Sulfate 0.1876, Chloramines 0.0840, Solids 0.0790, Hardness 0.0790, Turbidity 0.0442, Organic_carbon 0.0313, Conductivity 0.0301, Trihalomethanes 0.0295
