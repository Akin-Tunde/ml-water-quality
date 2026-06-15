# Final design decisions — ml-water-quality

## Verified data sources
1. NASA OceanColor MODIS-Aqua L3 monthly 9 km — officially requires Earthdata Login (verified 2026-08-16; anonymous cgi/getfile returns 403/HTML). The brief's fallback (NASA alone) works IF the user creates a free Earthdata account and provides a token, OR the pipeline uses a fully anonymous mirror.
2. Anonymous mirror: APDRC (apdrc.soest.hawaii.edu) serves MODIS-Aqua monthly chlor_a (4 km, 1998-2023) via OPeNDAP WITHOUT login. Limited to chlor_a though.
3. In-situ: Kaggle water-potability (Kadiwal) CSV confirmed on GitHub mirror:
   https://raw.githubusercontent.com/Sarthak-1408/Water-Potability/main/water_potability.csv
   3276 rows, cols: ph, Hardness, Solids, Chloramines, Sulfate, Conductivity, Organic_carbon, Trihalomethanes, Turbidity, Potability (0/1).

## Download architecture (3 tiers, honest documentation)
- Tier 1 (preferred, brief-specified): NASA OceanColor monthly NetCDF via Earthdata token
  (EDL_TOKEN env or ~/.edl_token). Products: chlor_a, tsm, ab412, Rrs_443, Rrs_555 (+sst if available), 2015-2025, West Africa domain 20W-10E, 0-10N.
  URL pattern: https://oceancolor.gsfc.nasa.gov/cgi/getfile/<filename> with -H "Authorization: Bearer <token>".
- Tier 2 (anonymous fallback, guarantees end-to-end run): APDRC OPeNDAP MODIS-Aqua monthly chlor_a (chlorophyll only), plus literature-based threshold labeling.
- Tier 3: CMEMS Sentinel-3 OLCI monthly (free CMEMS account) as alternative path with TSM/a443.

## Labeling strategy (per brief fallback rule)
- Classification labels: Since the Kaggle in-situ dataset has no coordinates/dates, it cannot be spatially/temporally matched to satellite pixels. Per the brief's fallback rule, we REFRAME labels as satellite-derived empirical classes:
  - Class (0/1/2): low/moderate/high chlorophyll-turbidity zones defined by quantile thresholds of the satellite feature distribution over the Nigerian coastal domain (3W-9E, 5.5N-7.5N); documented in data/label_definitions.md.
  - Additionally include an in-situ classification study (notebook 02, part A): train classifiers on the Kaggle in-situ table itself (potability from 9 water-quality features) — a fully real ML experiment, and clearly separate from the satellite mapping task (this is the honest "label transferability limit" discussion for notebook 06).
- Regression labels: predict chlor_a from Rrs_443/Rrs_555 and their ratio (band-ratio regression) — satellite self-consistent, no in-situ needed. Also optionally TSM regression.

## Feature engineering
- Per-pixel monthly features: chlor_a, tsm (or proxy), a443 (or ab412), Rrs_443, Rrs_555, OC3 = Rrs_443/Rrs_555, GI (Greenness Index = Rrs_555/Rrs_443 - 1), distance-from-shore (computed from land mask), season harmonics (sin/cos of month), longitude/latitude, coastal zone flag.
- SST bonus: MODIS-Aqua L3M SST monthly (product exists in same archive) — add if download works; else skip (document honestly).

## Modeling (strict per brief)
- Classification: LogisticRegression, RandomForestClassifier, HistGradientBoostingClassifier, MLPClassifier — compare raw vs class_weights vs SMOTE (imbalanced-learn); stratified k-fold with temporal blocking (train <=2020, val 2021-2022, test 2023-2025; CV within train years by year-blocked 5-fold).
- Regression: same models (HistGradientBoostingRegressor etc.) for chlor_a from band ratios; RMSE/MAE/R2.
- Interpretability: permutation importance, SHAP if installable (tree-based fallback + PDP).
- Mapping: apply best classifier to monthly satellite feature maps → class maps; quality_map_annual_mean.png; panel of selected months; annotate Lagos Lagoon (6.45N, 3.4E) and Niger Delta (~5N, 6E).

## Repo structure (mirrors companion repos)
ml-water-quality/
- README.md, LICENSE (MIT), requirements.txt, .gitignore
- data/ (gitignored raw; kept: feature_table.csv, label_definitions.md, results_summary.csv)
- notebooks/ 01..06 (per brief)
- scripts/ (backends + shared load_wq.py, style.py, download_*.py)
- figures/ (all 9 PNGs @300dpi)
- ml_water_quality.py (importable pipeline; can live under src/ per brief option "ml_water_quality.py (or src/)")

## Literature facts for README "Why this matters" + thresholds (to verify in phase 1 still)
- WHO turbidity guideline ≤1 NTU drinking water; WHO 2017.
- Lagos Lagoon: salinity 0-25 PSU gradient; heavy pollution — verify from Oyekunle 2013 (J Appl Sci Environ Manage), Ndimele & Jimoh 2011, etc.
- Niger Delta turbidity plume from river discharge (Niger River).
