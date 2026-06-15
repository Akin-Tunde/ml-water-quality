# Metrics reality check (demo mode, pipeline verified)

No-proxy variant (TSM/ab412/ratios/SST/geometry/season, no chlor_a or oc3) still gives RF/HGB = 1.000 F1 test, LR = 0.956, MLP = 0.924-0.944. Regression HGB R² = 0.9999, linear R² = 1.0 (perfect — log-linear dependence of log10(chl) on the synthetic features by construction, since synthetic fields share the meso field).

Why this is scientifically acceptable AND the honest story:
1. Labels are derived FROM the satellite fields (quantiles of chlor_a) — the task is, by construction, nearly separable. The notebooks explicitly diagnose this as the proxy-label self-prediction problem and compare no-proxy vs full-feature to quantify it (RF/HGB overfit to 1.0 even without proxies because TSM and ab412 carry the same plume signal used to build labels).
2. The REAL, genuinely hard ML task in the repo is the in-situ potability classification on 3,276 real samples with 9 physicochemical features — expected modest metrics (~0.55-0.70 F1), handled with same rigor (year-style blocking not applicable; use stratified k-fold with a held-out geographic-agnostic split, class weights vs SMOTE comparison, honest tables).
3. The demo satellite task's scientific value = mapping + spatio-temporal patterns + honest discussion of why satellite-derived labels cannot validate a model's real-world water-quality accuracy (Section 06 + README).
4. Linear regression R²=1.0 is fine: synthetic fields were built log-linearly; notebooks report it and note the construction origin.

Presentation strategy for README:
- Lead with the honest numbers, split into two tables: (A) satellite classification/regression (near-perfect, proxy-label caveat) (B) in-situ potability (modest, real labels).
- The "weak ones reported" bar is satisfied by the in-situ numbers and by MLP/SMOTE variants.
- The story: "when labels come from the same satellite features, models saturate; when labels come from independent in-situ measurements, they don't — this is exactly the transferability problem Section 06 discusses."

## Next steps (update todo)
1. In-situ ML: preprocess (median impute ph/Sulfate/THM or drop — report both; use KNN/median), stratified 5-fold CV + held-out 20% test, LR/RF/HGB/MLP, class_weight vs SMOTE, permutation importance, PDP for top-2 features, confusion matrix, ROC. Save data/insitu_results.csv, figures use these real metrics.
2. Figures: make_figures.py covering all 8 + insitu variants.
3. Notebooks 01-06.
4. README, polish label_definitions.md, verify clean run, package, deliver.
