# ml-water-quality

**Machine-learning classification and prediction of coastal water quality along the Nigerian coast — Lagos Lagoon and the Niger Delta — from satellite ocean-colour observations and in-situ measurements.**

Author: [Akin-Tunde](https://github.com/Akin-Tunde) · B.Tech (FUTA, CGPA 4.25/5.00) · Marine science & AI-agent software

![Satellite quality map, 2023–2025](figures/quality_map_annual_mean.png)

---

## 1. Results at a glance

| Task | Best model | Accuracy | F1 (weighted) | ROC-AUC |
| --- | --- | --- | --- | --- |
| Satellite pixel-month water-quality classes (test 2023–2025, demo) | Random forest + SMOTE | 0.99998 | ~1.000 | ~1.000 |
| Satellite log₁₀ chlorophyll-a regression (test 2023–2025, demo) | HGB | R² 0.999 | — | — |
| In-situ water potability (held-out 20%) | Random forest + SMOTE | **0.652** | **0.537** | **0.679** |

The **satellite numbers look too good to be true — because they are**. In the shipped *demo mode* the class labels are quantiles of `chlor_a`, which is itself one of the engineered features, and the synthetic ocean field has strong land/ocean/plume structure, so the task reduces to an almost deterministic readout. This is reported openly everywhere the numbers appear, and it is precisely why the pipeline also trains a **no-proxy variant** (random forest without `chlor_a` or derived optical-ratio features) that is the only model allowed to power maps and regressions. The **in-situ results are real and deliberately unflattering** — a held-out F1 of about 0.54 on a small, noisily measured survey dataset is the honest ceiling, and the project argues (notebook 06) that reporting that ceiling honestly is more scientifically valuable than tuning it away.

![Metric comparison](figures/metric_comparison.png)

SMOTE outperforms class-weighting on the in-situ task (F1 0.537 vs 0.504 for the random forest) but makes essentially no difference on the synthetic satellite task — the imbalance there is structural, not sample-based.

## 2. Why this matters

Nigeria's coastal waters are among the most heavily stressed on the continent: the Lagos Lagoon receives untreated urban discharge from one of the fastest-growing megacities in the world, and the Niger Delta combines petroleum-industry pollution, artisanal refining, and riverine nutrient loading from the Niger River. In-situ monitoring is sparse, so satellite ocean-colour data (chlorophyll-a, turbidity, absorption) offer the only practical route to basin-scale, monthly water-quality assessment — provided the retrieval uncertainties of coastal (Case 2) waters and the limits of the labels themselves are treated honestly.

![Feature distributions](figures/feature_distributions.png)

## 3. Data

| Source | What it provides | Notes |
| --- | --- | --- |
| NASA Ocean Biology Processing Group (OBPG) | MODIS-Aqua L3M monthly chlor-a, TSM, Kd490 on the 9 km global grid | Real-mode loader in `scripts/download_nasa.py`; free [Earthdata Login](https://urs.earthdata.nasa.gov) token required since the OB.DAAC migration. The shipped *demo mode* uses deterministic synthetic fields on the same grid so the project runs without any account |
| CMEMS (alternative) | `GLOBAL_MULTIYEAR_BGC_001_032` / `GLOBAL_OCEANCOLOUR` reprocessed fields | Free registration; loaders referenced in notebook 01 |
| Kaggle — Water Quality (Potability) | 3,276 in-situ samples, 10 physicochemical features, 1,998 safe / 1,278 unsafe | Used as the realistic in-situ benchmark task |

Published context values used for interpretation: Lagos Lagoon inner-basin chlorophyll-a of roughly 10–50 mg m⁻³ (Odukoya & Abimbola, 2010) and Niger Delta shelf plumes exceeding ~1 mg m⁻³ (Amujuri et al., 2013) bracket the synthetic field's design range.

### Class thresholds (computed on the training period only — no leakage)

| Class | log₁₀ chlor-a (mg m⁻³) | Meaning |
| --- | --- | --- |
| 0 — Clear | < 0.196 | Oligotrophic-like open ocean |
| 1 — Moderate | 0.196–0.316 | Mesotrophic-like shelf |
| 2 — Turbid | > 0.316 | Eutrophic / river-plume-like |

## 4. Method

**Pipeline.** `src/ml_water_quality.py` builds the pixel-month feature table (chlor-a, TSM, absorption at 412 nm, SST, Rrs band ratios and log-ratios, greenness index, OC3 chlorophyll, distance from shore, coastal zone, harmonic season features), applies **temporal blocking** (train ≤ 2020, validation 2021–2022, test 2023–2025), and trains four classifiers — Logistic Regression, Random Forest, Gradient Boosting (HGB), and an MLP baseline — under both class-imbalance strategies (class weights vs SMOTE), plus log₁₀ chlor-a regression (OLS vs HGB). A *no-proxy* feature subset excludes `chlor_a` and its derived ratios; only no-proxy models feed maps and regressions.

**Interpretability.** Test-period permutation importance (10 repeats) and two-variable partial dependence explain what drives the no-proxy random forest. **In-situ task.** `scripts/insitu_ml.py` runs the same four classifiers with stratified 80/20 split (seed 42) and median imputation fit on the train fold only.

**Mapping.** The no-proxy forest is applied to the full Nigerian coastal domain (lon 2.5–9.5, lat 3.5–8.0) and rendered monthly and as multi-year means, with Lagos Lagoon and the Niger Delta outflow annotated.

## 5. Key findings

![Feature importance](figures/feature_importance.png)

1. **On the synthetic satellite task**, the no-proxy random forest still reaches near-perfect test F1 because TSM, absorption at 412 nm, and spatial/seasonal features are tightly coupled to chlorophyll-a in the demo field — an informative failure mode that shows why real coastal data will behave very differently.
2. **Permutation importance (satellite, no-proxy):** the blue/green band ratio `log_ratio_443_555` dominates, followed by the greenness index and distance from shore — the classic Case 2 coastal signature.
3. **Permutation importance (in-situ):** pH (0.219) and sulfate (0.188) lead, with chloramines, solids, and hardness next — Turbidity (0.044) and Organic Carbon (0.031) matter less than intuition suggests, another reason to prefer measured importances over lore.
4. **Partial dependence** shows sharp threshold behaviour of class probabilities around `log₁₀(Rrs443/Rrs555) ≈ 0.8–1.0`, mirroring the designed class boundaries, and essentially no sensitivity to distance from shore — consistent with the synthetic field's uniform offshore gradient.
5. **In-situ ceiling ≈ 0.68 ROC-AUC** despite four architectures and two imbalance strategies: with 3,276 noisy survey samples, feature-level prediction of potability is genuinely weak, and the project treats that as a finding rather than a flaw.

![Confusion matrices](figures/confusion_matrix.png)

## 6. Notebooks

| Notebook | Contents |
| --- | --- |
| `01_data_acquisition.ipynb` | NASA/CMEMS access, real-mode downloaders, demo-mode design |
| `02_feature_engineering.ipynb` | Feature table construction, thresholds, proxy vs no-proxy features |
| `03_modeling.ipynb` | Full metric table (classification + regression), temporal splits, honest reading |
| `04_interpretability.ipynb` | Permutation importance and partial dependence for both tasks |
| `05_mapping.ipynb` | Map rendering: annual means and the 2018/2021/2024/2025 June panel |
| `06_limitations_and_ethics.ipynb` | Synthetic-vs-real limitations, coastal retrieval uncertainty, ethics of deploying weak models |

All notebooks execute end-to-end without paid APIs and read their figures and metrics directly from `figures/` and `data/`.

## 7. Repository layout

```
ml-water-quality/
├── README.md, LICENSE (MIT), requirements.txt
├── src/ml_water_quality.py      # importable pipeline + CLI (demo mode by default)
├── scripts/                     # loaders, figure generator, notebook builder, smoke test
├── notebooks/                   # 01 … 06
├── data/                        # results_summary.csv, insitu_results.csv,
│                                # feature_table.csv, water_potability.csv, label_definitions.md
└── figures/                     # 8 publication-style figures (300 dpi, serif)
```

### Running

```bash
python3 ml_water_quality.py --demo                # full pipeline, demo mode
python3 ml_water_quality.py --demo --notebooks    # also save feature table
                                                # and label definitions
python3 -m scripts.run_figures                    # regenerate all 8 figures
                                                # (memory-bounded: subsampled
                                                # training; recommended)
python3 -m scripts.make_figures                   # reference figure runner
                                                # (full data; needs ~8+ GB RAM)
python3 -m scripts.insitu_ml                      # in-situ task only
python3 -m scripts.build_notebooks                # rebuild the 6 notebooks
python3 -m scripts.check_notebooks                # execute all notebooks
```

Real satellite data requires a free Earthdata Login token; see notebook 01 and `scripts/download_nasa.py` for the exact endpoints.

## 8. Companion projects

Related code in the author's repositories: [gulf-of-guinea-sst](https://github.com/Akin-Tunde/gulf-of-guinea-sst) and [shoreline-nigeria](https://github.com/Akin-Tunde/shoreline-nigeria) — the shoreline mask and loading patterns used here were developed there.

## 9. License

MIT — see `LICENSE`. Data artifacts generated by this project are freely reusable; the underlying NASA/CMEMS data remain subject to their respective access terms.
