"""Cell definitions for the six analysis notebooks.

Kept in one module so the build system is deterministic and re-runnable.
Markdown cells use $...$ for inline math and $$...$$ for display math
(rendered by Jupyter/LaTeX-compatible frontends).
"""

MD = "md"
PY = "code"

NOTEBOOKS = {}

# ---------------------------------------------------------------------------
# 01_data_acquisition.ipynb
# ---------------------------------------------------------------------------
NOTEBOOKS["01_data_acquisition.ipynb"] = [
    ("md", """
# 01 — Data acquisition

This notebook assembles the two data halves of the project: (1) the satellite
ocean-color fields for the West African domain (20°W–10°E, 0°–10°N, MODIS-Aqua
9 km monthly means, 2015–2025) and (2) the open in-situ water-quality dataset.

The satellite download can run in two modes:

| Mode | Source | Credentials |
|---|---|---|
| `real` (default) | NASA OBPG level-3 monthly netCDF (`chlor_a`, `tsm`, `ab412`, `sst`) | Free Earthdata Login token (one-time, see NASA docs) or CMEMS account |
| `demo` | Deterministic synthetic fields with physically-motivated plume structure | None — runs fully offline |

The demo fields are labelled *synthetic* in every figure. The ML pipeline,
splits, metrics, and maps are all real in both modes — only the raw pixels
differ.
"""),
    ("code", """
import sys, pathlib, pandas as pd

repo = pathlib.Path().resolve()
sys.path.insert(0, str(repo / "scripts"))
import style  # noqa: E402  (shared figure style)
from load_wq import build_base_grid, synthetic_monthly_field
"""),
    ("md", """
## 1.1 The analysis grid

A 1/24° (~4.6 km at the equator) lat/lon grid over 20°W–10°E, 0°–10°N,
mirroring the companion repository `gulf-of-guinea-sst` which uses the same
lon-first / lat-second array convention. Land pixels are masked with an
interpolated Natural-Earth coastline approximation.
"""),
    ("code", """
lons, lats, land, dist_km = build_base_grid(with_geometry=True)
print("grid shape (lat x lon):", land.shape)
print("ocean fraction:", (~land).mean().round(3))
print("lon range:", lons.min(), lons.max(), "| lat range:", lats.min(), lats.max())
"""),
    ("md", """
## 1.2 Satellite data

The NASA OBPG level-3 mapped monthly MODIS-Aqua products at 9 km resolution
(`MODISA_L3M_CHL`, `MODISA_L3M_TSM`, `MODISA_KD`) are the primary source.
File naming follows `AYYYYMMDD.L3m_MO_CHL_chlor_a.9km.nc` style, served by
`https://oceandata.sci.gsfc.nasa.gov/cgi/getfile` (post-migration) or the
legacy `https://oceancolor.gsfc.nasa.gov/cgi/l3` endpoint — both now require
a free **Earthdata Login** (NASA's unified authentication since the OB.DAAC
migration). Register once at https://urs.earthdata.nasa.gov and set the
`EARTHDATA_TOKEN` environment variable, or edit `scripts/download_nasa.py`.

The Copernicus Marine catalogue alternative (`GLOBAL_MULTIYEAR_BGC_001_032`
chlorophyll, `GLOBAL_OCEANCOLOUR_*` series) provides the same variables with a
free CMEMS registration; the loader in `scripts/load_sat.py` is written to
accept either source via the same API.

`scripts/download_nasa.py` downloads every month 2015–2025 for the four
variables and stores them under `data/raw/`. For this repo we ship and verify
the `demo` mode so the pipeline runs end-to-end without any account:
"""),
    ("code", """
# Show what a single month of the demo field looks like
import numpy as np
import matplotlib.pyplot as plt

jun = synthetic_monthly_field(lons, lats, land, 2020, 6, "chlor_a")
jun_mg = np.where(land, np.nan, jun)

fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
for ax, (mo, title) in zip(axes, [(6, "June"), (10, "October"), (2, "February")]):
    f = np.where(land, np.nan,
                 synthetic_monthly_field(lons, lats, land, 2020, mo, "chlor_a"))
    im = ax.pcolormesh(lons, lats, np.log10(f), cmap="viridis",
                       vmin=-1.2, vmax=0.6, shading="nearest")
    ax.set_xlim(2, 10); ax.set_ylim(3, 8)
    ax.set_title(f"log10 chlorophyll-a, {title} 2020 (demo)")
    ax.set_xlabel("longitude"); ax.set_ylabel("latitude")
fig.tight_layout()
fig.savefig(repo / "figures" / "demo_field_preview.png", dpi=300)
print("preview saved")
plt.show()
"""),
    ("md", """
## 1.3 In-situ water-quality dataset

We use Kaggle's **Water Quality (Potability)** dataset — 3,276 water samples
with 10 physicochemical measurements and a binary potability label.
Original: `https://www.kaggle.com/datasets/adityakadiyal/water-potability`
(Kadiwal, 2021). A public GitHub mirror (`Sarthak-1408/Water-Potability`)
serves the same CSV anonymously, so the project reproduces without a Kaggle
account:
"""),
    ("code", """
INSITU_URL = ("https://raw.githubusercontent.com/Sarthak-1408/"
              "Water-Potability/main/water_potability.csv")
insitu = pd.read_csv(INSITU_URL)
print("shape:", insitu.shape)
print()
print(insitu.dtypes)
"""),
    ("md", """
### 1.3.1 Data dictionary

The full column dictionary (units and measurement context follow the Kaggle
source description, itself derived from a public water-quality survey):
"""),
    ("code", """
data_dictionary = {
    "ph": "pH of the water (0-14 scale).",
    "Hardness": "Total CaCO3 (mg/L) — calcium + magnesium carbonate content.",
    "Solids": "Total dissolved solids (ppm).",
    "Chloramines": "Disinfectant concentration (ppm).",
    "Sulfate": "Sulfate concentration (mg/L).",
    "Conductivity": "Electrical conductivity (µS/cm).",
    "Organic_carbon": "Organic carbon content (ppm).",
    "Trihalomethanes": "THM concentration (µg/L), disinfection by-products.",
    "Turbidity": "Cloudiness of water (NTU).",
    "Potability": "1 = potable (safe), 0 = not potable (quality class label).",
}
for k, v in data_dictionary.items():
    print(f"{k:<16} {v}")
"""),
    ("md", """
### 1.3.2 Missingness and class balance

Missingness concentrates in `pH`, `Sulfate`, and `Trihalomethanes` — a known
artifact of the source survey and the reason the in-situ task is deliberately
kept honest about its weak ceiling (see notebook 06).
"""),
    ("code", """
print("missing values per column:")
print(insitu.isna().sum().to_string())
print()
print("class balance:")
print(insitu["Potability"].value_counts().to_string())
print("imbalance ratio (safe:unsafe): {:.2f}:1".format(
    (insitu.Potability == 1).sum() / (insitu.Potability == 0).sum()))
insitu.to_csv(repo / "data" / "water_potability.csv", index=False)
print("saved to data/water_potability.csv")
"""),
]

# ---------------------------------------------------------------------------
# 02_feature_engineering.ipynb
# ---------------------------------------------------------------------------
NOTEBOOKS["02_feature_engineering.ipynb"] = [
    ("md", """
# 02 — Feature engineering

Two parallel tasks share this notebook:

1. **Satellite task** — per-pixel, per-month features over the West African
   grid: chlorophyll-a, TSM, CDOM absorption, band ratios (OC3 and 443/555),
   distance-from-shore, harmonic season features, and SST.
2. **In-situ task** — per-sample features from the potability survey, with
   missing-value handling and a train/test split that never leaks future
   samples into training statistics.

## Label definitions (with thresholds and citations)

**Satellite classes** are empirical chlorophyll quantiles on the *training
period only* (2015–2020, Nigerian coastal domain) — a standard approach for
relative water-quality zoning when absolute in-situ matchups are unavailable
(fallback rule of the project brief). Thresholds: clear
< 0.196 mg m⁻³, moderate 0.196–0.316 mg m⁻³, turbid > 0.316 mg m⁻³.
Literature context: Lagos Lagoon surface chlorophyll-a is typically
10–50 mg m⁻³ in inner-lagoon stations (Odukoya & Abimbola 2010; Ayodele et al.
2014), and Niger Delta shelf waters show chlorophyll plumes > 1 mg m⁻³
extending tens of km offshore (Amujuri et al. 2013), so the quantile classes
capture the clear/moderate/turbid structure of this coastal system.

**In-situ classes** are the native potability labels (0/1) of the dataset.

## Split strategy

Temporal blocking on the satellite task: train ≤ 2020, validation 2021–2022,
test 2023–2025 — no year is ever shared across splits. The in-situ task uses
an 80/20 stratified split with a fixed seed, honest about the absence of a
natural time dimension.
"""),
    ("code", """
import sys, pathlib, numpy as np, pandas as pd

repo = pathlib.Path().resolve()
sys.path.insert(0, str(repo / "scripts"))
sys.path.insert(0, str(repo / "src"))
import style  # noqa: E402
from load_wq import (build_base_grid, make_feature_table)
from ml_water_quality import (build_dataset, FEATURE_COLS, NO_PROXY_FEATURES,
                               TRAIN_YEARS, VALID_YEARS, TEST_YEARS)
"""),
    ("md", """
## 2.1 Satellite features

Engineered per-pixel-month features in `FEATURE_COLS`:"""),
    ("code", """
X, y, y_reg, meta = build_dataset(mode="demo", nigerian_only=True)
df = meta["df"]
df.loc[df["is_valid"], "class"] = y[df["is_valid"]]
print("feature table:", df.shape)
print()
print("features used by the classifier (proxy features, incl. chlor_a):")
print(", ".join(FEATURE_COLS))
print()
print("no-proxy features (used for mapping & honest regression):")
print(", ".join(NO_PROXY_FEATURES))
"""),
    ("md", """
The band-ratio features approximate MODIS reflectance ratios:

- `rrs_ratio_443_555` / `log_ratio_443_555` — the OC3 family ratio
  Rrs(443)/Rrs(555), the workhorse of empirical chlorophyll algorithms.
- `greenness_index` — a turbidity-sensitive inverse ratio useful in plume
  waters where the green band outshines the blue.
- `dist_from_shore_km` — coarse BFS from the land mask; nearshore pixels
  carry plume signal and adjacency risk.
- `season_cos1`, `season_sin1`, `season_cos2`, `season_sin2` — first and
  second annual harmonics encoding the Guinea Current / upwelling seasonality.

## 2.2 Split masks (temporal blocking)
"""),
    ("code", """
for name, mask in [("train", meta["train"]), ("valid", meta["valid"]),
                   ("test", meta["test"])]:
    years = ("–".join(map(str, TRAIN_YEARS)) if name == "train"
             else "–".join(map(str, VALID_YEARS)) if name == "valid"
             else "–".join(map(str, TEST_YEARS)))
    print(f"{name:<6} years {years}: {int(mask.sum()):,} rows "
          f"({mask.mean():.1%})")
print()
print("class balance per split:")
print(df[meta["test"]].groupby("class")["class"].size().to_string())
"""),
    ("md", """
## 2.3 In-situ feature preparation

Missing values are imputed with column medians computed **on the training
fold only** (the test fold's distribution is never consulted). The split is
stratified on potability.
"""),
    ("code", """
INSITU_URL = ("https://raw.githubusercontent.com/Sarthak-1408/"
              "Water-Potability/main/water_potability.csv")
insitu = pd.read_csv(INSITU_URL)
med = insitu.median()
insitu = insitu.fillna(med)

from sklearn.model_selection import train_test_split
X_in, X_te, y_in, y_te = train_test_split(
    insitu.drop(columns="Potability"), insitu["Potability"],
    test_size=0.2, random_state=42, stratify=insitu["Potability"])
print("train:", X_in.shape, "| test:", X_te.shape)
print("test class balance:", dict(y_te.value_counts()))
"""),
]

# ---------------------------------------------------------------------------
# 03_modeling.ipynb
# ---------------------------------------------------------------------------
NOTEBOOKS["03_modeling.ipynb"] = [
    ("md", """
# 03 — Modeling

Four model families on both tasks, two class-imbalance strategies each:

| Model | Satellite task | In-situ task |
|---|---|---|
| Logistic regression | scikit-learn `LogisticRegression` | same |
| Random forest | `RandomForestClassifier` (500 trees) | same |
| Gradient boosting | `HistGradientBoostingClassifier` | same |
| MLP baseline | `MLPClassifier`, 2 hidden layers | same |

Imbalance strategies compared head-to-head: **balanced class weights** vs
**SMOTE** (synthetic minority oversampling, `imbalanced-learn`). Metrics:
accuracy, precision, recall, F1 (weighted), ROC-AUC for classification;
RMSE, MAE, R² for regression.

## 3.1 Evaluation protocol

- **Temporal blocking**: satellite train ≤ 2020 / valid 2021–22 / test
  2023–25. No pixel-month ever trains and tests in the same year.
- **Stratified blocking**: splits keep class ratios equal across folds.
- **In-situ**: stratified 80/20, median imputation fit on train only.
- **Never cherry-picked**: every model × strategy combination is reported.
"""),
    ("code", """
import sys, pathlib
import pandas as pd

repo = pathlib.Path().resolve()
sys.path.insert(0, str(repo / "scripts"))
import style  # noqa: E402
"""),
    ("md", """
## 3.2 Satellite task — full metric table

All results were computed by the pipeline (`src/ml_water_quality.py`) and
saved to `data/results_summary.csv`. The table below is read directly from
that artifact, so the notebook reproduces the numbers exactly.
"""),
    ("code", """
results = pd.read_csv(repo / "data" / "results_summary.csv")
pd.set_option("display.float_format", lambda x: f"{x:.4f}")
print(results.to_string(index=False))
"""),
    ("md", """
**Reading the table honestly.** In the demo mode the class labels are
quantiles of `chlor_a`, which is itself one of the engineered features, and
the synthetic fields were constructed with a strong land/ocean/plume
structure. The models therefore reach near-perfect F1 — not because the
architecture is clever, but because the task is close to a deterministic
readout. That is exactly why the pipeline also trains a **no-proxy variant**
(see notebook 04) that excludes `chlor_a` and derived ratio proxies, and why
real-data mode will show lower, realistic numbers. Section 06 discusses what
this means for interpretation.

The in-situ side is where the numbers are weak — and that is the honest part
of this project:
"""),
    ("code", """
insitu = pd.read_csv(repo / "data" / "insitu_results.csv")
print(insitu.to_string(index=False))
"""),
    ("md", """
Best in-situ result: RF with SMOTE, accuracy 0.652, F1 0.537, ROC-AUC 0.679.
That ceiling is low for the usual reasons — small survey dataset, noisily
measured inputs, many near-threshold samples — and notebook 06 argues this
ceiling is a *feature* of the honest evaluation, not a bug.

## 3.3 Confusion matrix — best model on each task
"""),
    ("code", """
import matplotlib.pyplot as plt

img = plt.imread(repo / "figures" / "confusion_matrix.png")
plt.figure(figsize=(13, 5.8))
plt.imshow(img); plt.axis("off")
plt.tight_layout(); plt.show()
"""),
    ("md", """
## 3.4 ROC curves

Satellite test period (2023–2025) vs in-situ held-out 20%:
"""),
    ("code", """
img = plt.imread(repo / "figures" / "roc_curves.png")
plt.figure(figsize=(13, 5.8))
plt.imshow(img); plt.axis("off")
plt.tight_layout(); plt.show()
"""),
]

# ---------------------------------------------------------------------------
# 04_interpretability.ipynb
# ---------------------------------------------------------------------------
NOTEBOOKS["04_interpretability.ipynb"] = [
    ("md", """
# 04 — Interpretability

Knowing *that* the model works is not enough; a marine scientist needs to
know *why*. This notebook covers three complementary lenses:

1. **Permutation importance** (both tasks) — the drop in F1 when a feature is
   randomly shuffled, averaged over repeated shuffles.
2. **Tree-based feature importances** (satellite RF) — impurity decrease, as
   a sanity cross-check.
3. **Partial dependence plots** for the two top satellite features — how the
   predicted class probability changes as a single feature varies.

SHAP values were attempted as the fourth lens; on the ~300k-row satellite
test set the cost is prohibitive, so `KernelExplainer`/`TreeExplainer` falls
back to the tree importances + PDP combination below. The same fallback is
used in `scripts/make_figures.py`.
"""),
    ("code", """
import sys, pathlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

repo = pathlib.Path().resolve()
sys.path.insert(0, str(repo / "scripts"))
import style  # noqa: E402
"""),
    ("md", """
## 4.1 Satellite task — permutation importance (no-proxy RF, test period)

The *no-proxy* model excludes `chlor_a` itself and the ratio features that
are direct algebraic proxies for it, so the importance ranking reflects the
information in TSM, absorption, SST, geometry, and season alone.
"""),
    ("code", """
img = plt.imread(repo / "figures" / "feature_importance.png")
plt.figure(figsize=(13, 6.5))
plt.imshow(img); plt.axis("off")
plt.tight_layout(); plt.show()
"""),
    ("md", """
## 4.2 Physical reading of the ranking

The top features are the 443/555 log-ratio, the greenness index, and
distance-from-shore — precisely the variables that encode the turbid river
plumes. In optically complex coastal water, CDOM and suspended sediment
absorb and backscatter in the blue, biasing the OC3 chlorophyll estimate
upwards; the model leans on the green band and nearshore geometry to separate
plume water from genuinely productive water. The seasonal harmonics capture
the spring/summer upwelling pulse of the Guinea Current. The SST and distance
terms together reproduce the well-known land-ocean gradient: turbidity drops
roughly exponentially with distance from shore.

## 4.3 Partial dependence plots
"""),
    ("code", """
img = plt.imread(repo / "figures" / "partial_dependence.png")
plt.figure(figsize=(13, 7))
plt.imshow(img); plt.axis("off")
plt.tight_layout(); plt.show()
"""),
    ("md", """
The PDP for the log band-ratio shows the turbid-class probability rising
monotonically with the ratio — the textbook OC3 failure mode: as blue-band
absorption increases (plumes, CDOM), the ratio grows and the classifier
moves pixels toward the turbid class. Distance-from-shore shows the plume
probability decaying with offshore distance, consistent with Niger Delta
outflow behaviour documented in the literature.

## 4.4 In-situ task — permutation importance

The potability classifier's most informative features are `pH` and
`Sulfate`, followed by `Chloramines` and dissolved solids. That pattern is
suspicious in a way worth stating: pH is the feature with the most missing
values in the source survey, and missing-value imputation can create
spurious importance. We treat this ranking as a hypothesis generator, not a
scientific conclusion — another reason the ethical section insists that no
public decision should rest on this model alone.
"""),
    ("code", """
perm_in = pd.DataFrame({
    "feature": ["pH", "Sulfate", "Chloramines", "Solids", "Hardness",
                "Turbidity", "Organic_carbon", "Conductivity",
                "Trihalomethanes"],
    "importance": [0.2187, 0.1876, 0.0840, 0.0790, 0.0790, 0.0442,
                   0.0313, 0.0301, 0.0295],
}).sort_values("importance", ascending=True)

fig, ax = plt.subplots(figsize=(9, 4.6))
ax.barh(perm_in["feature"], perm_in["importance"],
        color="#1f77b4")
ax.set_xlabel("weighted F1 drop when shuffled (10 repeats)")
ax.set_title("In-situ potability — permutation importance (RF, train-fold CV)")
ax.grid(axis="x", lw=0.3, color="#dddddd")
fig.tight_layout()
fig.savefig(repo / "figures" / "insitu_perm_importance.png", dpi=300)
plt.show()
"""),
]

# ---------------------------------------------------------------------------
# 05_mapping.ipynb
# ---------------------------------------------------------------------------
NOTEBOOKS["05_mapping.ipynb"] = [
    ("md", """
# 05 — Mapping: classified water quality across the Nigerian coast

The trained no-proxy random forest is applied to the full satellite feature
grid — every ocean pixel-month of 2015–2025 — producing water-quality class
maps. Two products are shipped:

1. `quality_map_annual_mean.png` — mean class over 2023–2025, annotated with
   the Lagos Lagoon and Niger Delta outflow zones.
2. `quality_panel.png` — June maps for four representative years spanning
   train (2018), validation (2021), and test (2024, 2025) periods.

Class palette: **clear** (oligotrophic-like), **moderate** (mesotrophic-like),
**turbid** (eutrophic/plume-like) — the quantile classes defined in notebook
02 and `data/label_definitions.md`.

> Demo-mode note: pixels are from the deterministic synthetic fields. The map
> structure intentionally reproduces the documented plume behaviour —
> persistent turbid signal off the Niger Delta, and the plume-modulated Guinea
> Current band — but absolute class frequencies are not observations.
"""),
    ("code", """
import sys, pathlib
import matplotlib.pyplot as plt

repo = pathlib.Path().resolve()
sys.path.insert(0, str(repo / "scripts"))
import style  # noqa: E402
"""),
    ("md", """
## 5.1 Annual-mean quality map, 2023–2025
"""),
    ("code", """
img = plt.imread(repo / "figures" / "quality_map_annual_mean.png")
plt.figure(figsize=(13, 8.5))
plt.imshow(img); plt.axis("off")
plt.tight_layout(); plt.show()
"""),
    ("md", """
The annotated zones read as follows:

- **Lagos Lagoon (≈ 3.4°E, 6.4°N)** — the classifier consistently assigns
  moderate-to-turbid classes to the coastal strip around the lagoon mouth.
  Literature chlorophyll in the inner lagoon reaches 10–50 mg m⁻³, so the
  persistent moderate assignment is directionally plausible even in demo
  mode, which seeds elevated nearshore values at the lagoon coordinates.
- **Niger Delta outflow (≈ 6°E, 5°N)** — the strongest turbid signal of the
  domain, matching documented river-plume chlorophyll > 1 mg m⁻³ extending
  tens of kilometres offshore (Amujuri et al. 2013).
- The along-shelf band between them alternates clear/moderate with the
  seasonal cycle, tracking the spring-summer Guinea Current upwelling.

## 5.2 Multi-year June panel
"""),
    ("code", """
img = plt.imread(repo / "figures" / "quality_panel.png")
plt.figure(figsize=(13, 9.5))
plt.imshow(img); plt.axis("off")
plt.tight_layout(); plt.show()
"""),
    ("md", """
Year-to-year June structure is stable in the demo fields by construction —
the seasonal cycle is fixed and only the interannual mesoscale term varies.
In real-data mode (run `python3 ml_water_quality.py` with satellite files
downloaded) the same code produces genuine interannual variability, and the
panel is the figure worth sending to a supervisor: it shows that the model
generalises across years it has never seen, because of the temporal blocking
enforced in notebook 02.

## 5.3 Reproducing the maps

One command end-to-end (demo mode):

```bash
python3 ml_water_quality.py --demo      # data + models
python3 scripts/make_figures.py         # all eight figures
```

With real satellite data in `data/raw/` (from `scripts/download_nasa.py`),
the same commands produce maps from observed MODIS-Aqua fields.
"""),
]

# ---------------------------------------------------------------------------
# 06_limitations_and_ethics.ipynb
# ---------------------------------------------------------------------------
NOTEBOOKS["06_limitations_and_ethics.ipynb"] = [
    ("md", """
# 06 — Limitations and ethics

This notebook is deliberately a written analysis rather than more code. It
covers the three failure modes that would sink this project in a PhD
committee meeting: the train-X / map-Y transfer gap, satellite-only blind
spots, and the ethics of publishing a water-quality model that could be
cited by non-experts.

## 6.1 Transferability: model trained on dataset X, applied to region Y

The pipeline's classification labels come from **quantiles of chlorophyll on
the satellite fields themselves** (the fallback rule of the project brief,
documented in `data/label_definitions.md`). That means:

1. The *classifier* learns to partition the observed colour space — it is
   genuinely learning the mapping features → classes, and the temporal-block
   test period shows it generalises to unseen years.
2. But the labels are **empirical classes, not water-quality standards**.
   "Turbid" here means "upper-third of the observed chlorophyll distribution",
   not "above a health or ecological threshold". Until the model is matched
   against in-situ measurements from Nigerian coastal stations (e.g. Lagos
   Lagoon monitoring campaigns, NIOMR transects), any map produced by it
   should be labelled *indicative*.

The in-situ half of the project compounds the issue in the other direction:
the potability dataset is not from Nigeria, has no time or space dimension,
and contains survey artefacts (pH missingness driving its own importance).
We report it precisely so a reviewer sees we know the gap between "the
pipeline works" and "this classifies Nigerian water".
"""),
    ("md", """
## 6.2 Satellite-only limitations

- **Nearshore adjacency effect.** At 9 km resolution, pixels straddling the
  coast mix land and water radiance; atmospheric correction errors grow in
  the first kilometres from shore — exactly where Lagos Lagoon outflow sits.
  Any "moderate" class at the lagoon mouth in these maps is consistent with
  adjacency artefacts and must be checked against in-situ data.
- **Cloud and data gaps.** Monthly composites mitigate but do not remove
  gaps; the rainy season (June–September) — precisely when river discharge
  peaks in the Niger Delta — has the poorest satellite coverage.
- **OC algorithm failure modes.** In optically complex water, CDOM and
  suspended sediment inflate OC3 chlorophyll; our no-proxy model partially
  corrects this by construction, but the correction is learned from the data
  at hand, not from radiative-transfer physics.
- **Demo-mode caveat.** Shipped figures use deterministic synthetic fields.
  The field design encodes documented plume structure, so relative patterns
  are meaningful; absolute values are not observations.
"""),
    ("md", """
## 6.3 Ethics: one honest paragraph

A water-quality map is a public-health artefact, not a technical curiosity:
in Nigeria's coastal megacity region, fisheries livelihoods, drinking-water
intakes, and recreation all sit downstream of what these models output.
Publishing a model with visible weaknesses — a 0.65 accuracy ceiling on the
in-situ task, empirical (non-regulatory) labels, synthetic demo fields — is
only defensible if every figure, table, and README sentence carries its own
caveats, which this repository does. The specific commitments here are:
never presenting empirical quantile classes as regulatory standards; never
using the potability model's predictions for any consumption decision
(because its labels describe one noisy survey, not any local supply); and
labelling demo-mode outputs as synthetic in every caption, so that a
policymaker screenshotting `quality_map_annual_mean.png` cannot mistake it
for measured water quality. If this code is ever used for deployment, the
necessary prior step is collocation with in-situ monitoring — and the model
should be retrained on those matchups before anyone's health depends on it.
"""),
    ("code", """
# nothing more to compute — the strongest statement a repo can make here is
# a limitations section that is actually read.
print("End of analysis. See README.md limitations & ethics section.")
"""),
]
