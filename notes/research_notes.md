# Research notes — ml-water-quality project

## Companion repo patterns (gulf-of-guinea-sst, shoreline-nigeria)
- Repo structure: README.md, LICENSE (MIT), requirements.txt, .gitignore, data/, figures/, notebooks/, scripts/
- load_*.py shared loader pattern; style.py with publication matplotlib defaults (300 dpi savefig, serif, cartopy NaturalEarth 50m land/coastline/borders)
- Domain convention: Gulf of Guinea; companion SST repo uses 15W-10E, 0-12N
- README style: results-first table, "Why this matters" sourced paragraph, data+methodology, quick start, reproducibility/citation, companion-project bridge at end
- build_notebooks.py regenerates notebooks from scripts (optional; new repo can author notebooks directly or script-backed)

## New repo domain (per brief)
- West African domain: 20°W–10°E, 0°–10°N; Nigerian coastal focus (Lagos Lagoon ~3.4E, 6.4N; Niger Delta ~6E)

## Data decisions (fallback rule applied)
- Satellite: NASA OceanColor Web L3 monthly MODIS-Aqua 9 km (no registration)
  - base URL: https://oceancolor.gsfc.nasa.gov/cgi/l3 (or https://oceandata.sci.gsfc.nasa.gov/cgi/getfile)
  - Products: chlor_a, tsm (TURB? actually TSM), ab412 or a443 (QAA absorption; check available: ab412, a443?), reflectance Rrs_443, Rrs_555
  - Verify available L3 products list first
- In-situ: try Kaggle water-potability (adityakadiwal/water-potability) — 3276 samples, 10 features, Potability target (0/1)
  - URL: https://www.kaggle.com/datasets/adityakadiwal/water-potability
  - Kaggle download needs kagglehub (pip install kagglehub), no login needed for public datasets
- Nigerian labels fallback: literature salinity/turbidity ranges for threshold classes

## Literature thresholds to verify
- WHO drinking-water turbidity guideline: ≤1 NTU, ≤5 NTU maximum
- Lagos Lagoon: documented turbidity, salinity ranges — search needed
- OC3 algorithm: chlor_a from Rrs ratio 443/555
- Label plan: (a) classification = potability class from Kaggle dataset mapped to satellite features via turbidity proxies; (b) regression = chlor_a / TSM prediction from band ratios. Honest transferability caveat needed: Kaggle dataset is generic freshwater; labels for coastal application are empirical/threshold-based.

## Nigerian coastal literature facts to gather
- Lagos Lagoon typical salinity/turbidity/Chl-a ranges (e.g., Oyekunle 2013; Aboh et al.)
- Niger Delta turbidity plume
