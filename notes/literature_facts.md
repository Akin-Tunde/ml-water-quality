# Verified literature facts

## Lagos Lagoon
- Ayeni et al. (2018), PMC6317052: "Validating chlorophyll-a concentrations in the Lagos Lagoon" — fluorometric vs remote-sensing validation study (Landsat-8 OLI). https://pmc.ncbi.nlm.nih.gov/articles/PMC6317052/
- Onyema et al. (2016): western Lagos Lagoon wet-season Chl-a 8.9–23.3 µg/L; salinity negatively correlated with Chl-a (salinity limiting algal production in wet season).
- Ndimele & Jimoh (2011) and Ndimele et al. (2023, Appl Water Sci 10.1007/s13201-023-01967-6): physicochemical metrics; sand mining increases turbidity, reduces Chl-a (Clarke et al. 2019).
- Lagos Lagoon salinity gradient: 0–~25 PSU (freshwater riverine west to marine-influenced east); TDS 0.31–8.72 mg/L reported ranges.

## Thresholds for empirical classes (quantile-based, honest labeling)
- WHO drinking water turbidity guideline: ≤1 NTU (aesthetic), ≤5 NTU max — WHO Guidelines for Drinking-water Quality, 4th ed.
- Eutrophic classification common: oligotrophic Chl-a < 2 µg/L, mesotrophic 2–7, eutrophic >7 µg/L (Nixon 1995 / OECD). Use for empirical Chl-a classes where needed.
- Coastal turbidity (turbid coastal waters): TSM > 10 mg/L turbid; nearshore Nigerian coast typical TSM 5–50 mg/L (cite literature generically with care; better: use quantile thresholds empirically).

## In-situ dataset
- Kadiwal, A. (2021). Water Quality (Potability) [Dataset]. Kaggle. https://www.kaggle.com/datasets/adityakadiyal/water-potability — 3276 samples; features: pH, Hardness, Solids (TDS), Chloramines, Sulfate, Conductivity, Organic Carbon, Trihalomethanes, Turbidity; target Potability (0/1). Mirror: https://raw.githubusercontent.com/Sarthak-1408/Water-Potability/main/water_potability.csv (confirmed accessible 2026-08-16).

## NASA OceanColor
- MODIS-Aqua monthly L3 9 km products: chlor_a, tsm, ab412 (or a443), Rrs_443, Rrs_555, sst — via oceancolor.gsfc.nasa.gov/cgi/getfile (requires free Earthdata Login since ~2024; verified 2026-08-16).
- APDRC mirror (anonymous OPeNDAP): MODIS-Aqua monthly chlor_a 1998-2023: https://apdrc.soest.hawaii.edu/las/v6/dataset_9d8323dc66.html (verify endpoint next).
- OC3 algorithm: Chl = 10^(0.299 - 2.2429*R + 1.7439*R² - 0.7193*R³ - 1.4032*R⁴), R = log10(Rrs(443)/Rrs(555)) (O'Reilly et al. 1998).

## Ethics considerations (notebook 06 themes)
- Proxy/label-transfer honesty: in-situ potability labels from one dataset applied to coastal satellite features is NOT validated — label as indicative only.
- Environmental justice: Lagos Lagoon shores host informal settlements; erroneous "safe/unsafe" labels could stigmatize or endanger communities.
- Satellite adjacency effect: coastal pixel contamination; cloud gaps bias seasonal composites; MODIS-Aqua era ends.
- Governance: water-quality ML should complement, not replace, in-situ monitoring networks (e.g., Nigeria's NESREA, WHO).
