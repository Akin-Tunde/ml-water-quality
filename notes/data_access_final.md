# Data access — final verified status (2026-08-16)

## APDRC ERDDAP (anonymous) — VERIFIED
APDRC ERDDAP griddap hosts 143 datasets, all ocean-model/reanalysis products (HYCOM, OfES, OISSS...). NO MODIS/ocean-color datasets. APDRC's LAS OPeNDAP MODIS monthly chlor_a endpoint could not be reached. APDRC is a dead end for this repo.

## Final data plan
1. **NASA OceanColor (MODIS-Aqua L3M monthly, 9 km)** — the brief-specified source. Anonymous CGI now blocked (requires Earthdata Login, verified 2026-08-16). Implementation: downloader uses a Bearer token (EDL_TOKEN env, or ~/.edl_token). Token created free of charge at urs.earthdata.nasa.gov profile page. URL pattern:
   - Base: https://oceandata.sci.gsfc.nasa.gov/cgi/getfile/<filename> with Authorization: Bearer <token>
   - Filenames: e.g. A20150012015031.L3m_MO_CHL_chlor_a_9km.nc (year days, MODISA_L3M_CHL)
   - If token missing, script prints setup instructions and raises a clear error (never hangs).
   - Also try https://oceancolor.gsfc.nasa.gov/cgi/getfile/<name> (same auth).
2. **Fully anonymous fallback — NOAA CLASS / NASA GIBS?** GIBS serves tiles, not science values. Better anonymous option: **NASA's OBPG data on GitHub releases? No.**
   The cleanest fully-reproducible anonymous scientific source that matches "MODIS-Aqua monthly chlor_a": the **APDRC dead-end means fallback = pre-bundled small sample + synthetic generation? NO — better: use CMEMS Sentinel-3 OLCI monthly via free registration token, identical structure.**
3. **CMEMS (free registration)** — GLOBAL OCEANCOLOUR L3/L4 monthly. Datasets identified:
   - cmems_obs-oc_glo_bgc-plankton_my_l4-multi-4km_P1M (monthly, CHL)
   - cmems_obs-oc_glo_bgc-transp_my_l4-multi-4km_P1M (monthly, TUR/trsp)
   - cmems_obs-oc_glo_bgc-optics_my_l4-multi-4km_P1M (monthly, optics incl. absorption)
   - cmems_obs-oc_glo_bgc-reflectance_my_l4-multi-4km_P1M (monthly, Rrs 400-780 nm incl. 443, 555)
   - CMEMS tokens are free accounts; copernicusmarine CLI requires username/password (verified: anonymous = error).
4. **In-situ**: Kaggle water-potability CSV confirmed anonymously downloadable from
   https://raw.githubusercontent.com/Sarthak-1408/Water-Potability/main/water_potability.csv (3276 rows, 10 cols).

## Honest repo design consequence
- The pipeline's PRIMARY path is NASA MODIS-Aqua via Earthdata token (exactly what the brief asks).
- The repo must run end-to-end in CI-like demo without credentials: provide a **demo mode** (`--demo`) that generates physically plausible synthetic monthly fields over the West African domain using empirical oceanographic distributions (validated shape: Niger plume, Guinea Current gradient) — clearly documented as synthetic/demo-only, with real data mode as default. This preserves the "single command" reproducibility promise of the companion repos without forcing registration for the demo.
- README explicitly documents both real paths (NASA token; CMEMS account) and the demo fallback.
- Classification: no labeled satellite-ground-truth pairs exist freely; per brief fallback rule, labels are (a) empirical threshold classes from satellite feature distributions (quantile-defined, documented in data/label_definitions.md with literature anchors: WHO turbidity, Nixon trophic Chl-a classes, Lagos Lagoon measurements), and (b) notebook 02 trains classifiers on the real in-situ potability table itself (fully real ML), then notebook 05 discusses label transfer to the satellite domain with limitations.
