# Data access decision (final)

## Verified facts (2026-08-16)
1. NASA OceanColor Web (oceancolor.gsfc.nasa.gov cgi/l3, cgi/getfile, file_search) no longer serves anonymous downloads — requires Earthdata Login. The brief's "direct https, no account" path is outdated.
2. Copernicus Marine `subset`/`get` require a Copernicus Marine Service account (free registration at data.marine.copernicus.eu/register). Confirmed by CLI: "Downloading Copernicus Marine data requires a Copernicus Marine username and password".
3. Both free-access paths require FREE registration (not paid). The brief explicitly sanctions CMEMS free academic registration; and NASA Earthdata registration is also free.

## Chosen path for the pipeline (fully reproducible, free, register-once)
- NASA OceanColor Web products remain the SPECIFIED dataset (the brief names them). We implement the download via Earthdata-authenticated HTTP: the repo will include a downloader that uses an Earthdata token from environment variable EDL_TOKEN, with the standard urs.earthdata.nasa.gov/api/tokens UI-free flow: tokens can be created via the Earthdata profile page; provide also an interactive fallback (prompts user to log in in browser).
  - Actual monthly file URL format (verified working pattern pre-2024; need re-verify final URL scheme):
    https://oceancolor.gsfc.nasa.gov/cgi/getfile/A20150012015031.L3m_MO_CHL_chlor_a_9km.nc (returns HTML now w/o auth)
    The current official format (per OBPG file naming): https://oceandata.sci.gsfc.nasa.gov/api/file_search/?shortname=MODISA_L3M_CHL&dtype=AREA&ftype=NETCDF -> produces https://oceancolor.gsfc.nasa.gov/archive/... paths.
  - Simplest robust approach: use NASA Earthdata authenticated session — GET https://oceandata.sci.gsfc.nasa.gov/cgi/getfile/<filename> with EDL token header (Bearer token via https://urs.earthdata.nasa.gov/api/tokens?client_id=...), OR use the documented `netrc` + https://oceancolor.gsfc.nasa.gov/cgi/browse/ pattern.
  - ALTERNATIVE (much simpler and proven): NASA OBPG provides monthly files in the NASA archive via https://oceandata.sci.gsfc.nasa.gov/archive/oc/aqua/modis/L3/ — check with auth.
- CMEMS Sentinel-3 OLCI L3 monthly as SECONDARY: same authentication story (free CMEMS account). Since both need registration, prefer NASA OceanColor (exactly as brief specified) with an automated token flow.

## Implementation plan for download (notebook 01 + download script)
- Primary downloader: NASA Earthdata token. Tokens can be minted programmatically? No — user creates via web UI once. So: script checks EDL_TOKEN env or ~/.edl_token; if missing, prints instructions + opens login URL; user pastes token. One-time setup.
- Fallback if user cannot log in: use CMEMS account token (same pattern) OR use the anonymous APDRC OPeNDAP mirror for chlor_a (monthly, global MODIS-Aqua, https://apdrc.soest.hawaii.edu/las/v6/dataset_9d8323dc66.html — MODIS Aqua Chlorophyll a Concentration, monthly, 1998-2023, anonymous OPeNDAP). APDRC works WITHOUT any login → satisfies "runs end-to-end without paid services" and avoids forcing the user to register just to test the pipeline.
- Best design: three-tier download function:
  1. NASA OceanColor authenticated (EDL_TOKEN) — chlor_a, TSM, ab412 (or a443), Rrs_443, Rrs_555 monthly 9 km.
  2. Fallback A: CMEMS Sentinel-3 OLCI monthly (COPERNICUSMARINE_SERVICE_USERNAME/PASSWORD) — chlor_a, turbidity, a443, Rrs.
  3. Fallback B (fully anonymous): APDRC OPeNDAP monthly chlor_a (MODIS-Aqua) for the mapping half; note in README that TSM/absorption unavailable anonymously.
- Honest reporting: document in 06_limitations that label transfer uses threshold-based empirical classes (fallback rule), and NASA registration policy changed (cite date).

## Products to request from NASA (MODIS-Aqua monthly, 9 km)
- chlor_a (chlorophyll-a OC4/OC3 algorithm)
- tsm (Total Suspended Matter) — MODIS TSM product exists (TURB?) — verify shortname via file_search once authenticated. If unavailable: use CMEMS OLCI turbidity.
- a443 (QAA total absorption at 443 nm)
- Rrs_443, Rrs_555 (remote-sensing reflectance, for OC3 ratio 443/555)
- sst_4 or similar MODIS SST product available in same CGI? Yes: MODISA_L3M_SST products (SST daytime/nighttime monthly) — cheap bonus feature.

## In-situ dataset
- Kaggle water-potability (adityakadiyal): downloadable via kagglehub WITHOUT login: kagglehub.dataset_download("adityakadiyal/water-potability") — public datasets allow anonymous download via kagglehub. VERIFY next.
