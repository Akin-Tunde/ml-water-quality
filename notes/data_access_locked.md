# Data access — LOCKED design (2026-08-16)

## Confirmed facts
NASA OceanColor every CGI endpoint (getfile, browse.pl, orderresults, api/file_search, archive/...) now requires Earthdata authentication (anonymous = 403/HTML/500). CMR OB_DAAC has no MODIS-Aqua L3M collections indexed (OB_CLOUD only has other products). APDRC ERDDAP has no ocean-color datasets. CMEMS requires free account. In-situ potability CSV is anonymously available via GitHub raw.

## Locked architecture
`scripts/download_nasa.py` (primary): downloads MODIS-Aqua L3M monthly NetCDF via Earthdata Bearer token (EDL_TOKEN env | ~/.edl_token). Files:
- https://oceancolor.gsfc.nasa.gov/cgi/getfile/{name}  (preferred, matches companion repo download_sst.py style which used cgi/getfile)
- Names: A{start}{end}.L3m_MO_{PROD}_{param}_9km.nc  e.g. A20150012015031.L3m_MO_CHL_chlor_a_9km.nc
- Products: CHL (chlor_a), TSM (tsm), AB (ab412), RRS (Rrs_443, Rrs_555)
- Auth flow: uses https://urs.earthdata.nasa.gov/api/tokens — actually tokens must be minted via UI; script validates token by fetching one small file (1-month 9km CHL ≈ 1.5 MB).
`scripts/download_cmems.py` (secondary): same shape, COPERNICUSMARINE_SERVICE_USERNAME/PASSWORD env; cmems_obs-oc_glo_bgc-{plankton|reflectance|optics|transp}_my_l4-multi-4km_P1M; subset monthly West Africa window.
`scripts/load_wq.py`: shared loader — (a) in-situ CSV anonymous URL, (b) satellite tile loader (xarray, concat monthly), (c) feature table builder, (d) label definitions (quantile thresholds + literature anchors).
Demo mode: `python ml_water_quality.py --demo` generates synthetic-but-realistic monthly feature fields (deterministic, seeded RNG) over the domain so the whole pipeline + figures render with one command and no credentials. Real-data mode is the default; README makes this crystal clear (honesty first).

## CI-like reproducibility promise
README: "Clone, `pip install -r requirements.txt`, `python ml_water_quality.py --demo` → figures + results in minutes. For real satellite data: set EDL_TOKEN (free Earthdata account) or COPERNICUSMARINE_SERVICE_USERNAME/PASSWORD (free CMEMS account) and run `python ml_water_quality.py --real`."
