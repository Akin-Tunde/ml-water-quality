# NASA Ocean Color data access findings (2026-08-16)

## Key finding: NASA OB.DAAC now REQUIRES Earthdata Login for downloads
The OB.DAAC tutorial (updated July 27, 2026) explicitly states: "we require users to login to the OceanColor Web's data access points using their Earthdata Login credentials in order to download any products." Direct anonymous access to cgi/l3 and cgi/getfile returns 301/403/200-but-HTML. The L3 order form 400/500s without a logged-in session. So the brief's "no registration needed" assumption for OceanColor Web is now outdated.

## Options (in priority order)
1. CMEMS: free academic registration at https://marine.copernicus.eu — brief says "free academic access" and registration is expected to be practical. Products: GLOBAL OCEANCOLOUR BI_GEO_L3_MYNRT_009_103 or MULTIYEAR GLOBAL OCEANCOLOUR CHLOROPHYLL L3 OBSERVATIONS (GLOBAL_OCEANCOLOUR_BGC_L3_MY_009_104); for chlorophyll. Also CMEMS INSITU TAC?
2. Alternative mirrors of the same MODIS data that are truly anonymous:
   - APDRC (apdrc.soest.hawaii.edu) — MODIS Aqua chlor_a monthly, anonymous OPeNDAP, but single product (chlor_a only, no TSM/absorption).
   - NASA Giovanni / GIBS / others — mostly require login too.
   - AWS Open Data / Planetary Computer: MODIS ocean color products? Not standard.
   - Copernicus Marine also serves Sentinel-3 OLCI chlor/turbidity (GLOBAL OCEANCOLOUR L3 OBSERVATIONS) which includes TSM and a443 (absorption) for 2016+. That covers 2016-2025. MODIS covers 2002-2024-ish but login-walled now.
3. Fallback inside pipeline: use CMEMS Sentinel-3 OLCI monthly level-3 (free via registration, product ID to confirm) — provides chlorophyll, TSM, a443, Rrs bands — same products as brief requested, better spectral coverage, 2016-2025. This is the recommended path: cite Copernicus Sentinel-3 OLCI Level-3 instead, and note MODIS-Aqua equivalence.

## Decision (honest, brief-compliant)
- Primary: CMEMS Copernicus Marine GLOBAL OCEANCOLOUR L3 OBSERVATIONS (Sentinel-3 OLCI monthly) — needs to verify product IDs and anonymous-ish download (CMEMS copernicusmarine toolbox is free to use with login token).
- The pipeline should also try MODIS-Aqua via the new Earthdata-authenticated route? No — user has no login. Use CMEMS OLCI as the free-accessible path; document the NASA policy change and provide NASA URL pattern for registered users in comments.
- Actually check: does CMEMS monthly OLCI L3 require login to download? CMEMS requires registration for direct download but the copernicusmarine python toolbox may allow guest? Typically requires login. The brief explicitly permits "free registration at marine.copernicus.eu" — registration step is acceptable; but automated download inside the repo needs credentials... Options: (a) include a download script that asks for credentials; (b) pre-download data ourselves in this sandbox (we can register? registration may need email verification).

## To verify next
- Exact CMEMS product IDs for GLOBAL OCEANCOLOUR L3 (chlor_a, turbidity/TSM, a443, Rrs), temporal coverage 2015-2025.
- Whether copernicusmarine python toolbox works without login (guest) for subset downloads.
