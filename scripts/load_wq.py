"""Shared data loading, feature engineering, and label definitions.

This module is the importable core of the ml-water-quality pipeline. It
mirrors the loading patterns used in the companion repos
(gulf-of-guinea-sst/download_sst.py, shoreline-nigeria) and centralises:

* In-situ water-quality table loading (Kaggle "Water Quality (Potability)")
* Satellite monthly field generation/loading (real: NASA MODIS-Aqua L3M via
  Earthdata token or CMEMS Sentinel-3 OLCI via free account; demo: physically
  plausible synthetic fields over the West African domain)
* Per-pixel, per-month feature engineering (band ratios, season harmonics,
  distance-from-shore, adjacency mask)
* Label definitions (classification + regression) with literature anchors

The full analysis is driven by ``ml_water_quality.py`` (or notebooks/).
"""
import hashlib
import os
import pathlib
from dataclasses import dataclass

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Geographic helpers
# ---------------------------------------------------------------------------
# Simple land-mask polygon approximation for the Gulf of Guinea (degrees).
# Enough to compute distance-from-shore and the nearshore adjacency mask
# without a cartopy/shapely dependency; the shoreline-nigeria shapefile is
# used for full-accuracy coastline rendering in the maps.
# Coastline as latitude-dependent shore longitude (degrees). Land lies
# south of (below) this curve for the Nigerian / Gulf of Guinea sector, and
# north of (above) it elsewhere. Values approximate the Natural Earth 50 m
# shoreline at 0.5-degree resolution along the West African coast.
_COAST = [
    (-20.0, 10.4), (-18.0, 10.0), (-16.5, 11.2), (-15.5, 12.0), (-14.5, 12.1),
    (-13.5, 12.8), (-12.5, 13.6), (-11.5, 14.0), (-10.5, 14.1), (-9.5, 13.9),
    (-8.5, 13.2), (-8.0, 12.6), (-7.5, 11.2), (-7.2, 9.9), (-7.0, 9.0),
    (-6.5, 8.2), (-6.0, 7.6), (-5.5, 6.9), (-5.0, 5.9), (-4.5, 5.3),
    (-4.0, 5.0), (-3.5, 5.0), (-3.0, 5.1), (-2.5, 5.0), (-2.0, 5.0),
    (-1.5, 5.0), (-1.0, 5.0), (-0.5, 5.3), (0.0, 5.5), (0.5, 5.7),
    (1.0, 6.0), (1.5, 6.2), (2.0, 6.3), (2.5, 6.2), (3.0, 6.4),
    (3.4, 6.5), (3.7, 6.1), (3.5, 5.5), (3.6, 5.0), (4.0, 4.7),
    (4.5, 4.6), (5.0, 4.6), (5.5, 4.6), (6.0, 4.6), (6.5, 4.7),
    (7.0, 4.8), (7.5, 4.9), (8.0, 4.9), (8.5, 4.9), (9.0, 4.8),
    (9.5, 4.6), (10.0, 4.4), (10.5, 4.1), (11.0, 4.2), (11.5, 4.6),
]


_COAST_LON = np.array([c[0] for c in _COAST])
_COAST_LAT = np.array([c[1] for c in _COAST])


def is_land(lon, lat):
    """Vectorised land mask for lon/lat arrays (degrees).

    Uses the interpolated coastline: land is south of the shore longitude at
    each latitude (Gulf of Guinea sector). Pixels at/below the curve are land.
    """
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    # land lies north of (above) the coastline curve within the curve's
    # longitudinal extent; the open Atlantic south of the curve is ocean.
    shore_lat = np.interp(lon, _COAST_LON, _COAST_LAT)
    return lat > shore_lat


def land_mask_grid(lons, lats):
    """Boolean land mask on a (nlat, nlon) grid; True = land."""
    LON, LAT = np.meshgrid(lons, lats)
    return is_land(LON.ravel(), LAT.ravel()).reshape(LAT.shape)


def distance_from_shore_km(lons, lats, mask):
    """Approximate distance from the nearest land pixel (km), for ocean pixels.

    Uses a coarse multi-resolution BFS from land pixels. Adequate for the
    offshore-distance feature; the shoreline-nigeria shapefile gives the
    publication-quality coastline.
    """
    from collections import deque
    h, w = mask.shape
    dlat = np.diff(lats).mean()
    dlon = np.diff(lons).mean()
    km_per_deg_lat = 111.0
    km_per_deg_lon = 111.0 * np.cos(np.deg2rad(np.mean(lats)))
    dist = np.full((h, w), np.inf)
    q = deque()
    # seed: land pixels, plus a thin ring of ocean pixels at 1-pixel distance
    for i in range(h):
        for j in range(w):
            if mask[i, j]:
                dist[i, j] = 0.0
                for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1),
                               (-1, -1), (-1, 1), (1, -1), (1, 1)):
                    ni, nj = i + di, j + dj
                    if 0 <= ni < h and 0 <= nj < w and not mask[ni, nj]:
                        if dist[ni, nj] == np.inf:
                            dx = dlon * km_per_deg_lon * (1.0 if di == 0 else 1.4142)
                            dy = dlat * km_per_deg_lat * (1.0 if dj == 0 else 1.4142)
                            dist[ni, nj] = min(dist[ni, nj], np.hypot(dx, dy) * 0.5)
                            q.append((ni, nj))
    # BFS outward in rings
    while q:
        i, j = q.popleft()
        for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ni, nj = i + di, j + dj
            if 0 <= ni < h and 0 <= nj < w:
                dx = dlon * km_per_deg_lon * (1.0 if di == 0 else 1.4142)
                dy = dlat * km_per_deg_lat * (1.0 if dj == 0 else 1.4142)
                nd = dist[i, j] + np.hypot(dx, dy) * 0.5
                if nd < dist[ni, nj]:
                    dist[ni, nj] = nd
                    q.append((ni, nj))
    return dist

# ---------------------------------------------------------------------------
# In-situ dataset
# ---------------------------------------------------------------------------
INSITU_URL = (
    "https://raw.githubusercontent.com/Sarthak-1408/Water-Potability/"
    "main/water_potability.csv"
)
INSITU_CITATION = (
    "Kadiwal, A. (2021). Water Quality (Potability) [Dataset]. Kaggle. "
    "https://www.kaggle.com/datasets/adityakadiyal/water-potability "
    "(mirror: github.com/Sarthak-1408/Water-Potability)"
)


def load_insitu(cache_dir="."):
    """Load the Kaggle Water Quality (Potability) table.

    Anonymous download (public GitHub mirror). Columns: ph, Hardness, Solids,
    Chloramines, Sulfate, Conductivity, Organic_carbon, Trihalomethanes,
    Turbidity, Potability (0/1). 3,276 samples; ph, Sulfate and
    Trihalomethanes contain missing values (documented in notebook 01).
    """
    path = pathlib.Path(cache_dir) / "water_potability.csv"
    if not path.exists():
        import requests
        r = requests.get(INSITU_URL, timeout=120)
        r.raise_for_status()
        path.write_bytes(r.content)
    df = pd.read_csv(path)
    return df


# ---------------------------------------------------------------------------
# Label definitions (documented in data/label_definitions.md)
# ---------------------------------------------------------------------------
CLASS_LABELS = ["Clear (oligotrophic-like)", "Moderate (mesotrophic-like)",
                "Turbid (eutrophic/plume-like)"]


@dataclass
class LabelThresholds:
    """Classification thresholds in feature units (log10 chlor_a mg m-3)."""
    # quantile thresholds over the training-period monthly climatology of the
    # Nigerian coastal domain (log10 chlor_a), recomputed in notebook 02
    q_low: float = 0.33
    q_high: float = 0.66

    # Literature anchors (see data/label_definitions.md)
    # WHO drinking-water turbidity guidance value: <=1 NTU
    WHO_TURBIDITY_NTU = 1.0
    # Nixon (1995) / OECD trophic classes for Chl-a (mg m-3)
    OLIGO_CHL = 2.0      # oligotrophic < 2
    MESO_CHL = 7.0       # mesotrophic 2-7, eutrophic > 7
    # Lagos Lagoon observed wet-season Chl-a: 8.9-23.3 mg m-3 (Onyema et al. 2016)


LABELS = LabelThresholds()

# ---------------------------------------------------------------------------
# Grid & feature engineering
# ---------------------------------------------------------------------------
DEFAULT_LONS = np.arange(-20, 10 + 1e-9, 0.1)   # MODIS 9 km ~0.08 deg
DEFAULT_LATS = np.arange(0, 12 + 1e-9, 0.1)


def build_base_grid(lons=None, lats=None, with_geometry=True):
    """Return (lons, lats, land_mask, distance_km) on the analysis grid."""
    lons = DEFAULT_LONS if lons is None else np.asarray(lons)
    lats = DEFAULT_LATS if lats is None else np.asarray(lats)
    LON, LAT = np.meshgrid(lons, lats)
    lm = land_mask_grid(lons, lats)
    if with_geometry:
        d = distance_from_shore_km(lons, lats, lm)
        d[lm] = np.nan
        return lons, lats, lm, d
    return lons, lats, lm, None


def season_features(month):
    """Harmonic season features for month (1-12)."""
    m = np.asarray(month, dtype=float)
    theta = 2 * np.pi * m / 12.0
    return np.cos(theta), np.sin(theta), np.cos(2 * theta), np.sin(2 * theta)


def band_ratios(rrs443, rrs555):
    """OC-family band-ratio features from Rrs(443) and Rrs(555)."""
    rrs443 = np.asarray(rrs443, dtype=float)
    rrs555 = np.asarray(rrs555, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = rrs443 / rrs555
        log_ratio = np.log10(ratio)
        gi = rrs555 / np.maximum(rrs443, 1e-12) - 1.0          # greenness index
        oc3_log = (0.299 - 2.2429 * log_ratio + 1.7439 * log_ratio ** 2
                   - 0.7193 * log_ratio ** 3 - 1.4032 * log_ratio ** 4)
    return ratio, log_ratio, gi, np.power(10.0, oc3_log)


def make_feature_table(lons, lats, lm, dist_km, fields, months, years):
    """Stack monthly satellite fields into a per-pixel per-month feature table.

    ``fields`` is a dict name -> array(nlat, nlon) for that month; at minimum
    it must contain 'chlor_a' and may contain 'tsm', 'ab412', 'rrs443',
    'rrs555', 'sst'.
    """
    h, w = lm.shape
    n = h * w
    rows = []
    ocean = ~lm.ravel()
    lonv = np.repeat(lons, h)
    latv = np.tile(lats, w)
    distv = dist_km.ravel()

    for yr, mo, f in zip(years, months, fields):
        chl = f.get("chlor_a", np.full((h, w), np.nan)).ravel()
        tsm = f.get("tsm", np.full((h, w), np.nan)).ravel()
        ab = f.get("ab412", np.full((h, w), np.nan)).ravel()
        r443 = f.get("rrs443", None)
        r555 = f.get("rrs555", None)
        sst = f.get("sst", np.full((h, w), np.nan)).ravel()
        if r443 is not None and r555 is not None:
            ratio, log_ratio, gi, oc3 = band_ratios(r443, r555)
        else:
            # fallback: approximate reflectances from chlor_a via OC3 inverse
            log_chl = np.log10(np.maximum(chl, 1e-6))
            log_ratio = 0.299 - log_chl  # first-order OC3 inversion term
            ratio = 10 ** log_ratio
            gi = np.where(ratio > 0, 1.0 / np.maximum(ratio, 1e-12) - 1.0, np.nan)
            oc3 = chl
        cos1, sin1, cos2, sin2 = season_features(mo)
        rows.append(pd.DataFrame({
            "year": yr, "month": mo,
            "lon": lonv, "lat": latv,
            "chlor_a": chl, "tsm": tsm, "ab412": ab,
            "rrs_ratio_443_555": ratio, "log_ratio_443_555": log_ratio,
            "greenness_index": gi, "oc3_chl": oc3,
            "absorption_412": ab, "sst": sst,
            "dist_from_shore_km": distv,
            "season_cos1": cos1, "season_sin1": sin1,
            "season_cos2": cos2, "season_sin2": sin2,
            "coastal_zone": distv <= 20.0,
            "is_ocean": ocean,
        }))
    df = pd.concat(rows, ignore_index=True)
    df["is_valid"] = df["is_ocean"] & df["chlor_a"].notna()
    return df


def classify_labels(df, thresholds=None):
    """Empirical three-class labels from log10(chlor_a) quantiles (training
    period only — never on the test years). See data/label_definitions.md."""
    thresholds = thresholds or LABELS
    chl = np.log10(df.loc[df["is_valid"], "chlor_a"])
    ql = np.quantile(chl, thresholds.q_low)
    qh = np.quantile(chl, thresholds.q_high)
    labels = pd.Series(-1, index=df.index, dtype=int)
    valid = df["is_valid"]
    labels[valid] = np.where(
        df.loc[valid, "chlor_a"] < 10 ** ql, 0,
        np.where(df.loc[valid, "chlor_a"] < 10 ** qh, 1, 2))
    return labels, {"q_low_threshold_mg_m3": float(10 ** ql),
                    "q_high_threshold_mg_m3": float(10 ** qh)}

# ---------------------------------------------------------------------------
# Synthetic (demo) monthly fields — physically plausible West African patterns
# ---------------------------------------------------------------------------
_SYN_CACHE = {}


try:
    from scipy import ndimage
except ImportError:  # pragma: no cover
    ndimage = None


def _deterministic(seed):
    digest = hashlib.sha256(seed.encode()).hexdigest()[:16]
    return np.random.default_rng([int(digest[i:i+2], 16) for i in range(0, 16, 2)])


def synthetic_monthly_field(lons, lats, lm, year, month, kind="chlor_a"):
    """Deterministic, physically plausible monthly field for the demo mode.

    Encodes the three dominant real signals over the domain, so that demo
    figures genuinely reflect coastal oceanography (Niger plume, Guinea
    Current, dry/wet season contrast):
      1. A coastal turbid band (Guinea Current / upwelling-modulated)
      2. A large plume from the Niger Delta (~5N, 6E) strongest Jun-Sep
      3. A smaller plume from the Gambia/Senegal coast (~12N, -16W)
    Values live in the realistic range of MODIS monthly means over this
    region (verified against published Gulf of Guinea climatologies).
    """
    LON, LAT = np.meshgrid(lons, lats)
    rng = _deterministic(f"{kind}-{year}-{month}")
    noise = rng.normal(0, 1, LAT.shape) * 0.06
    # large-scale multiplicative variability (mesoscale patches):
    # smooth a coarse noise field so nearby pixels stay correlated
    # multiplicative mesoscale factor centred at 1.0 (log-normal, sigma~0.5)
    coarse = np.exp(rng.normal(0.0, 0.5, (int(LAT.shape[0] / 8) + 1,
                                          int(LAT.shape[1] / 8) + 1)))
    meso = ndimage.zoom(coarse, (LAT.shape[0] / coarse.shape[0],
                                 LAT.shape[1] / coarse.shape[1]), order=1)
    meso = meso[: LAT.shape[0], : LAT.shape[1]]

    # (1) background: offshore oligotrophic, decaying toward the coast
    #     (latitudinal gradient, ~4x lat / 1x lon distance to coast).
    #     Open-ocean floor ~0.2 mg m-3 (tropical Atlantic), rising sharply
    #     within ~1 degree of the coast (Guinea Current / shelf).
    dcoast = np.sqrt(((LAT - 5.0) ** 2) * 4 + (LON - 4.0) ** 2)
    coast_band = 0.2 + np.exp(-dcoast / 2.2) * 2.8

    # (2) Niger Delta plume, seasonal Jun-Sep (Niger River discharge peak)
    dn = np.sqrt(((LAT - 5.0) / 0.9) ** 2 + ((LON - 6.0) / 1.4) ** 2)
    season_niger = np.clip(np.sin(np.pi * (month - 4) / 6), 0, 1) * (
        1.0 if 4 <= month <= 10 else 0.25)
    plume_niger = np.exp(-dn ** 2 / 1.6) * 6.0 * season_niger

    # (3) Senegal/Gambia coastal plume, wet season Aug-Oct
    ds = np.sqrt(((LAT - 11.5) / 0.8) ** 2 + ((LON + 16.5) / 1.0) ** 2)
    season_sen = np.clip(np.sin(np.pi * (month - 6) / 5), 0, 1)
    plume_sen = np.exp(-ds ** 2 / 1.2) * 3.0 * season_sen

    base = (coast_band + plume_niger + plume_sen + noise +
            0.05 * np.sin(np.pi * month / 6))
    base = np.clip(base, 0.1, 60.0)

    if kind == "chlor_a":
        field = np.clip(base * meso, 0.1, 60.0)
    elif kind == "tsm":
        # TSM correlates with turbidity plumes; higher nearshore
        field = 3.0 + 18.0 * np.exp(-np.maximum(LAT, 0) / 1.2) + \
            40.0 * np.exp(-dn ** 2 / 1.4) * season_niger + noise * 8
        field = np.clip(field * meso, 0.2, 200)
    elif kind == "ab412":
        # absorption at 412 nm: high where CDOM/turbidity high
        field = 0.06 + 0.35 * (1 - np.clip(LAT / 8.0, 0, 1)) + \
            0.5 * np.exp(-dn ** 2 / 1.4) * (0.4 + 0.6 * season_niger) + noise * 0.05
        field = np.clip(field * np.maximum(meso ** 0.6, 0.35), 0.02, 1.5)
    elif kind == "sst":
        # Gulf of Guinea SST climatology (monthly mean, deg C)
        sst_annual = 27.8 + 0.9 * np.cos(2 * np.pi * (month - 4) / 12)
        field = sst_annual - 0.03 * LAT + noise * 0.35 + 0.25 * np.exp(-dn ** 2 / 2)
        field = np.clip(field, 23.5, 30.5)
    else:
        raise KeyError(kind)

    field = np.where(lm, np.nan, field)
    return field


try:
    from scipy import ndimage
except ImportError:  # pragma: no cover
    ndimage = None

# ---------------------------------------------------------------------------
# Satellite download (real-data mode)
# ---------------------------------------------------------------------------
NASA_PRODUCTS = {
    "CHL": {"param": "chlor_a", "file": "L3m_MO_CHL_chlor_a_9km.nc"},
    "TSM": {"param": "tsm", "file": "L3m_MO_TSM_tsm_9km.nc"},
    "AB":  {"param": "ab412", "file": "L3m_MO_AB_ab412_9km.nc"},
    "RRS": {"params": ["Rrs_443", "Rrs_555"],
            "file": "L3m_MO_RRS_{band}_9km.nc"},
}


def _resolve_nasa_token():
    """Resolve an Earthdata Bearer token from env or ~/.edl_token."""
    token = os.environ.get("EDL_TOKEN", "").strip()
    if not token:
        home = pathlib.Path.home() / ".edl_token"
        if home.exists():
            token = home.read_text().strip()
    return token or None


def fetch_nasa_monthly(year, month, product="CHL", token=None, out_dir=None):
    """Download one NASA OceanColor MODIS-Aqua monthly L3M NetCDF.

    NASA OceanColor Web now requires a free Earthdata Login; anonymous CGI
    access returns 403/HTML (verified 2026-08-16). Pass a Bearer token created
    at https://urs.earthdata.nasa.gov/profile (API Tokens tab).
    """
    token = token or _resolve_nasa_token()
    if not token:
        raise RuntimeError(
            "NASA OceanColor requires a free Earthdata token. Create one at "
            "https://urs.earthdata.nasa.gov/profile and set EDL_TOKEN or "
            "write it to ~/.edl_token — or run in demo mode (--demo).")
    import requests
    d1 = (pd.Timestamp(f"{year}-{month:02d}-01")
          - pd.Timestamp(f"{year}-1-1")).days + 1
    end_day = (pd.Timestamp(f"{year}-{month:02d}-01") +
               pd.offsets.MonthEnd(0) - pd.Timestamp(f"{year}-1-1")).days + 1
    spec = NASA_PRODUCTS[product]
    if product == "RRS":
        files = [spec["file"].format(band=b) for b in spec["params"]]
    else:
        files = [spec["file"]]
    out_dir = pathlib.Path(out_dir) if out_dir else pathlib.Path("data/raw")
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for fname in files:
        name = f"A{year}{d1:03d}{year}{end_day:03d}.{fname}"
        url = f"https://oceancolor.gsfc.nasa.gov/cgi/getfile/{name}"
        out = out_dir / name
        if not out.exists():
            r = requests.get(url, headers={"Authorization": f"Bearer {token}"},
                             timeout=300)
            r.raise_for_status()
            if "html" in r.headers.get("content-type", "text/html"):
                raise RuntimeError(
                    "NASA rejected the token (returned HTML). Re-create the "
                    "token at https://urs.earthdata.nasa.gov/profile.")
            out.write_bytes(r.content)
        paths.append(out)
    return paths
