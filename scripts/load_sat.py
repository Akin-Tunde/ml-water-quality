"""Real-data satellite loader for MODIS-Aqua Level-3 monthly NetCDFs.

Pairs with scripts/download_nasa.py. Reads the 9 km monthly files produced by
the NASA download script and returns feature arrays aligned to the analysis
grid used by scripts/load_wq.py.

File naming (NASA OceanColor MODISA L3M monthly):
    A{start_y}{start_doy}{end_y}{end_doy}.L3m_MO_{PROD}_{param}_9km.nc
e.g. A20150012015031.L3m_MO_CHL_chlor_a_9km.nc
"""
import pathlib

import numpy as np
import xarray as xr

from load_wq import build_base_grid

RAW_DIR = pathlib.Path(__file__).resolve().parent.parent / "data" / "raw"


def _open_monthly(paths):
    """Merge one or more NetCDF paths (e.g. Rrs_443 + Rrs_555) into one ds."""
    ds = xr.open_mfdataset([str(p) for p in paths], combine="nested",
                           concat_dim="variable", compat="override",
                           chunks={}) if len(paths) > 1 else \
        xr.open_dataset(paths[0], chunks={})
    return ds


def load_nasa_month(year, month, raw_dir=RAW_DIR, lons=None, lats=None):
    """Return feature dict for one month by regridding NASA NetCDFs.

    Re-gridding: nearest-neighbor lookup from the analysis grid into the
    file's native latitude/longitude arrays (fast, exact for 9 km data).
    """
    lons, lats, lm, _ = build_base_grid(lons, lats, with_geometry=False)
    LON, LAT = np.meshgrid(lons, lats)

    def read(prod):
        files = sorted(raw_dir.glob(f"A{year}*{year}*.L3m_MO_{prod}_*_9km.nc"))
        if not files:
            return None
        ds = xr.open_mfdataset([str(f) for f in files])
        var = [v for v in ds.data_vars][0]
        arr = ds[var].values
        if arr.ndim == 3:
            arr = arr[0]
        file_lats = ds.latitude.values
        file_lons = ds.longitude.values
        iy = np.searchsorted(file_lats, LAT.ravel())
        ix = np.searchsorted(file_lons, LON.ravel())
        iy = np.clip(iy, 0, len(file_lats) - 1)
        ix = np.clip(ix, 0, len(file_lons) - 1)
        out = arr[iy, ix].reshape(LAT.shape)
        out = np.where(np.isfinite(out), out, np.nan)
        return out

    chl = read("CHL")
    tsm = read("TSM")
    ab = read("AB")
    rrs = None
    r443 = r555 = None
    rrs_files = sorted(raw_dir.glob(f"A{year}*{year}*.L3m_MO_RRS_*_9km.nc"))
    if rrs_files:
        rrs = _open_monthly(rrs_files)
        varnames = [str(v) for v in rrs.data_vars]
        # xarray may keep single variable; fall back gracefully
        if len(varnames) >= 2:
            r443 = read_like(rrs[varnames[0]].values, lons, lats)
            r555 = read_like(rrs[varnames[1]].values, lons, lats)
        else:
            # single file: only one reflectance band present
            v = rrs[varnames[0]].values
            if v.ndim == 3:
                v = v[0]
            if "443" in varnames[0]:
                r443 = v
    fields = {"chlor_a": chl, "tsm": tsm, "ab412": ab}
    if r443 is not None and r555 is not None:
        fields["rrs443"] = r443
        fields["rrs555"] = r555
    return fields
