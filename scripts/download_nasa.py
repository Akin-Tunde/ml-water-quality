#!/usr/bin/env python3
"""Download MODIS-Aqua Level-3 monthly 9 km products for the West African
domain (20°W–10°E, 0°–12°N) from NASA OceanColor.

Authentication (verified 2026-08-16): NASA OceanColor Web no longer serves
files anonymously — every endpoint returns 403/HTML without credentials.
Create a free account at https://urs.earthdata.nasa.gov, then mint an
API token (Profile → API Tokens) and either

    export EDL_TOKEN=your_token

or write the token to ~/.edl_token.

Products (monthly, MODISA L3M, 9 km, mapped):
    CHL  chlor_a   (mg m-3, OCx algorithm)
    TSM  tsm       (g m-3, QAA-derived total suspended matter)
    AB   ab412     (m-1, QAA absorption at 412 nm)
    RRS  Rrs_443 / Rrs_555  (sr-1, remote sensing reflectance)

Usage:
    python scripts/download_nasa.py --years 2015-2019 --products CHL TSM AB RRS
    python scripts/download_nasa.py --years 2015-2019 --demo-token-check   # validates the token with 1 small file

The companion repo gulf-of-guinea-sst/download_sst.py follows the same
pattern for NOAA OISST; this script mirrors that style for MODIS.
"""
import argparse
import os
import pathlib
import sys
import time

import pandas as pd
import requests

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from load_wq import NASA_PRODUCTS

BASE_URL = "https://oceancolor.gsfc.nasa.gov/cgi/getfile/{name}"


def resolve_token():
    token = os.environ.get("EDL_TOKEN", "").strip()
    if not token:
        home = pathlib.Path.home() / ".edl_token"
        if home.exists():
            token = home.read_text().strip()
    return token or None


def fetch(name, out, token, retries=2):
    url = BASE_URL.format(name=name)
    for attempt in range(retries + 1):
        r = requests.get(url, headers={"Authorization": f"Bearer {token}"},
                         timeout=600)
        ctype = r.headers.get("content-type", "")
        if r.status_code == 200 and "html" not in ctype:
            out.write_bytes(r.content)
            return True
        if r.status_code == 401 or (r.status_code == 200 and "html" in ctype):
            raise RuntimeError(
                "NASA rejected the token. Re-create it at "
                "https://urs.earthdata.nasa.gov/profile (API Tokens tab).")
        if attempt < retries:
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"failed to fetch {name} after retries: {r.status_code}")


def month_filenames(year, month, product):
    """NASA MODISA L3M monthly filename: A{start_y}{start_doy}{end_y}{end_doy}.L3m_MO_*."""
    d1 = (pd.Timestamp(f"{year}-{month:02d}-01") -
          pd.Timestamp(f"{year}-1-1")).days + 1
    end = pd.Timestamp(f"{year}-{month:02d}-01") + pd.offsets.MonthEnd(0)
    d2 = (end - pd.Timestamp(f"{year}-1-1")).days + 1
    spec = NASA_PRODUCTS[product]
    if product == "RRS":
        return [spec["file"].format(band=b) for b in spec["params"]]
    return [spec["file"]]


def parse_years(s):
    if "-" in s:
        a, b = s.split("-", 1)
        return list(range(int(a), int(b) + 1))
    return [int(s)]


def main():
    ap = argparse.ArgumentParser(description="Download NASA MODIS-Aqua L3M monthly files")
    ap.add_argument("--years", required=True, help="e.g. 2015 or 2015-2019")
    ap.add_argument("--products", nargs="+", default=list(NASA_PRODUCTS),
                    choices=list(NASA_PRODUCTS))
    ap.add_argument("--out-dir", default="data/raw")
    ap.add_argument("--demo-token-check", action="store_true",
                    help="validate the token with one small CHL file and exit")
    args = ap.parse_args()

    token = resolve_token()
    if not token:
        print("ERROR: no Earthdata token found.")
        print("  Create a free account: https://urs.earthdata.nasa.gov")
        print("  Then: export EDL_TOKEN=<token>  (or write to ~/.edl_token)")
        sys.exit(1)

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.demo_token_check:
        names = month_filenames(2020, 1, "CHL")
        ok = fetch(names[0], out_dir / names[0], token)
        print("Token valid." if ok else "Token invalid.")
        return

    years = parse_years(args.years)
    todo = []
    for yr in years:
        for mo in range(1, 13):
            for prod in args.products:
                todo.extend((mo, prod, n) for n in month_filenames(yr, mo, prod))

    print(f"Downloading {len(todo)} files for {years} ({args.products}) ...")
    failed = []
    for i, (mo, prod, name) in enumerate(todo, 1):
        out = out_dir / name
        if out.exists() and out.stat().st_size > 10_000:
            continue
        try:
            fetch(name, out, token)
        except RuntimeError as e:
            failed.append((mo, prod, str(e)))
            break
        if i % 24 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)} files", flush=True)

    if failed:
        print("FAILED on:", failed[0])
        sys.exit(1)
    print("Done. Files in", out_dir)


if __name__ == "__main__":
    main()
