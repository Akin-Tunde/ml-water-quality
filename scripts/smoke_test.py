"""Smoke test: grid, synthetic fields, feature table, labels."""
import sys
import numpy as np

sys.path.insert(0, "scripts")
from load_wq import (build_base_grid, classify_labels, make_feature_table,
                     synthetic_monthly_field)

lons, lats, lm, dist = build_base_grid()
print("grid", lons.shape, lats.shape, "ocean pct", round((~lm).mean(), 3))
f = synthetic_monthly_field(lons, lats, lm, 2018, 7, "chlor_a")
o = f[~lm]
print("chl Jun median", round(float(np.median(o)), 2),
      "p95", round(float(np.percentile(o, 95)), 2))
f2 = synthetic_monthly_field(lons, lats, lm, 2018, 2, "chlor_a")
print("chl Feb median", round(float(np.median(f2[~lm])), 2))

months = list(range(1, 13))
years = [2015] * 12
fields = [{k: synthetic_monthly_field(lons, lats, lm, 2015, m, k)
           for k in ("chlor_a", "tsm", "ab412", "sst")} for m in months]
df = make_feature_table(lons, lats, lm, dist, fields, months, years)
print("feature table", df.shape, "valid", int(df["is_valid"].sum()))
lbl, th = classify_labels(df)
print("thresholds mg/m3:", th)
vals, cnt = np.unique(lbl.values, return_counts=True)
print("class counts:", dict(zip(vals.tolist(), cnt.tolist())))
