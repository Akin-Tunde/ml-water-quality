"""Publication-quality matplotlib style for the ml-water-quality project.

Quality bar: 300 dpi exports, labeled axes with units, serif font matching
the companion repos (gulf-of-guinea-sst, shoreline-nigeria), jet-free
colormaps, coastlines on all maps.
"""
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

mpl.use("Agg")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "serif"],
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 10,
    "figure.dpi": 100,          # display dpi; export at 300 via savefig dpi
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
    "axes.grid": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# ---- Domain geometry -----------------------------------------------------
# Gulf of Guinea / Nigerian coastal domain (matches companion repos)
DOMAIN = dict(lon_min=-20, lon_max=10, lat_min=0, lat_max=12)
NIGERIA = dict(lon_min=2.5, lon_max=9.5, lat_min=3.5, lat_max=8.0)

# Key locations
LAGOS_LAGOON = (3.4, 6.45)      # (lon, lat) Lagos Lagoon
NIGER_DELTA = (6.0, 5.0)        # Niger River delta outflow
LAGOS = (3.39, 6.45)
PORT_HARCOURT = (7.0, 4.77)
CALABAR = (8.33, 4.96)

# ---- Colormaps -----------------------------------------------------------
WQ_CLASS_CMAP = plt.matplotlib.colors.ListedColormap(["#2ca02c", "#ffc72c", "#d62728"])
