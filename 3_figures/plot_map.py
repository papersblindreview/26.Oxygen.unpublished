"""
Map of the lakes (supplementary figure S1): training lakes and holdout lakes.

    python3 3_figures/plot_map.py      # from the repository root -> outputs/figures/S1_map.png / .pdf

Layout: (a) overview of all lakes with labelled boxes for the dense clusters, (b)-(g) zooms on those clusters,
all panels with the same shape. Training lakes = blue circles, holdout lakes = orange diamonds (drawn on top).
Borders and large lakes come from the Natural Earth files in 3_figures/map_cache (no download needed).
Note: Lake George Dome (training) and Lake George Rogers (holdout) share the same coordinates, so the
holdout diamond covers the training circle there.
"""
import json
import os

import cartopy.crs as ccrs
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

plt.rcParams.update({"font.size": 13, "axes.titlesize": 13, "legend.fontsize": 13})
# Titles get an explicit y: matplotlib's automatic title placement (which avoids top tick labels) returns
# y = inf on cartopy GeoAxes with gridline labels (matplotlib 3.11 / cartopy 0.25), so the titles vanished.

DATA_DIR = "outputs/prepared"
MAP_CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "map_cache")
OUT = "outputs/figures/S1_map"

OVERVIEW = (-126, -64, 34, 53)                      # lon min, lon max, lat min, lat max
ASPECT = 1.3                                        # width / height of every zoom panel (east-west km / north-south km)
ZOOMS = {                                           # letter: (title, centre lon, centre lat, height in degrees latitude)
    "b": ("New England", -70.95, 45.1, 4.4),
    "c": ("Western Maine", -70.25, 44.12, 1.65),
    "d": ("Twin Cities, Minnesota", -93.55, 45.0, 0.9),
    "e": ("Southern Wisconsin", -88.96, 43.22, 0.85),
    "f": ("South-central Ontario", -78.98, 45.225, 0.55),
    "g": ("Missouri", -92.6, 38.4, 4.2),
}
INSET_OF = {"c": "b"}                               # box for (c) is drawn in (b), not in (a)
TRAIN = dict(marker="o", color="#1f4e9c", edgecolor="white", size=45, lw=0.7)
HOLD = dict(marker="D", color="#f28e2b", edgecolor="black", size=80, lw=0.9)
LAND, WATER, BORDER = "#efefe9", "#d6e6f2", "#8a8a8a"
PC = ccrs.PlateCarree()


def extent_of(lon_c, lat_c, dlat):
    dlon = ASPECT * dlat / np.cos(np.radians(lat_c))
    return (lon_c - dlon / 2, lon_c + dlon / 2, lat_c - dlat / 2, lat_c + dlat / 2)


def nice_step(span, n=3):
    for s in [0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10]:
        if span / s <= n + 1:
            return s
    return 20


def load_layers():
    rd = lambda f: gpd.read_file(f"zip://{os.path.join(MAP_CACHE, f)}")
    return dict(countries=rd("ne_50m_admin_0_countries.zip"),
                states=rd("ne_50m_admin_1_states_provinces_lines.zip"),
                lakes=rd("ne_10m_lakes.zip"))


def draw_base(ax, layers, ext):
    ax.set_extent(ext, crs=PC)
    ax.set_facecolor(WATER)
    ax.add_geometries(layers["countries"].geometry, crs=PC, facecolor=LAND, edgecolor=BORDER, lw=0.8, zorder=1)
    ax.add_geometries(layers["states"].geometry, crs=PC, facecolor="none", edgecolor=BORDER, lw=0.5,
                      linestyle=":", zorder=2)
    ax.add_geometries(layers["lakes"].geometry, crs=PC, facecolor=WATER, edgecolor="#9bb7cc", lw=0.3, zorder=2)
    step_x, step_y = nice_step(ext[1] - ext[0]), nice_step(ext[3] - ext[2])
    dec = lambda s: 0 if s >= 1 else (1 if s >= 0.1 else 2)
    gl = ax.gridlines(crs=PC, draw_labels=True, lw=0.3, color="0.6", alpha=0.7, linestyle="--",
                      xlocs=np.arange(np.floor(ext[0] / step_x) * step_x, ext[1] + step_x, step_x),
                      ylocs=np.arange(np.floor(ext[2] / step_y) * step_y, ext[3] + step_y, step_y),
                      xformatter=LongitudeFormatter(number_format=f".{dec(step_x)}f"),
                      yformatter=LatitudeFormatter(number_format=f".{dec(step_y)}f"))
    gl.top_labels = gl.right_labels = False
    gl.xlabel_style = gl.ylabel_style = {"size": 10}
    gl.xpadding = gl.ypadding = 4


def draw_lakes(ax, d):
    for hold, st in [(False, TRAIN), (True, HOLD)]:
        s = d[d["holdout"] == hold]
        ax.scatter(s["lon"], s["lat"], transform=PC, marker=st["marker"], s=st["size"], facecolor=st["color"],
                   edgecolor=st["edgecolor"], linewidth=st["lw"], zorder=6 if hold else 5)


def draw_box(ax, ext, letter):
    x0, x1, y0, y1 = ext
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, transform=PC, fill=False, edgecolor="black", lw=1.3,
                           zorder=7))
    ax.text(x1, y1, f"({letter})", transform=PC, ha="left", va="bottom", fontsize=12, fontweight="bold",
            zorder=8, bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, pad=1))


def main():
    with open(os.path.join(DATA_DIR, "meta.json")) as f:
        meta = json.load(f)
    d = pd.DataFrame({"name": meta["lake_names"], "lat": meta["lake_lat"], "lon": meta["lake_lon"]})
    d["holdout"] = [i in set(meta["holdout_lake_idx"]) for i in range(len(d))]
    layers = load_layers()
    exts = {k: extent_of(*v[1:]) for k, v in ZOOMS.items()}
    proj = ccrs.Mercator()

    fig = plt.figure(figsize=(18, 18))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.25, 1, 1], hspace=0.24, wspace=0.34)   # room for the coordinate labels

    # ---- (a) overview ----
    ax = fig.add_subplot(gs[0, :], projection=proj)
    draw_base(ax, layers, OVERVIEW)
    draw_lakes(ax, d)
    for k, ext in exts.items():
        if k not in INSET_OF:
            draw_box(ax, ext, k)
    n_tr, n_ho = int((~d["holdout"]).sum()), int(d["holdout"].sum())
    ax.set_title("(a) All lakes", loc="left", fontweight="bold", fontsize=14, y=1.01)
    ax.legend(handles=[Line2D([], [], ls="", marker="o", markersize=9, markerfacecolor=TRAIN["color"],
                              markeredgecolor="white", label=f"Training lakes (n = {n_tr})"),
                       Line2D([], [], ls="", marker="D", markersize=9, markerfacecolor=HOLD["color"],
                              markeredgecolor="black", label=f"Holdout lakes (n = {n_ho})")],
              loc="lower left", frameon=True, framealpha=0.95)

    # ---- (b)-(g) zooms ----
    axes = {}
    for i, (k, (title, *_)) in enumerate(ZOOMS.items()):
        ext = exts[k]
        ax = fig.add_subplot(gs[1 + i // 3, i % 3], projection=proj)
        draw_base(ax, layers, ext)
        inside = d[d["lon"].between(ext[0], ext[1]) & d["lat"].between(ext[2], ext[3])]
        draw_lakes(ax, inside)
        nh = int(inside["holdout"].sum())
        ax.set_title(f"({k}) {title}\n{len(inside)} lakes" + (f", {nh} holdout" if nh else ""),
                     loc="left", fontweight="bold", y=1.01)
        axes[k] = ax
    for k, parent in INSET_OF.items():
        draw_box(axes[parent], exts[k], k)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT + ".pdf", bbox_inches="tight")
    covered = np.zeros(len(d), bool)
    for ext in exts.values():
        covered |= d["lon"].between(ext[0], ext[1]).values & d["lat"].between(ext[2], ext[3]).values
    print(f"saved {OUT}.png / .pdf: {n_tr} training and {n_ho} holdout lakes; "
          f"{int(covered.sum())} lakes appear in at least one zoom panel")


if __name__ == "__main__":
    main()
