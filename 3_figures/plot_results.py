"""
Step 5: figures comparing the three cases (mixture / physics / data).

    python3 3_figures/plot_results.py   # outputs/predictions/<mode>/, outputs/model/<mode>/ -> outputs/figures/

The model has a depth-dependent R20 (R20 at surface / bottom) and no separate SOD (sediment demand is in R);
terms that are not in the outputs are skipped.

Lake selection (per-lake figures)
    Lakes are grouped by maximum depth (GROUPS: shallow / mid / deep). Within each group, the seen lakes are
    ranked by their VALIDATION score of the mixture (RMSE_T / median over lakes + RMSE_O / median over lakes,
    lakes with >= MIN_VAL_OBS validation rows). The lakes inside the interquartile range of that score
    (typical lakes, neither best nor worst) are candidates; N_PER_GROUP of them are taken evenly spread over
    the IQR. If the IQR holds fewer, the lakes closest to the group median fill up. All holdout lakes are
    plotted as well. The lakes of plot_three_lakes.py (its LAKES setting) are always included in their group,
    replacing the picked lake closest to them in score. The choice is written to lake_selection.txt.
    Per-lake figures show the evaluation rows: test period for seen lakes, all rows for holdout lakes.
    Dates (one per season): the mixture's per-date error must lie in the lake's typical range (interquartile
    range of the per-date error over all its evaluation dates); among those, the best-sampled profile.

Axes: panels of one figure share the x axis wherever they show the same quantity (per row for profile
figures, the whole figure for time / step / month axes), and every axis gets at most ~5 ticks.

Physics shown: the diffusivity profile (one curve, K_O = K_T: the model uses the same K for heat and oxygen)
and the oxygen source split into production P and consumption R (+ net P - R).
Sediment oxygen demand is a bottom flux, written in the panel title.

Outputs (outputs/figures/)
    training.png              loss and val / test / holdout RMSE over training steps, per case
    physics_training.png      learned global scalars (with their bounds), K, P, R, SOD over steps
    coverage.png              coverage (top, nominal 0.90) and mean width (bottom) of the mixture's 90% intervals,
                              T and O by depth bin and month, test (out-of-fold) and holdout lakes
    map_rmse.png              lake map coloured by RMSE (seen: test period, circles; holdout: diamonds)
    heatmaps_<split>_<case>.png  RMSE by season x depth bin (5 bins), temperature and oxygen side by side;
                              split = val (seen lakes, validation period), test (seen lakes), holdout (lakes)
    do_residuals_<set>.png    mixture DO, set = test (seen lakes, test period) / holdout (all rows): predicted vs
                              observed with R^2 (1 - SS_res/SS_tot); residual (observed - predicted) against
                              observed DO, observation depth and maximum lake depth (binned median line)
    physics_pooled_K.png      diffusivity K of the mixture's physics expert over the year (by month), one column
                              per depth group; lines = three layers of the water column (top / middle / bottom,
                              by relative depth): functional boxplot across lakes of the monthly curves (modified
                              band depth; line = most typical lake, band = 50% central region)
    physics_pooled_S_agriculture.png  net source S = P - R by class of watershed agriculture (AG_CLASSES; perag
                              in data/Use_Data.csv; lakes without land-use data left out): depth x season map
                              per class and cumulative bottom-layer O2 change from May 1 per class (one row)
    physics_pooled.csv        numbers behind those figures
    boundary_seasonal.png     monthly surface heat-flux components, gas exchange, sediment O2 demand, K at
                              surface / bottom (median across lakes per depth group)
    lake_params.png           per-lake P20, R20, SOD20 against lake depth; the global scalars with their bounds
    lake_selection.txt        the chosen lakes and their RMSEs
    <group>/<id>_seasons.png  T and O profiles in four seasons (three cases, observations, mixture interval)
    <group>/<id>_physics.png  same dates: K_T / K_O profile and O2 production / consumption
    <group>/<id>_timeseries.png  near-surface and near-bottom T and O through the evaluation period
    (group = shallow / mid / deep for seen lakes, holdout for holdout lakes)
"""
import re
import json
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import LogLocator, MaxNLocator, NullFormatter

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11, "legend.fontsize": 10,
                     "figure.titlesize": 14})

DATA_DIR = "outputs/prepared"
LAND_USE = "data/Use_Data.csv"                # watershed land use (perag = % agriculture, NLCD)
# % of the watershed in agriculture, [lo, hi). One threshold at 10%: in a scan of one- and two-threshold splits
# (1-40%) it explained the most between-lake variation in the timing of the deep-water O2 loss and in the
# middle-layer loss; a second threshold added little, and the classes below ~10% did not differ.
AG_CLASSES = {"low": ("Low", 0.0, 10.0),
              "high": ("High", 10.0, np.inf)}
AG_COLOURS = {"low": "tab:green", "moderate": "goldenrod", "high": "saddlebrown"}
LETTERS = "abcdefgh"
AG_DEPTH_BINS = 5                        # relative-depth bins of the depth x season maps
AG_BOTTOM_LAYER = (0.8, 1.0)             # relative depth of the "bottom layer" (cumulative loss, timing)
OUT_DIR = "outputs/figures"


def pdir(m):
    return os.path.join("outputs", "predictions", m)


def mdir(m):
    return os.path.join("outputs", "model", m)

MODES = ["mixture", "physics", "data"]
MODE_STYLE = {"mixture": ("Mixture", "tab:red", "-"),
              "physics": ("Physics only", "tab:blue", "--"),
              "data": ("Data only", "tab:green", ":")}

GROUPS = {"shallow": ("Shallow lakes (< 12 m)", 0.0, 12.0),
          "mid": ("Mid-depth lakes (12-25 m)", 12.0, 25.0),
          "deep": ("Deep lakes (>= 25 m)", 25.0, np.inf)}
N_PER_GROUP = 10
MIN_VAL_OBS = 50


def featured_lakes():
    """The lakes of plot_three_lakes.py (LAKES there is the single source); always plotted here too.
    Imported inside rc_context so that script's font settings do not leak into these figures."""
    try:
        with plt.rc_context():
            import plot_three_lakes
        return {k: v for k, v in plot_three_lakes.LAKES.items() if v is not None}
    except Exception as e:                       # missing / broken file: plot without them
        print(f"warning: could not read LAKES from plot_three_lakes.py ({e})")
        return {}

LAKE_SEASONS = {"Winter": [12, 1, 2], "Spring": [3, 4, 5], "Summer": [6, 7, 8], "Fall": [9, 10, 11]}
MIN_PROFILE_OBS = 5
POOL_LAYERS = {"top (0-20% of max depth)": (0.0, 0.2, "tab:orange", "o"),   # relative depth, colour, marker
               "middle (40-60%)": (0.4, 0.6, "tab:purple", "s"),
               "bottom (80-100%)": (0.8, 1.0, "tab:blue", "^")}
POOL_MIN_LAKES = 3           # months with fewer lakes in a layer are left blank
SURFACE_M = 2.0              # time series: "near surface" = observations above this depth
BOTTOM_FRAC = 0.75           # "near bottom" = observations below this fraction of the lake's max depth
DEPTH_EDGES = [0, 2, 5, 10, 20, np.inf]           # RMSE heatmaps: observation-depth bins (m)
HEATMAP_SPLITS = {"val": "seen lakes, validation period", "test": "seen lakes, test period",
                  "holdout": "holdout lakes, all rows"}
HEATMAP_MIN_N = 10
VAR = {"T": ("temp", "T_pred", "Temperature (°C)", (-1, 31)),
       "O": ("do_con", "O_pred", "Dissolved oxygen (mg/L)", (-1, 20))}

# physics panels
K_LINES = [("K", "darkorange", "-", r"$K_O = K_T$")]          # one diffusivity for heat and oxygen
SOURCE_LINES = [("P", "darkgreen", "-", "production P"), ("R_neg", "saddlebrown", "-", "consumption −R"),
                ("net", "black", ":", "net P − R")]
K_TITLE = r"Diffusivity (m$^2$/d)"
S_TITLE = "Oxygen source (mg/L/d)"


# ============================================================
# Axis helpers
# ============================================================
def tidy(ax, x=True, y=False, nbins=5):
    """At most ~nbins major ticks; log axes: decades only, no minor labels."""
    for axis, on in [(ax.xaxis, x), (ax.yaxis, y)]:
        if not on:
            continue
        if axis.get_scale() == "log":
            axis.set_major_locator(LogLocator(base=10, numticks=nbins))
            axis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=50))
            axis.set_minor_formatter(NullFormatter())
        else:
            axis.set_major_locator(MaxNLocator(nbins=nbins))


def date_axis(ax):
    loc = mdates.AutoDateLocator(minticks=3, maxticks=6)
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))


def month_axis(ax):
    ax.set_xticks([1, 4, 7, 10])
    ax.set_xticklabels(["Jan", "Apr", "Jul", "Oct"])
    ax.set_xlim(0.5, 12.5)


def legend_below(fig, handles, ncol=None, fontsize=None):
    fig.legend(handles=handles, loc="lower center", ncol=ncol or len(handles), frameon=False,
               bbox_to_anchor=(0.5, -0.02), fontsize=fontsize)


def mode_handles(modes, band=True, obs=True):
    h = [plt.Line2D([], [], color=MODE_STYLE[m][1], ls=MODE_STYLE[m][2], lw=2, label=MODE_STYLE[m][0]) for m in modes]
    if band:
        h.append(Patch(color=MODE_STYLE["mixture"][1], alpha=0.2, label="90% interval (mixture)"))
    if obs:
        h.append(plt.Line2D([], [], color="k", marker="o", ls="", label="observed"))
    return h


def line_handles(lines):
    return [plt.Line2D([], [], color=c, ls=ls, lw=2, label=lab) for _, c, ls, lab in lines]


# ============================================================
# Loading
# ============================================================
def read(path, **kw):
    return pd.read_csv(path, parse_dates=["date"], **kw) if os.path.exists(path) else None


def load():
    with open(os.path.join(DATA_DIR, "meta.json")) as f:
        meta = json.load(f)
    lakes = pd.DataFrame({"lake_id": meta["lake_ids"], "name": meta["lake_names"], "bottom": meta["lake_bottom"],
                          "lat": meta["lake_lat"], "lon": meta["lake_lon"]})
    lakes["holdout"] = [i in set(meta["holdout_lake_idx"]) for i in range(len(lakes))]
    if os.path.exists(LAND_USE):                 # % agriculture in the watershed (US lakes only)
        lakes = lakes.merge(pd.read_csv(LAND_USE, usecols=["lake_id", "perag"]), on="lake_id", how="left")
    lakes["group"] = pd.cut(lakes["bottom"], [g[1] for g in GROUPS.values()] + [np.inf],
                            labels=list(GROUPS), right=False).astype(str)
    pred, logs, cfgs = {}, {}, {}
    for m in MODES:
        p = read(f"{pdir(m)}/predictions.csv")
        if p is None:
            print(f"warning: {pdir(m)}/predictions.csv missing, case skipped")
            continue
        pred[m] = p
        if os.path.exists(f"{mdir(m)}/training_log.csv"):
            logs[m] = pd.read_csv(f"{mdir(m)}/training_log.csv")
            with open(f"{mdir(m)}/config.json") as f:
                cfgs[m] = json.load(f)
    if "mixture" not in pred:
        raise FileNotFoundError(f"{pdir('mixture')}/predictions.csv is required")
    bnd = read(f"{pdir('mixture')}/boundary.csv")
    glob = None
    if os.path.exists(f"{pdir('mixture')}/physics_globals.json"):
        with open(f"{pdir('mixture')}/physics_globals.json") as f:
            glob = json.load(f)
    return meta, lakes, pred, logs, cfgs, bnd, glob


def load_profiles(lake_ids):
    """profiles.csv of every case, only the chosen lakes (read in chunks to keep memory low)."""
    prof = {}
    for m in MODES:
        path = f"{pdir(m)}/profiles.csv"
        if not os.path.exists(path):
            continue
        parts = [c[c["lake_id"].isin(lake_ids)] for c in pd.read_csv(path, parse_dates=["date"], chunksize=500_000)]
        prof[m] = add_source(pd.concat(parts, ignore_index=True))
    return prof


def add_source(p):
    if "P" in p and "R" in p:
        p = p.assign(R_neg=-p["R"], net=p["P"] - p["R"])
    return p


def load_profiles_all(cols):
    """Mixture profiles of every lake, only the columns needed for the pooled figures."""
    path = f"{pdir('mixture')}/profiles.csv"
    if not os.path.exists(path):
        return None
    return add_source(pd.read_csv(path, parse_dates=["date"], usecols=lambda c: c in set(cols)))


# ============================================================
# Lake selection
# ============================================================
rmse = lambda a, b: float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def lake_rmse(p, split):
    d = p[p["split"] == split]
    g = d.groupby("lake_id")
    return pd.DataFrame({"n": g.size(), "T": g.apply(lambda x: rmse(x["T_pred"], x["temp"])),
                         "O": g.apply(lambda x: rmse(x["O_pred"], x["do_con"]))})


def select_lakes(lakes, pred):
    val = lake_rmse(pred["mixture"], "val")
    val = val[val["n"] >= MIN_VAL_OBS]
    val["score"] = val["T"] / val["T"].median() + val["O"] / val["O"].median()
    names = lakes.set_index("lake_id")["name"]
    featured = featured_lakes()
    chosen, lines = {}, []
    for key, (label, *_) in GROUPS.items():
        ids = lakes.loc[(lakes["group"] == key) & ~lakes["holdout"], "lake_id"]
        s = val.loc[val.index.intersection(ids), "score"].sort_values()
        if s.empty:
            chosen[key] = []
            continue
        q1, med, q3 = s.quantile([0.25, 0.5, 0.75])
        inside = s[(s >= q1) & (s <= q3)]
        if len(inside) >= N_PER_GROUP:
            pick = inside.iloc[np.unique(np.round(np.linspace(0, len(inside) - 1, N_PER_GROUP)).astype(int))]
        else:
            rest = (s.drop(inside.index) - med).abs().sort_values()
            pick = pd.concat([inside, s[rest.index[:N_PER_GROUP - len(inside)]]]).sort_values()
        feat = featured.get(key)
        if feat is not None and feat not in pick.index and feat in s.index:
            # swap in the featured lake for the picked lake closest to it in score, keeping N_PER_GROUP
            drop = (pick - s[feat]).abs().idxmin() if len(pick) >= N_PER_GROUP else None
            pick = pd.concat([pick.drop(drop) if drop is not None else pick, s[[feat]]]).sort_values()
        chosen[key] = pick.index.tolist()
        lines.append(f"\n{label}: {len(s)} seen lakes with >= {MIN_VAL_OBS} validation rows; validation score IQR "
                     f"[{q1:.2f}, {q3:.2f}], median {med:.2f}; {len(inside)} inside the IQR, {len(pick)} plotted")
        for lid in pick.index:
            lines.append(f"   {lid:>5}  {names[lid]:<28s} score {s[lid]:.2f}"
                         f"{'' if q1 <= s[lid] <= q3 else '  (outside IQR, filled)'}"
                         f"{'  [featured in three_lakes.png]' if lid == feat else ''}")
        if feat is not None and feat not in s.index:
            lines.append(f"   warning: featured lake {feat} has < {MIN_VAL_OBS} validation rows or is not in this group")
    chosen["holdout"] = lakes.loc[lakes["holdout"], "lake_id"].tolist()
    lines.append(f"\nHoldout lakes: {len(chosen['holdout'])} (all plotted)")
    return chosen, lines


# ============================================================
# Global figures
# ============================================================
def plot_training(logs):
    panels = [("loss", "training loss", True), ("val_T_rmse", "validation RMSE T (°C)", False),
              ("test_T_rmse", "test RMSE T (°C)", False), ("hold_T_rmse", "holdout RMSE T (°C)", False),
              (None, None, False), ("val_O_rmse", "validation RMSE O (mg/L)", False),
              ("test_O_rmse", "test RMSE O (mg/L)", False), ("hold_O_rmse", "holdout RMSE O (mg/L)", False)]
    fig, axes = plt.subplots(2, 4, figsize=(18, 8), sharex=True)
    for ax, (col, title, log) in zip(axes.ravel(), panels):
        if col is None:
            ax.axis("off")
            continue
        for m, lg in logs.items():
            if col in lg:
                ax.plot(lg["step"], lg[col], color=MODE_STYLE[m][1], ls=MODE_STYLE[m][2], lw=1.8)
        ax.set_title(title)
        if log:
            ax.set_yscale("log")
        tidy(ax, x=True, y=not log)
    for ax in axes[-1]:
        ax.set_xlabel("step")
    axes[0, 3].sharey(axes[0, 2])          # same scale for test and holdout RMSE
    axes[1, 3].sharey(axes[1, 2])
    legend_below(fig, mode_handles(list(logs), band=False, obs=False))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(OUT_DIR, "training.png"), dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_physics_training(logs, cfgs):
    modes = [m for m in ["mixture", "physics"] if m in logs]
    if not modes:
        return
    scal = list(cfgs[modes[0]].get("scalars", {}))          # learned global scalars (original model only)
    extra = [("K_top", "median K, top 20% (m²/d)", True), ("K_deep", "median K, below 60% (m²/d)", True),
             ("K_corr_abs", "|K correction| (decades)", False), ("P", "mean P (mg/L/d)", False),
             ("R", "mean R (mg/L/d)", False), ("R_top", "mean R, top 20% (mg/L/d)", False),
             ("R_deep", "mean R, below 60% (mg/L/d)", False), ("S_top", "mean net source S, top 20% (mg/L/d)", False),
             ("S_deep", "mean net source S, below 60% (mg/L/d)", False), ("gas", "mean gas flux (g/m²/d)", False),
             ("SOD", "mean SOD (g/m²/d)", False),
             ("Q_ns", "mean surface heat flux (W/m²)", False)]
    extra = [e for e in extra if any(e[0] in logs[m] for m in modes)]     # only what this model logs
    n = len(scal) + len(extra)
    nc = 5
    nr = int(np.ceil(n / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(4 * nc, 3.2 * nr), sharex=True)
    axes = axes.ravel()
    for i, name in enumerate(scal):
        ax = axes[i]
        lo, hi, init = cfgs[modes[0]]["scalars"][name]
        ax.axhspan(lo, hi, color="0.92", zorder=0)
        ax.axhline(init, color="0.6", lw=0.8, ls=":")
        for m in modes:
            ax.plot(logs[m]["step"], logs[m][name], color=MODE_STYLE[m][1], ls=MODE_STYLE[m][2])
        ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
        ax.set_title(f"{name}  [{lo:g}, {hi:g}]")
        tidy(ax, x=True, y=True, nbins=4)
    for j, (col, title, log) in enumerate(extra):
        ax = axes[len(scal) + j]
        for m in modes:
            if col in logs[m]:
                ax.plot(logs[m]["step"], logs[m][col], color=MODE_STYLE[m][1], ls=MODE_STYLE[m][2])
        ax.set_title(title)
        if log:
            ax.set_yscale("log")
        tidy(ax, x=True, y=True, nbins=4)
    for ax in axes[n:]:
        ax.axis("off")
    for ax in axes[max(0, n - nc):n]:
        ax.set_xlabel("step")
    fig.suptitle("Physics during training (grey band = allowed range, dotted = initial value)")
    legend_below(fig, mode_handles(modes, band=False, obs=False))
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(os.path.join(OUT_DIR, "physics_training.png"), dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_coverage():
    """Top row: empirical coverage of the mixture's 90% intervals (dashed = nominal 0.90); bottom row: mean
    interval width. Columns: temperature by depth / month, oxygen by depth / month. Bars: test (out-of-fold)
    and holdout lakes."""
    path = f"{pdir('mixture')}/coverage.csv"
    if not os.path.exists(path):
        return
    cov = pd.read_csv(path)
    sets = list(cov["set"].unique())
    cols = [("T", "depths"), ("T", "month"), ("O", "depths"), ("O", "month")]
    names = {"T": ("Temperature", "°C"), "O": ("Dissolved oxygen", "mg/L")}
    style = [dict(color="tab:red", edgecolor="k", linewidth=0.6),                          # solid
             dict(facecolor="0.85", edgecolor="0.2", hatch="///", linewidth=0.6)]           # hatched (B/W safe)
    fonts = {"font.size": 14, "axes.titlesize": 16, "axes.labelsize": 15, "xtick.labelsize": 13,
             "ytick.labelsize": 13, "legend.fontsize": 15}
    with plt.rc_context(fonts):
        _coverage_figure(cov, sets, cols, names, style)


def _coverage_figure(cov, sets, cols, names, style):
    fig, axes = plt.subplots(2, 4, figsize=(21, 9), sharex="col", sharey="row")
    for c, (var, by) in enumerate(cols):
        for r, what in enumerate(["coverage", "mean_width"]):
            ax = axes[r, c]
            w = 0.8 / len(sets)
            sel = cov[(cov["variable"] == var) & (cov["by"] == by)]
            cats = sorted(sel["group"].unique(),                       # every group of any set, in order
                          key=lambda g: int(g) if by == "month" else float(re.match(r"[>]?([\d.]+)", g).group(1)))
            x = np.arange(len(cats))
            for k, s in enumerate(sets):
                d = sel[sel["set"] == s].set_index("group").reindex(cats)
                ax.bar(x + (k - (len(sets) - 1) / 2) * w, d[what].to_numpy(), width=w, label=s,
                       **style[k % len(style)])
            ax.set_xticks(x)
            if by == "month":
                ax.set_xticklabels([str(g) for g in cats])
            else:
                ax.set_xticklabels([g.replace(" m", "") for g in cats], rotation=45, ha="right")
            if what == "coverage":
                ax.axhline(0.9, color="k", ls="--", lw=1)
                ax.set_ylim(0, 1.02)
                ax.set_title(f"{names[var][0]}, by {'depth' if by == 'depths' else 'month'}")
                if c == 0:
                    ax.set_ylabel("coverage (nominal 0.90)")
            else:
                ax.set_ylabel(f"mean width ({names[var][1]})")
                ax.set_xlabel("depth (m)" if by == "depths" else "month")
            tidy(ax, x=False, y=True)
            ax.tick_params(labelleft=True)                      # shared scale, but units differ (°C / mg/L)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(h), frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "coverage.png"), dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_map(lakes, pred):
    modes = list(pred)
    fig, axes = plt.subplots(2, len(modes), figsize=(6 * len(modes), 9), squeeze=False, sharex=True, sharey=True)
    for r, var in enumerate(["T", "O"]):
        vals = {m: pd.concat([lake_rmse(pred[m], "test")[var], lake_rmse(pred[m], "holdout")[var]]) for m in modes}
        vmax = np.nanpercentile(np.concatenate([v.values for v in vals.values()]), 95)
        for c, m in enumerate(modes):
            ax = axes[r, c]
            d = lakes.set_index("lake_id").join(vals[m].rename("rmse")).dropna(subset=["rmse"])
            for ho, mk, sz in [(False, "o", 30), (True, "D", 60)]:
                s = d[d["holdout"] == ho]
                sc = ax.scatter(s["lon"], s["lat"], c=s["rmse"], cmap="viridis_r", vmin=0, vmax=vmax, marker=mk,
                                s=sz, edgecolor="k", lw=0.4)
            ax.set_title(f"{MODE_STYLE[m][0]}: RMSE {var}")
            tidy(ax, x=True, y=True)
        fig.colorbar(sc, ax=axes[r, :], shrink=0.8, label=f"RMSE {var} ({'°C' if var == 'T' else 'mg/L'})")
    for ax in axes[-1]:
        ax.set_xlabel("longitude")
    for ax in axes[:, 0]:
        ax.set_ylabel("latitude")
    fig.suptitle("Test-period RMSE (circles: seen lakes) and holdout lakes (diamonds)")
    fig.savefig(os.path.join(OUT_DIR, "map_rmse.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_heatmaps(pred):
    """One figure per split and case: RMSE by season (Winter = DJF, Spring, Summer, Fall) x depth bin,
    temperature | oxygen side by side.
    One colour scale (0 to the 95th percentile of all cells) shared by T, O, every case and every split;
    a horizontal colourbar under each panel."""
    labels = [f"{DEPTH_EDGES[i]:g}-{DEPTH_EDGES[i + 1]:g}" if np.isfinite(DEPTH_EDGES[i + 1])
              else f">{DEPTH_EDGES[i]:g}" for i in range(len(DEPTH_EDGES) - 1)]
    seasons = list(LAKE_SEASONS)
    season_of = {mo: i for i, ms in enumerate(LAKE_SEASONS.values()) for mo in ms}
    tabs = {}
    for m, p in pred.items():
        p = p.assign(db=np.digitize(p["depth"], DEPTH_EDGES[1:-1]), mo=p["date"].dt.month.map(season_of))
        for split in HEATMAP_SPLITS:
            d = p[p["split"] == split]
            if d.empty:
                continue
            for var in ["T", "O"]:
                obs, prd = VAR[var][:2]
                t = (d.groupby(["db", "mo"])
                     .apply(lambda x: rmse(x[prd], x[obs]) if len(x) >= HEATMAP_MIN_N else np.nan).unstack())
                tabs[(m, split, var)] = t.reindex(index=range(len(labels)), columns=range(len(seasons)))
    vmax_all = float(np.nanpercentile(np.concatenate([t.values.ravel() for t in tabs.values()]), 95))
    vmax = {"T": vmax_all, "O": vmax_all}
    for m in pred:
        for split, desc in HEATMAP_SPLITS.items():
            if (m, split, "T") not in tabs:
                continue
            fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharex=True, sharey=True)
            for ax, var in zip(axes, ["T", "O"]):
                t = tabs[(m, split, var)].values
                im = ax.imshow(t, cmap="magma_r", vmin=0, vmax=vmax[var], aspect="auto")
                for (i, j), v in np.ndenumerate(t):
                    if np.isfinite(v):
                        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=12,
                                color="w" if v > 0.6 * vmax[var] else "k")
                ax.set_xticks(range(len(seasons)))
                ax.set_xticklabels(seasons)
                ax.set_yticks(range(len(labels)))
                ax.set_yticklabels(labels)
                ax.set_title("Temperature (°C)" if var == "T" else "Dissolved oxygen (mg/L)")
                fig.colorbar(im, ax=ax, orientation="horizontal", location="bottom", shrink=0.9, pad=0.15,
                             label="RMSE (°C)" if var == "T" else "RMSE (mg/L)")
            axes[0].set_ylabel("observation depth (m)")
            axes[1].tick_params(axis="y", left=False, labelleft=False)      # depth labels on the left panel only
            fig.suptitle(f"{MODE_STYLE[m][0]}: RMSE by season and depth, {desc} "
                         f"(blank: < {HEATMAP_MIN_N} observations)")
            fig.savefig(os.path.join(OUT_DIR, f"heatmaps_{split}_{m}.png"), dpi=130, bbox_inches="tight")
            plt.close(fig)


def binned_median(x, y, n_bins=20, min_n=50):
    """Median of y in quantile bins of x (bins with fewer than min_n points dropped); returns (x_mid, median)."""
    edges = np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)))
    b = np.clip(np.digitize(x, edges[1:-1]), 0, len(edges) - 2)
    g = pd.DataFrame({"b": b, "x": x, "y": y}).groupby("b")
    s = g.agg(x=("x", "median"), y=("y", "median"), n=("y", "size"))
    s = s[s["n"] >= min_n]
    return s["x"].values, s["y"].values


def plot_do_residuals(lakes, pred):
    """DO of the mixture, one figure per evaluation set (test period of the seen lakes, all rows of the holdout
    lakes): (a) predicted against observed, with R^2 = 1 - SS_res / SS_tot (against the 1:1 line, not the
    squared correlation); residual = observed - predicted against (b) observed DO, (c) observation depth and
    (d) maximum lake depth. Points are single observations; black line = median residual in quantile bins."""
    p = pred["mixture"].merge(lakes[["lake_id", "bottom"]], on="lake_id")
    for split, desc in [("test", "test period, seen lakes"), ("holdout", "holdout lakes, all observations")]:
        d = p[(p["split"] == split)].dropna(subset=["do_con", "O_pred"])
        if d.empty:
            continue
        obs, prd = d["do_con"].values, d["O_pred"].values
        res = obs - prd
        r2 = 1 - np.sum(res ** 2) / np.sum((obs - obs.mean()) ** 2)
        pts = dict(s=2, alpha=0.08 if len(d) > 20_000 else 0.25, color="tab:blue", lw=0, rasterized=True)
        fig, axes = plt.subplots(2, 2, figsize=(11, 9))
        ax = axes[0, 0]
        ax.scatter(obs, prd, **pts)
        hi = float(np.nanpercentile(np.r_[obs, prd], 99.9)) * 1.05
        ax.plot([0, hi], [0, hi], color="k", lw=1, ls="--")
        ax.set(xlim=(0, hi), ylim=(0, hi), xlabel="observed DO (mg/L)", ylabel="predicted DO (mg/L)",
               title="(a) Predicted vs observed")
        ax.set_aspect("equal")
        ax.text(0.04, 0.96, f"$R^2$ = {r2:.3f}\nRMSE = {np.sqrt(np.mean(res ** 2)):.2f} mg/L\nn = {len(d):,}",
                transform=ax.transAxes, ha="left", va="top")
        panels = [(axes[0, 1], obs, "observed DO (mg/L)", "(b) Residual vs observed DO", False),
                  (axes[1, 0], d["depth"].values, "observation depth (m)", "(c) Residual vs observation depth",
                   False),
                  (axes[1, 1], d["bottom"].values, "maximum lake depth (m)", "(d) Residual vs maximum lake depth",
                   True)]
        lim = float(np.nanpercentile(np.abs(res), 99.9)) * 1.05
        for ax, x, xlabel, title, log in panels:
            ax.scatter(x, res, **pts)
            xm, ym = binned_median(np.log10(x) if log else x, res)
            ax.plot(10 ** xm if log else xm, ym, color="k", lw=2)
            ax.axhline(0, color="k", lw=0.8, ls="--")
            if log:
                ax.set_xscale("log")
            ax.set(ylim=(-lim, lim), xlabel=xlabel, title=title)
            tidy(ax, x=True, y=True)
            if log:                                  # plain depth labels instead of 10^1, 10^2
                ticks = [t for t in [2, 5, 10, 20, 50, 100, 200] if x.min() <= t * 1.2 and t <= x.max() * 1.2]
                ax.set_xticks(ticks)
                ax.set_xticklabels([f"{t:g}" for t in ticks])
        axes[0, 1].set_xlim(0, hi)                   # same DO range as (a)
        axes[0, 1].set_ylabel("residual, observed − predicted (mg/L)")
        axes[1, 0].set_ylabel("residual, observed − predicted (mg/L)")
        tidy(axes[0, 0], x=True, y=True)
        legend_below(fig, [plt.Line2D([], [], color="tab:blue", marker="o", ls="", ms=4, label="observation"),
                           plt.Line2D([], [], color="k", lw=1, ls="--", label="1:1 line / zero residual"),
                           plt.Line2D([], [], color="k", lw=2, label="median residual (binned)")])
        fig.suptitle(f"Mixture: dissolved oxygen, {desc}")
        fig.tight_layout(rect=(0, 0.04, 1, 0.97))
        fig.savefig(os.path.join(OUT_DIR, f"do_residuals_{split}.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)


def lake_curves(d, col, log=False):
    """Lakes x months (1-12) table of each lake's monthly median of `col` (log10 if `log`). Months with fewer
    than POOL_MIN_LAKES lakes are dropped; lakes missing any of the remaining months are left out, so every
    curve is complete on the same months."""
    x = np.log10(d[col]) if log else d[col]
    c = x.groupby([d["lake_id"], d["month"]]).median().unstack().reindex(columns=range(1, 13))
    c = c.loc[:, c.notna().sum() >= POOL_MIN_LAKES]
    return c.dropna()


def functional_boxplot(curves, factor=1.5):
    """Functional boxplot (Sun & Genton 2011) of the rows of `curves` (n curves x T points), ranked by modified
    band depth (bands of two curves). Returns the deepest curve (median), the envelope of the 50% deepest
    curves (central region), the envelope of the non-outlying curves (whiskers) and the outlier mask: curves
    outside the central region inflated by `factor` x its width at any point."""
    x = np.asarray(curves, float)
    n = len(x)
    r = x.argsort(axis=0).argsort(axis=0) + 1                    # rank of each curve at each point, 1..n
    depth = ((n - r) * (r - 1) + (n - 1)).mean(axis=1) / (n * (n - 1) / 2)
    order = np.argsort(-depth)
    core = x[order[:int(np.ceil(0.5 * n))]]
    lo, hi = core.min(axis=0), core.max(axis=0)
    fence_lo, fence_hi = lo - factor * (hi - lo), hi + factor * (hi - lo)
    out = ((x < fence_lo) | (x > fence_hi)).any(axis=1)
    keep = x[~out]
    return dict(median=x[order[0]], lo=lo, hi=hi, wlo=keep.min(axis=0), whi=keep.max(axis=0), outliers=out)


def draw_fbplot(ax, d, col, log, colour, marker):
    """Functional boxplot across lakes of the monthly curves of `col`, reduced to the most typical curve
    (line) and the 50% central region (band). Returns (curves table, boxplot dict) or None if too few lakes."""
    c = lake_curves(d, col, log)
    if len(c) < POOL_MIN_LAKES:
        return None
    fb = functional_boxplot(c.values)
    back = (lambda v: 10 ** v) if log else (lambda v: v)
    months = np.arange(1, 13)
    on = lambda v: pd.Series(back(v), index=c.columns).reindex(months).values   # gaps where months dropped
    ax.fill_between(months, on(fb["lo"]), on(fb["hi"]), color=colour, alpha=0.2, lw=0)
    ax.plot(months, on(fb["median"]), color=colour, lw=2, marker=marker, ms=6)
    return c, fb


def plot_physics_K(p):
    """Diffusivity K over the year: functional boxplot across lakes, one column per depth group, one curve +
    band per layer of the water column. Returns the CSV rows."""
    fig, axes = plt.subplots(1, len(GROUPS), figsize=(5.5 * len(GROUPS), 5.2), squeeze=False, sharex=True,
                             sharey=True)
    axes = axes[0]
    rows = []
    for ax, (gkey, (glabel, *_)) in zip(axes, GROUPS.items()):
        dg = p[p["group"] == gkey]
        for lname, (lo, hi, colour, marker) in POOL_LAYERS.items():
            res = draw_fbplot(ax, dg[(dg["zr"] >= lo) & (dg["zr"] <= hi)], "K", True, colour, marker)
            if res is None:
                continue
            curves, fb = res
            for i, m in enumerate(curves.columns):
                rows.append(dict(group=gkey, layer=lname, term="K", month=m, median=10 ** fb["median"][i],
                                 central_lo=10 ** fb["lo"][i], central_hi=10 ** fb["hi"][i],
                                 n_lakes=len(curves)))
        ax.set_yscale("log")
        month_axis(ax)
        tidy(ax, x=False, y=True)
        ax.set_title(f"{glabel}\n{dg['lake_id'].nunique()} lakes")
    axes[0].set_ylabel(r"Diffusivity K (m$^2$/d)")
    for ax in axes[1:]:
        ax.tick_params(axis="y", labelleft=False)
    fig.suptitle("Diffusivity of the mixture's physics expert over the year (functional boxplot across lakes: "
                 "line = most typical lake, band = 50% central region)")
    legend_below(fig, [plt.Line2D([], [], color=c, lw=2, marker=mk, ms=7, label=n)
                       for n, (_, _, c, mk) in POOL_LAYERS.items()])
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(os.path.join(OUT_DIR, "physics_pooled_K.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)
    return rows


def ag_range(lo, hi):
    return f"< {hi:g}%" if lo == 0 else (f"≥ {lo:g}%" if not np.isfinite(hi) else f"{lo:g}-{hi:g}%")


def bottom_cumulative(p, ids):
    """Per lake: cumulative net O2 change (mg/L) in the bottom layer from May 1 to the end of each month
    May-Sep (monthly median S x days in month). Lakes missing any of these months are left out.
    Returns a DataFrame lakes x [4.5 (= May 1), 5.5, ..., 9.5 (= Sep 30)]."""
    lo, hi = AG_BOTTOM_LAYER
    d = p[p["lake_id"].isin(ids) & (p["zr"] >= lo) & (p["zr"] <= hi) & p["month"].between(5, 9)]
    s = d.groupby(["lake_id", "month"])["net"].median().unstack().reindex(columns=range(5, 10)).dropna()
    days = np.array([31, 30, 31, 31, 30])
    cum = np.cumsum(s.values * days, axis=1)
    return pd.DataFrame(np.c_[np.zeros(len(s)), cum], index=s.index, columns=np.arange(4.5, 10.0, 1.0))


def plot_physics_S_agriculture(p):
    """Net oxygen source S = P - R by watershed agriculture (AG_CLASSES; lakes without land-use data left out).
    (a) one depth x season map per class (AG_DEPTH_BINS relative-depth bins x Winter / Spring / Summer / Fall):
        median across lakes of S (each lake = its own median first), value written in each cell
    (b) cumulative net O2 change in the bottom layer from May 1: median per class, band = IQR
    All panels on one row.
    Fixed thresholds rather than terciles: the share is very skewed (median ~4%). Returns the CSV rows."""
    if "perag" not in p:
        return []
    ag = p.groupby("lake_id")["perag"].first().dropna()
    if len(ag) < 9:
        return []
    classes = {k: (lab, lo, hi, ag.index[(ag >= lo) & (ag < hi)]) for k, (lab, lo, hi) in AG_CLASSES.items()}
    classes = {k: v for k, v in classes.items() if len(v)}
    k = len(classes)
    zedges = np.linspace(0, 1, AG_DEPTH_BINS + 1)
    p = p[p["lake_id"].isin(ag.index)].assign(
        zb=lambda x: np.clip(np.digitize(x["zr"], zedges[1:-1]), 0, AG_DEPTH_BINS - 1))
    seasons = list(LAKE_SEASONS)                              # Winter (DJF), Spring, Summer, Fall
    season_of = {m: i for i, ms in enumerate(LAKE_SEASONS.values()) for m in ms}
    p = p.assign(season=p["month"].map(season_of))
    rows, maps = [], {}
    for key, (lab, lo, hi, ids) in classes.items():
        per_lake = p[p["lake_id"].isin(ids)].groupby(["lake_id", "zb", "season"])["net"].median()
        g = per_lake.groupby(level=["zb", "season"])
        med = g.median().unstack().reindex(index=range(AG_DEPTH_BINS), columns=range(len(seasons)))
        n = g.size().unstack().reindex(index=range(AG_DEPTH_BINS), columns=range(len(seasons))).fillna(0)
        med = med.where(n >= POOL_MIN_LAKES)
        maps[key] = med
        for (b, si), v in med.stack().items():
            rows.append(dict(group=f"agriculture_{key}", layer=f"rel. depth {zedges[b]:.1f}-{zedges[b + 1]:.1f}",
                             term="net", season=seasons[si], median=v, n_lakes=int(n.at[b, si])))
    vmax = float(np.nanpercentile(np.abs(np.concatenate([m.values.ravel() for m in maps.values()])), 98))

    # one row: k depth x season maps (+ their colour bar), then the cumulative bottom-layer change
    fig = plt.figure(figsize=(5.0 * k + 7.5, 5.8))
    outer = fig.add_gridspec(1, 2, width_ratios=[k + 0.08, 1.35], wspace=0.42)
    left = outer[0, 0].subgridspec(1, k + 1, width_ratios=[1] * k + [0.06], wspace=0.08)
    heat = [fig.add_subplot(left[0, c]) for c in range(k)]
    for c, (ax, (key, (lab, lo, hi, ids))) in enumerate(zip(heat, classes.items())):
        vals = maps[key].values
        im = ax.pcolormesh(np.arange(len(seasons) + 1), zedges, vals, cmap="RdBu", vmin=-vmax, vmax=vmax,
                           shading="flat", edgecolors="w", linewidth=0.5)
        for (b, si), v in np.ndenumerate(vals):
            if np.isfinite(v):
                ax.text(si + 0.5, 0.5 * (zedges[b] + zedges[b + 1]), f"{v:.3f}".replace("-0.000", "0.000"),
                        ha="center", va="center",
                        fontsize=11, color="w" if abs(v) > 0.6 * vmax else "k")
        ax.set_ylim(1, 0)
        ax.set_xticks(np.arange(len(seasons)) + 0.5)
        ax.set_xticklabels(seasons)
        ax.set_yticks(zedges)
        ax.set_title(f"({LETTERS[c]}) {lab} ({ag_range(lo, hi)})")
        if c == 0:
            ax.set_ylabel("relative depth")
        else:
            ax.tick_params(axis="y", labelleft=False)
    fig.colorbar(im, cax=fig.add_subplot(left[0, k]), label="net source S = P − R (mg/L/d)")

    # cumulative bottom-layer change
    ax = fig.add_subplot(outer[0, 1])
    for key, (lab, lo, hi, ids) in classes.items():
        cum = bottom_cumulative(p, ids)
        if len(cum) < POOL_MIN_LAKES:
            continue
        q = cum.quantile([0.25, 0.5, 0.75])
        ax.plot(cum.columns, q.loc[0.5], color=AG_COLOURS[key], lw=2.5, marker="o", ms=5,
                label=f"{lab} ({ag_range(lo, hi)}), {len(cum)} lakes")
        ax.fill_between(cum.columns, q.loc[0.25], q.loc[0.75], color=AG_COLOURS[key], alpha=0.15)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(np.arange(4.5, 10.0, 1.0))
    ax.set_xticklabels(["May 1", "Jun 1", "Jul 1", "Aug 1", "Sep 1", "Oct 1"])
    ax.set_ylabel(f"cumulative net O$_2$ change (mg/L)")
    ax.set_title(f"({LETTERS[k]}) Bottom {100 * (1 - AG_BOTTOM_LAYER[0]):.0f}% of the water column")
    ax.legend(loc="lower left")
    tidy(ax, x=False, y=True)
    fig.suptitle(f"Net oxygen source of the mixture's physics expert by watershed agriculture "
                 f"({len(ag)} lakes with land-use data)", y=1.02)
    fig.savefig(os.path.join(OUT_DIR, "physics_pooled_S_agriculture.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)
    return rows


POOL_FONTS = {"font.size": 14, "axes.titlesize": 16, "axes.labelsize": 15, "xtick.labelsize": 13,
              "ytick.labelsize": 13, "legend.fontsize": 14, "figure.titlesize": 17}


def plot_physics_pooled(*args, **kw):
    """Pooled physics figures with larger fonts than the other overview figures."""
    with plt.rc_context(POOL_FONTS):
        _plot_physics_pooled(*args, **kw)


def _plot_physics_pooled(lakes, prof):
    """Seasonal cycle in three layers (relative depth): diffusivity by depth group and net oxygen source by
    class of watershed agriculture; the numbers go to physics_pooled.csv."""
    if prof is None or "K" not in prof:
        return
    p = prof.merge(lakes[[c for c in ["lake_id", "bottom", "group", "perag"] if c in lakes]], on="lake_id")
    p["zr"] = np.clip(p["depth"] / p["bottom"], 0, 1)
    p["month"] = p["date"].dt.month
    rows = plot_physics_K(p) + plot_physics_S_agriculture(p)
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "physics_pooled.csv"), index=False, float_format="%.5g")


def plot_boundary_seasonal(lakes, bnd):
    if bnd is None:
        return
    b = bnd.merge(lakes[["lake_id", "group"]], on="lake_id").assign(month=lambda x: x["date"].dt.month)
    panels = [("Surface heat flux (W/m²)", [("Q_ns", "black", "total non-penetrative"), ("Q_lw", "purple", "longwave"),
                                            ("Q_sensible", "orangered", "sensible"), ("Q_latent", "teal", "latent")], False),
              ("O2 fluxes (g/m²/d)", [("gas_flux", "steelblue", "air-water (+ = into lake)"),
                                     ("sod", "saddlebrown", "sediment demand (sink)")], False),
              ("K (m²/d)", [("K_surf", "darkorange", "surface"), ("K_bot", "purple", "bottom")], True),
              ("Surface / bottom O (mg/L)", [("O_sat_surf", "0.5", "saturation"), ("O_surf", "steelblue", "surface"),
                                             ("O_bot", "saddlebrown", "bottom")], False),
              ("O2 source rates (mg/L/d)", [("S_surf", "teal", "net source S, surface"),
                                            ("S_bot", "saddlebrown", "net source S, bottom"),
                                            ("P20", "darkgreen", "P20 (at 20 °C)"), ("R20", "saddlebrown", "R20 (at 20 °C)"),
                                            ("R20_surf", "peru", "R20 surface (at 20 °C)"),
                                            ("R20_bot", "saddlebrown", "R20 bottom (at 20 °C)")], False)]
    # keep only the terms this model writes; drop panels left empty
    panels = [(t, [l for l in lines if l[0] in b], log) for t, lines, log in panels]
    panels = [pn for pn in panels if pn[1]]
    fig, axes = plt.subplots(len(GROUPS), len(panels), figsize=(5 * len(panels), 3.6 * len(GROUPS)),
                             squeeze=False, sharex=True, sharey="col")
    for r, (gkey, (glabel, *_)) in enumerate(GROUPS.items()):
        d = b[b["group"] == gkey]
        for c, (title, lines, log) in enumerate(panels):
            ax = axes[r, c]
            for col, colour, label in lines:
                s = d.groupby(["lake_id", "month"])[col].median().groupby(level="month")
                med, q1, q3 = s.median(), s.quantile(0.25), s.quantile(0.75)
                ax.plot(med.index, med.values, color=colour, lw=2, label=label)
                ax.fill_between(med.index, q1.values, q3.values, color=colour, alpha=0.15)
            if log:
                ax.set_yscale("log")
            else:
                ax.axhline(0, color="k", lw=0.5)
            month_axis(ax)
            tidy(ax, x=False, y=True)
            if r == 0:
                ax.set_title(title)
                ax.legend(fontsize=8)
            if c == 0:
                ax.set_ylabel(glabel, fontsize=10)
    fig.suptitle("Boundary terms of the mixture's physics expert on sampling dates (median across lakes, IQR band)")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(os.path.join(OUT_DIR, "boundary_seasonal.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_lake_params(lakes, glob, cfg):
    if glob is None or cfg is None:
        return
    d = pd.DataFrame(glob["lakes"]).merge(lakes[["lake_id", "bottom", "group"]], on="lake_id")
    params = [(c, lab) for c, lab in [("S_surf_mean", "net source S at surface (mg/L/d)"),
                                      ("S_bot_mean", "net source S at bottom (mg/L/d)"),
                                      ("P20_mean", "P20 (mg/L/d)"), ("R20_mean", "R20 (mg/L/d)"),
                                      ("R20_surf_mean", "R20 at surface (mg/L/d)"),
                                      ("R20_bot_mean", "R20 at bottom (mg/L/d)"), ("SOD20", "SOD20 (g/m²/d)")]
              if c in d]                                  # original: P20, R20, SOD20; simple: S surface / bottom, SOD20
    n = len(params)
    fig, axes = plt.subplots(1, n + 1, figsize=(5.5 * n + 6, 5), gridspec_kw=dict(width_ratios=[1] * n + [1.1]))
    colours = dict(zip(GROUPS, ["tab:cyan", "tab:olive", "tab:purple"]))
    for ax, (col, label) in zip(axes[:n], params):
        for g, s in d.groupby("group"):
            ax.scatter(s["bottom"], s[col], c=colours.get(g, "k"), label=g, s=25, edgecolor="k", lw=0.3)
            h = s[s["holdout"]]
            ax.scatter(h["bottom"], h[col], facecolor="none", edgecolor="r", s=70, marker="D")
        ax.set_xscale("log")
        ax.set_xlabel("lake max depth (m)")
        ax.set_title(label + " per lake")
        tidy(ax, x=True, y=True)
    for ax in axes[1:n]:
        ax.sharex(axes[0])
    axes[0].legend(title="red ◇ = holdout", fontsize=9)
    ax = axes[n]
    ax.axis("off")
    scal = cfg.get("scalars", {})
    txt = ["Global scalars (learned, allowed range):" if scal else "Global constants (fixed):"]
    for k, v in glob["globals"].items():
        if k in scal:
            lo, hi, _ = scal[k]
            flag = "  <- at bound" if min(v - lo, hi - v) < 0.02 * (hi - lo) else ""
            txt.append(f"{k:>10s} = {v:<9.4g} [{lo:g}, {hi:g}]{flag}")
        else:
            txt.append(f"{k:>10s} = {v:<9.4g} (fixed)")
    ax.text(0, 1, "\n".join(txt), va="top", family="monospace", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "lake_params.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# Per-lake figures
# ============================================================
def pick_season_dates(obs, bottom):
    """One date per season whose mixture error is TYPICAL for this lake.

    Per date (>= MIN_PROFILE_OBS observations): error score = RMSE_T / lake median + RMSE_O / lake median
    (medians over this lake's evaluation dates), and informativeness = depth coverage x log(n).
    Typical range = interquartile range of the error score over ALL the lake's evaluation dates.
    Per season: among dates inside that range, the most informative one; if the season has none, the date
    whose score is closest to the lake's median. Returns {season: (date, score, in_range)}."""
    rm = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))
    g = obs.groupby("date")
    tab = pd.DataFrame({"n": g.size(), "lo": g["depth"].min(), "hi": g["depth"].max(),
                        "T": g[["T_pred", "temp"]].apply(lambda x: rm(x["T_pred"], x["temp"])),
                        "O": g[["O_pred", "do_con"]].apply(lambda x: rm(x["O_pred"], x["do_con"]))})
    tab = tab[tab["n"] >= MIN_PROFILE_OBS]
    if tab.empty:
        return {}
    tab["err"] = tab["T"] / max(tab["T"].median(), 1e-6) + tab["O"] / max(tab["O"].median(), 1e-6)
    tab["info"] = (tab["hi"] - tab["lo"]) / bottom * np.log(tab["n"])
    q1, med, q3 = tab["err"].quantile([0.25, 0.5, 0.75])
    tab["typical"] = tab["err"].between(q1, q3)
    out = {}
    for sname, months in LAKE_SEASONS.items():
        s = tab[tab.index.month.isin(months)]
        if s.empty:
            continue
        typ = s[s["typical"]]
        date = typ["info"].idxmax() if len(typ) else (s["err"] - med).abs().idxmin()
        out[sname] = (date, float(s.loc[date, "err"]), bool(len(typ)))
    return out


LAKE_FONTS = {"font.size": 13, "axes.titlesize": 15, "axes.labelsize": 14, "xtick.labelsize": 12,
              "ytick.labelsize": 12, "legend.fontsize": 12, "figure.titlesize": 18}


def plot_lake(*args, **kw):
    """Per-lake figures (seasons, physics, time series) with larger fonts than the overview figures."""
    with plt.rc_context(LAKE_FONTS):
        _plot_lake(*args, **kw)


def _plot_lake(lid, lakes, pred, prof, bnd, out_dir):
    info = lakes.set_index("lake_id").loc[lid]
    split = "holdout" if info["holdout"] else "test"
    obs = {m: p[(p["lake_id"] == lid) & (p["split"] == split)] for m, p in pred.items()}
    mix = obs["mixture"]
    if mix.empty:
        return
    picked = pick_season_dates(mix, info["bottom"])
    if not picked:
        return
    dates = {k: v[0] for k, v in picked.items()}
    off = [k for k, v in picked.items() if not v[2]]
    if off:
        print(f"  {info['name']}: no date in the typical error range in {', '.join(off)}; used the closest to median")
    title = info["name"]                         # suptitle: lake name only (holdout lakes are in holdout/)
    grid = {m: p[p["lake_id"] == lid] for m, p in prof.items()}
    ncol = len(dates)

    # ---- T and O profiles: one row per variable, x shared along the row ----
    fig, axes = plt.subplots(2, ncol, figsize=(4 * ncol, 9), squeeze=False, sharex="row", sharey=True)
    for c, (sname, date) in enumerate(dates.items()):
        for r, var in enumerate(["T", "O"]):
            ocol, pcol, label, xlim = VAR[var]
            ax = axes[r, c]
            gm = grid.get("mixture")
            gm = gm[gm["date"] == date] if gm is not None else None
            if gm is not None and len(gm) and f"{var}_lo" in gm:
                ax.fill_betweenx(gm["depth"], gm[f"{var}_lo"], gm[f"{var}_hi"], color=MODE_STYLE["mixture"][1],
                                 alpha=0.2)
            for m in pred:
                gg = grid.get(m)
                gg = gg[gg["date"] == date] if gg is not None else None
                if gg is None or gg.empty:
                    gg = obs[m][obs[m]["date"] == date].sort_values("depth")
                ax.plot(gg[pcol], gg["depth"], color=MODE_STYLE[m][1], ls=MODE_STYLE[m][2], lw=2)
            o = mix[mix["date"] == date]
            ax.plot(o[ocol], o["depth"], "ko", ms=4)
            ax.set_xlim(*xlim)
            ax.set_xlabel(label)
            tidy(ax)
            if r == 0:
                ax.set_title(sname)
    for ax in axes[:, 0]:
        ax.set_ylabel("depth (m)")
    axes[0, 0].set_ylim(info["bottom"] * 1.02, 0)
    fig.suptitle(title)
    legend_below(fig, mode_handles(list(pred)), fontsize=15)    # one row, larger
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(os.path.join(out_dir, f"{lid}_seasons.png"), dpi=120, bbox_inches="tight")
    plt.close(fig)

    # ---- physics: diffusivity and O2 production / consumption, x shared along each row ----
    gm_all = grid.get("mixture")
    if gm_all is not None and "K" in gm_all:
        b = bnd[bnd["lake_id"] == lid].set_index("date") if bnd is not None else None
        fig, axes = plt.subplots(2, ncol, figsize=(4 * ncol, 9), squeeze=False, sharex="row", sharey=True)
        for c, (sname, date) in enumerate(dates.items()):
            gm = gm_all[gm_all["date"] == date]
            ax = axes[0, c]
            ax.plot(gm["K"], gm["depth"], color="darkorange", lw=2.5)
            ax.set_xscale("log")
            ax.set_xlabel(r"diffusivity (m$^2$/d)")
            ax.set_title(sname)
            tidy(ax)
            ax = axes[1, c]
            for col, colour, ls, _ in SOURCE_LINES:
                ax.plot(gm[col], gm["depth"], color=colour, lw=2, ls=ls)
            ax.axvline(0, color="k", lw=0.5)
            ax.set_xlabel("O2 source (mg/L/d)")
            if b is not None and "sod" in b and date in b.index:      # original model only
                ax.set_title(f"SOD at bottom: {float(np.atleast_1d(b.loc[date, 'sod'])[0]):.2f} g/m²/d", fontsize=12)
            tidy(ax)
        for ax in axes[:, 0]:
            ax.set_ylabel("depth (m)")
        axes[0, 0].set_ylim(info["bottom"] * 1.02, 0)
        axes[0, -1].legend(handles=line_handles(K_LINES), loc="lower right")
        axes[1, -1].legend(handles=line_handles(SOURCE_LINES), loc="lower right")
        fig.suptitle(title)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.savefig(os.path.join(out_dir, f"{lid}_physics.png"), dpi=120, bbox_inches="tight")
        plt.close(fig)

    # ---- time series near surface / bottom (x = time, shared by all panels) ----
    layers = [(f"near surface (≤ {SURFACE_M:g} m)", lambda d: d["depth"] <= SURFACE_M),
              (f"near bottom (≥ {100 * BOTTOM_FRAC:.0f}% of max depth)",
               lambda d: d["depth"] >= BOTTOM_FRAC * info["bottom"])]
    fig, axes = plt.subplots(2, 2, figsize=(16, 8), squeeze=False, sharex=True, sharey="row")
    for c, (lname, sel) in enumerate(layers):
        for r, var in enumerate(["T", "O"]):
            ocol, pcol, label, _ = VAR[var]
            ax = axes[r, c]
            for m in pred:
                d = obs[m][sel(obs[m])]
                if d.empty:
                    continue
                agg = {pcol: (pcol, "mean"), ocol: (ocol, "mean")}
                if m == "mixture" and f"{var}_lo" in d:
                    agg.update(lo=(f"{var}_lo", "mean"), hi=(f"{var}_hi", "mean"))
                s = d.groupby("date").agg(**agg)
                if m == "mixture":
                    if "lo" in s:
                        ax.fill_between(s.index, s["lo"], s["hi"], color=MODE_STYLE[m][1], alpha=0.2)
                    ax.plot(s.index, s[ocol], "ko", ms=3)
                ax.plot(s.index, s[pcol], color=MODE_STYLE[m][1], ls=MODE_STYLE[m][2], lw=1.5)
            if c == 0:
                ax.set_ylabel(label)
            if r == 0:
                ax.set_title(lname + ", daily means")
            date_axis(ax)
            tidy(ax, x=False, y=True)
    fig.suptitle(title)
    legend_below(fig, mode_handles(list(pred)))
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(os.path.join(out_dir, f"{lid}_timeseries.png"), dpi=120, bbox_inches="tight")
    plt.close(fig)


def lake_table(chosen, lakes, pred):
    rows = []
    info_all = lakes.set_index("lake_id")
    for grp, ids in chosen.items():
        for lid in ids:
            info = info_all.loc[lid]
            split = "holdout" if info["holdout"] else "test"
            row = dict(group=grp, lake_id=lid, name=info["name"], bottom_m=info["bottom"], split=split)
            for m, p in pred.items():
                d = p[(p["lake_id"] == lid) & (p["split"] == split)]
                row[f"T_{m}"] = rmse(d["T_pred"], d["temp"]) if len(d) else np.nan
                row[f"O_{m}"] = rmse(d["O_pred"], d["do_con"]) if len(d) else np.nan
                if m == "mixture" and len(d) and "T_lo" in d:
                    row["T_cov"] = float(((d["temp"] >= d["T_lo"]) & (d["temp"] <= d["T_hi"])).mean())
                    row["O_cov"] = float(((d["do_con"] >= d["O_lo"]) & (d["do_con"] <= d["O_hi"])).mean())
            rows.append(row)
    return pd.DataFrame(rows)


# ============================================================
# Main
# ============================================================
def main():
    print(f"reading {pdir('<mode>')}/, {mdir('<mode>')}/ -> {OUT_DIR}/", flush=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    # start the per-lake folders empty, so they only hold the lakes plotted in this run
    for grp in list(GROUPS) + ["holdout"]:
        d = os.path.join(OUT_DIR, grp)
        if os.path.isdir(d):
            shutil.rmtree(d)
    meta, lakes, pred, logs, cfgs, bnd, glob = load()
    print(f"cases: {list(pred)}; {len(lakes)} lakes ({int(lakes['holdout'].sum())} holdout)", flush=True)

    chosen, lines = select_lakes(lakes, pred)
    tab = lake_table(chosen, lakes, pred)
    with open(os.path.join(OUT_DIR, "lake_selection.txt"), "w") as f:
        f.write("Lake selection (validation score = RMSE_T/median + RMSE_O/median, mixture)\n")
        f.write("\n".join(lines) + "\n\nRMSE on the evaluation rows (test period for seen lakes, all rows for "
                "holdout lakes); *_cov = coverage of the mixture's 90% interval\n\n")
        with pd.option_context("display.width", 250, "display.max_columns", 30):
            f.write(tab.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print("\n".join(lines), flush=True)

    plot_training(logs)
    plot_physics_training(logs, cfgs)
    plot_coverage()
    plot_map(lakes, pred)
    plot_heatmaps(pred)
    plot_do_residuals(lakes, pred)
    print("global figures done", flush=True)

    plot_physics_pooled(lakes, load_profiles_all(["lake_id", "date", "depth", "K", "P", "R"]))
    plot_boundary_seasonal(lakes, bnd)
    plot_lake_params(lakes, glob, cfgs.get("mixture", cfgs.get("physics")))
    print("physics figures done", flush=True)

    ids = [l for v in chosen.values() for l in v]
    prof = load_profiles(ids)
    for grp, lids in chosen.items():
        d = os.path.join(OUT_DIR, grp)
        os.makedirs(d, exist_ok=True)
        for lid in lids:
            plot_lake(lid, lakes, pred, prof, bnd, d)
        print(f"{grp}: {len(lids)} lakes plotted", flush=True)
    print(f"saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
