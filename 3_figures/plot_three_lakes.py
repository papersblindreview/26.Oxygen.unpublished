"""
Observed T and O profiles of three lakes (one shallow, one mid-depth, one deep) in spring, summer and fall.

    python3 3_figures/plot_three_lakes.py   # outputs/predictions/mixture/ -> outputs/figures/three_lakes.png

Figure: 2 rows x 3 columns. Columns = lakes (shallow, mid, deep), top row = temperature, bottom row = oxygen; the
three seasons are drawn in every panel (one colour / marker per season, one legend in the first panel; the dates
are printed to the terminal). x is shared within each row; depth is the same axis in every panel, with ticks
on the left-most panels only.

Lakes (LAKES): a lake_id per group, or None to choose automatically a lake of TYPICAL model performance:
    * score = validation RMSE of the mixture, RMSE_T / median + RMSE_O / median (medians over all seen lakes with
      >= MIN_VAL_OBS validation rows); same score as plot_results.py
    * candidates = seen lakes of the depth group whose score lies inside the group's interquartile range,
      with >= MIN_SEASON_PROFILES well-sampled profiles (>= MIN_OBS observations spanning >= MIN_COVER of the lake
      depth) in every season and >= MIN_TEST_OBS test rows (so the lake can be shown again in the results)
    * the candidate closest to the group's median score is taken
    The ranking of every lake is written to outputs/figures/three_lakes_selection.txt.
Dates: per lake and season, the "representative" profile = the well-sampled date closest to that lake's median
seasonal profile (T and O interpolated on a common depth grid, each scaled by its spread across dates).
SHOW_MODEL = True adds the mixture's prediction on the same date as a thin line (from outputs/predictions/mixture/).
"""
import json
import warnings
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"font.size": 14, "axes.titlesize": 16, "axes.labelsize": 15,
                     "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 13})

DATA_DIR = "outputs/prepared"
OUT = "outputs/figures/three_lakes.png"
GROUPS = {"shallow": (0.0, 12.0), "mid": (12.0, 25.0), "deep": (25.0, np.inf)}   # lake max depth (m)
LAKES = {"shallow": 26, "mid": 33, "deep": 35}   # Allequash, Sparkling, Trout (all inside their group IQR); None = automatic
SEASONS = {"Spring": [3, 4, 5], "Summer": [6, 7, 8], "Fall": [9, 10, 11]}
MIN_OBS, MIN_COVER = 8, 0.7
MIN_SEASON_PROFILES = 3      # well-sampled profiles needed in each season
MIN_VAL_OBS = 50             # lakes with fewer validation rows are not scored (same as plot_results.py)
MIN_TEST_OBS = 50            # test rows needed (lake shown again in the results)
PRED = "outputs/predictions/mixture/predictions.csv"
N_GRID = 25
SHOW_MODEL = False
STYLE = {"Spring": ("tab:green", "o"), "Summer": ("tab:red", "s"), "Fall": ("tab:blue", "^")}


def good_profiles(d, bottom):
    g = d.groupby("date")["depth"].agg(["size", "min", "max"])
    return g[(g["size"] >= MIN_OBS) & ((g["max"] - g["min"]) >= MIN_COVER * bottom)].index


def validation_scores(pred):
    """Per-lake validation RMSE of the mixture and the combined score (same as plot_results.py)."""
    rm = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))
    v = pred[pred["split"] == "val"].groupby("lake_id")
    t = pred[pred["split"] == "test"].groupby("lake_id").size()
    sc = pd.DataFrame({"n_val": v.size(),
                       "T_rmse": v[["T_pred", "temp"]].apply(lambda x: rm(x["T_pred"], x["temp"])),
                       "O_rmse": v[["O_pred", "do_con"]].apply(lambda x: rm(x["O_pred"], x["do_con"]))})
    sc = sc[sc["n_val"] >= MIN_VAL_OBS]
    sc["score"] = sc["T_rmse"] / sc["T_rmse"].median() + sc["O_rmse"] / sc["O_rmse"].median()
    sc["n_test"] = t.reindex(sc.index).fillna(0).astype(int)
    return sc


def season_counts(d, bottom):
    months = pd.DatetimeIndex(good_profiles(d, bottom)).month
    return {s: int(np.isin(months, m).sum()) for s, m in SEASONS.items()}


def pick_lake(key, rows, ids, bottoms, names, scores, report):
    """Candidate inside the group's IQR of the validation score, closest to the group median."""
    s = scores.loc[scores.index.intersection(ids)].sort_values("score").copy()
    if s.empty:
        raise ValueError(f"no scored lakes in group {key}")
    q1, med, q3 = s["score"].quantile([0.25, 0.5, 0.75])
    cnt = {lid: season_counts(rows[rows["lake_id"] == lid], bottoms[lid]) for lid in s.index}
    s["min_season_profiles"] = [min(cnt[l].values()) for l in s.index]
    s["in_iqr"] = s["score"].between(q1, q3)
    s["eligible"] = (s["in_iqr"] & (s["min_season_profiles"] >= MIN_SEASON_PROFILES)
                     & (s["n_test"] >= MIN_TEST_OBS))
    s["dist_to_median"] = (s["score"] - med).abs()
    el = s[s["eligible"]]
    if el.empty:
        print(f"warning: no {key} lake in the IQR meets the sampling requirements; "
              "taking the closest to the median that does")
        el = s[(s["min_season_profiles"] >= MIN_SEASON_PROFILES) & (s["n_test"] >= MIN_TEST_OBS)]
        el = el if len(el) else s
    lid = el["dist_to_median"].idxmin()
    s.insert(0, "name", [names[l] for l in s.index])
    s.insert(1, "max_depth_m", [bottoms[l] for l in s.index])
    s["closest_to_median"] = np.where(s.index == lid, "<--", "")
    report.append(f"\n{key}: {len(s)} seen lakes scored, score IQR [{q1:.3f}, {q3:.3f}], median {med:.3f}; "
                  f"closest to median: {names[lid]} (id {lid})\n")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        report.append(s.drop(columns="dist_to_median").to_string(float_format=lambda x: f"{x:.3f}"))
    return lid


def representative_date(d, dates, bottom):
    """Date whose (T, O) profile is closest to the median profile over `dates`."""
    grid = np.linspace(0, bottom, N_GRID)
    prof = {}
    for date in dates:
        p = d[d["date"] == date].groupby("depth")[["temp", "do_con"]].mean().sort_index()
        z = p.index.to_numpy()
        prof[date] = np.stack([np.where((grid >= z.min()) & (grid <= z.max()),
                                        np.interp(grid, z, p[c].to_numpy()), np.nan) for c in ["temp", "do_con"]])
    arr = np.stack(list(prof.values()))                     # (n_dates, 2, N_GRID)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)     # grid depths no profile reaches -> NaN, ignored
        med = np.nanmedian(arr, axis=0)
    sd = np.nanstd(arr, axis=(0, 2), keepdims=True)[0] + 1e-6
    dist = np.nanmean(((arr - med) / sd) ** 2, axis=(1, 2))
    return list(prof)[int(np.nanargmin(dist))]


def main():
    prof_path = "outputs/predictions/mixture/profiles.csv"
    with open(os.path.join(DATA_DIR, "meta.json")) as f:
        meta = json.load(f)
    bottoms = dict(zip(meta["lake_ids"], meta["lake_bottom"]))
    names = dict(zip(meta["lake_ids"], meta["lake_names"]))
    hold = {meta["lake_ids"][i] for i in meta["holdout_lake_idx"]}
    rows = pd.read_csv(os.path.join(DATA_DIR, "rows.csv"), parse_dates=["date"])
    model = None
    if SHOW_MODEL and os.path.exists(prof_path):
        model = pd.read_csv(prof_path, parse_dates=["date"],
                            usecols=["lake_id", "date", "depth", "T_pred", "O_pred"])

    scores = validation_scores(pd.read_csv(PRED, usecols=["lake_id", "split", "temp", "do_con", "T_pred", "O_pred"]))
    lakes, report = {}, ["Lake choice: validation score = RMSE_T/median + RMSE_O/median (mixture), "
                         f"candidates inside the group IQR with >= {MIN_SEASON_PROFILES} well-sampled profiles per "
                         f"season and >= {MIN_TEST_OBS} test rows; closest to the group median is chosen."]
    for key, (lo, hi) in GROUPS.items():
        ids = [l for l, b in bottoms.items() if lo <= b < hi and l not in hold]
        auto = pick_lake(key, rows, ids, bottoms, names, scores, report)       # ranking always written
        lid = LAKES.get(key) or auto
        if lid != auto:
            sc = scores["score"]
            g = sc.loc[sc.index.intersection(ids)]
            q1, q3 = g.quantile([0.25, 0.75])
            report.append(f"-> fixed in LAKES: {names[lid]} (id {lid}), score {sc.get(lid, np.nan):.3f}, "
                          f"{'inside' if q1 <= sc.get(lid, np.nan) <= q3 else 'OUTSIDE'} the group IQR "
                          f"[{q1:.3f}, {q3:.3f}], median {g.median():.3f}")
        lakes[key] = lid
        sc = scores.loc[lid] if lid in scores.index else None
        print(f"{key}: {names[lid]} (id {lid}, max depth {bottoms[lid]:.0f} m)"
              + (f", validation RMSE T {sc['T_rmse']:.2f} °C, O {sc['O_rmse']:.2f} mg/L, score {sc['score']:.3f}"
                 if sc is not None else ""))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(os.path.join(os.path.dirname(OUT), "three_lakes_selection.txt"), "w") as f:
        f.write("\n".join(report) + "\n")

    fig, axes = plt.subplots(2, len(lakes), figsize=(5 * len(lakes), 10), sharex="row", sharey=True)
    for c, (key, lid) in enumerate(lakes.items()):
        d = rows[rows["lake_id"] == lid]
        good = good_profiles(d, bottoms[lid])
        used = []
        for sname, months in SEASONS.items():
            dates = [t for t in good if t.month in months]
            if not dates:
                print(f"  {names[lid]}: no well-sampled {sname.lower()} profile")
                continue
            date = representative_date(d, dates, bottoms[lid])
            used.append(f"{sname[:2]} {date.date()}")
            p = d[d["date"] == date].groupby("depth")[["temp", "do_con"]].mean().sort_index()
            colour, marker = STYLE[sname]
            for r, col in enumerate(["temp", "do_con"]):
                axes[r, c].plot(p[col], p.index, color=colour, marker=marker, ms=4, lw=1.5, label=sname)
                if model is not None:
                    m = model[(model["lake_id"] == lid) & (model["date"] == date)]
                    axes[r, c].plot(m["T_pred" if r == 0 else "O_pred"], m["depth"], color=colour, lw=1, ls="--",
                                    alpha=0.8)
            print(f"  {names[lid]} {sname}: {date.date()} ({len(p)} depths, {len(dates)} candidate dates)")
        axes[0, c].set_title(names[lid])
        print(f"  {names[lid]} dates: " + ", ".join(used))
    for ax in axes.ravel():
        ax.grid(True, ls="--", alpha=0.5)
        ax.xaxis.set_major_locator(plt.MaxNLocator(6))
    for ax in axes[0]:
        ax.set_xlabel("Temperature (°C)")
    for ax in axes[1]:
        ax.set_xlabel("Dissolved oxygen (mg/L)")
    for r in range(2):
        axes[r, 0].set_xlim(left=0)
        axes[r, 0].set_ylabel("Depth (m)")
    axes[0, 0].set_ylim(max(bottoms[l] for l in lakes.values()) * 1.03, -0.5)   # same depth axis everywhere
    for ax in axes[:, 1:].ravel():
        ax.tick_params(axis="y", left=False, labelleft=False)                  # depth ticks on the left only
    axes[0, 0].legend(loc="lower right")
    fig.tight_layout()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, dpi=200, bbox_inches="tight")
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
