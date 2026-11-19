"""
Figures for the GLM-AED baseline (run glm_aed.py first). Reads OUT_ROOT/glm_aed_<lake_id>/ (OUT_ROOT in glm_aed.py)
and saves the figures there:

    contours.png      depth-time sections of GLM-AED temperature and oxygen (test period), observations overlaid
                      as dots on the same colour scale
    contours_T.png    depth-time sections of temperature, no observations: GLM-AED and the MoE (mixture / physics /
    contours_O.png    data, outputs/predictions/<mode>/profiles.csv), same period and colour scale. The MoE is
                      predicted on sampling dates only: linear in time between dates, blank across gaps > MAX_GAP days
    profiles.png      observed and simulated profiles on 6 open-water test dates (GLM-AED and MoE mixture)
    scatter.png       observed vs predicted, test period: GLM-AED and MoE mixture, coloured by depth
    rmse_bins.png     test RMSE by observation depth and by season: GLM-AED vs the MoE (mixture / physics / data)
    calibration.png   RMSE of every calibration run, physics and oxygen stages (only if calibration was run)
OUT_ROOT/glm_aed_summary.png (--summary, from glm_aed_summary.csv) test RMSE per lake: GLM-AED vs the MoE modes
                  (one column per lake up to 30 lakes; above that, GLM-AED vs MoE mixture scatter)

    python3 4_glm_aed/plot_glm_aed.py                       # every lake of LAKES that has finished
    python3 4_glm_aed/plot_glm_aed.py --lake 33 --period all
    python3 4_glm_aed/plot_glm_aed.py --task 3              # the 3rd lake of LAKES (SGE array tasks)
    python3 4_glm_aed/plot_glm_aed.py --summary             # run  python3 4_glm_aed/glm_aed.py --summary  first
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd

from glm_aed import MOE_DIR, LAKES, MODES, OUT_ROOT, Output, lake_dir, rmse

SEASONS = {"Winter": [12, 1, 2], "Spring": [3, 4, 5], "Summer": [6, 7, 8], "Fall": [9, 10, 11]}
DEPTH_EDGES = [0, 2, 5, 10, 15, np.inf]
VAR = {"T": ("temp", "Temperature (°C)", "RdYlBu_r", (0, 28)),
       "O": ("do_con", "DO (mg/L)", "viridis", (0, 14))}
MODELS = {"glm": ("GLM-AED", "tab:blue"), "moe_mixture": ("MoE mixture", "tab:red"),
          "moe_physics": ("MoE physics", "tab:orange"), "moe_data": ("MoE data", "tab:gray")}
N_PROFILES = 6
MAX_GAP = 40                 # days: MoE sections are left blank between sampling dates further apart
plt.rcParams.update({"font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12, "legend.fontsize": 10})


def pred_col(model, key):
    return f"{key}_{model}"


def grid(out, t0, t1, bottom, key, nz=80):
    """GLM-AED output on a regular depth grid between t0 and t1 (NaN below the simulated lake depth)."""
    idx = np.where((out.times >= t0) & (out.times <= t1))[0]
    z = np.linspace(0, bottom, nz)
    v = np.full((nz, len(idx)), np.nan)
    for j, i in enumerate(idx):
        d, x = out.profile(i, key)
        v[:, j] = np.interp(z, d, x, left=x[0], right=np.nan)
    return out.times[idx], z, v


def plot_contours(pred, out, bottom, name, t0, t1, path):
    fig, axes = plt.subplots(2, 1, figsize=(15, 8), sharex=True)
    for ax, (key, (col, lab, cmap, (lo, hi))) in zip(axes, VAR.items()):
        t, z, v = grid(out, t0, t1, bottom, key)
        pm = ax.pcolormesh(t, z, v, cmap=cmap, vmin=lo, vmax=hi, shading="auto")
        d = pred[(pred["date"] >= t0) & (pred["date"] <= t1)]
        ax.scatter(d["date"], d["depth"], c=d[col], cmap=cmap, vmin=lo, vmax=hi, s=14, edgecolors="k",
                   linewidths=0.4, zorder=3)
        ax.set_ylim(bottom, 0)
        ax.set_ylabel("depth (m)")
        fig.colorbar(pm, ax=ax, pad=0.01, label=lab)
    axes[0].set_title(f"{name}: GLM-AED (shading) and observations (dots)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def moe_grid(lake_id, mode, t0, t1, bottom, key, nz=80):
    """MoE profiles (sampling dates) on the daily / depth grid of the GLM-AED sections; None if missing."""
    path = os.path.join(MOE_DIR, mode, "profiles.csv")
    if not os.path.exists(path):
        print(f"warning: {path} missing, no {mode} section")
        return None
    p = pd.read_csv(path, usecols=["lake_id", "date", "depth", f"{key}_pred"], parse_dates=["date"])
    p = p[p["lake_id"] == lake_id].pivot_table(index="date", columns="depth", values=f"{key}_pred")
    z = np.linspace(0, bottom, nz)
    p = pd.DataFrame([np.interp(z, p.columns.to_numpy(float), r, right=np.nan) for r in p.to_numpy()],
                     index=p.index, columns=z)
    days = pd.date_range(t0.normalize(), t1.normalize(), freq="D")
    v = p.reindex(p.index.union(days)).interpolate(method="time", limit_area="inside").reindex(days)
    dates = p.index.to_numpy()
    k = np.searchsorted(dates, days.to_numpy())                        # next sampling date (or the same day)
    prev, nxt = dates[np.clip(k - 1, 0, len(dates) - 1)], dates[np.clip(k, 0, len(dates) - 1)]
    on = np.isin(days.to_numpy(), dates)
    gap = (nxt - prev) > np.timedelta64(MAX_GAP, "D")
    v[(~on) & (gap | (k == 0) | (k == len(dates)))] = np.nan
    return days, z, v.to_numpy().T


def plot_sections(lake_id, out, bottom, name, t0, t1, out_dir):
    """One figure per variable: GLM-AED and the three MoE modes, shared colour scale, no observations."""
    for key, (_, lab, cmap, (lo, hi)) in VAR.items():
        rows = [("GLM-AED", grid(out, t0, t1, bottom, key))]
        rows += [(f"MoE {m}", moe_grid(lake_id, m, t0, t1, bottom, key)) for m in MODES]
        rows = [(t, g) for t, g in rows if g is not None]
        fig, axes = plt.subplots(len(rows), 1, figsize=(15, 2.6 * len(rows) + 0.6), sharex=True, squeeze=False,
                                 layout="constrained")
        for ax, (title, (t, z, v)) in zip(axes[:, 0], rows):
            pm = ax.pcolormesh(t, z, v, cmap=cmap, vmin=lo, vmax=hi, shading="auto")
            ax.set_ylim(bottom, 0)
            ax.set_ylabel("depth (m)")
            ax.set_title(title, loc="left")
        fig.colorbar(pm, ax=axes[:, 0], pad=0.01, label=lab)
        fig.suptitle(name)
        fig.savefig(os.path.join(out_dir, f"contours_{key}.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)


def pick_dates(test):
    """N_PROFILES open-water test dates (May-Oct) with at least 5 observations, spread over the period."""
    n = test.groupby("date").size()
    dates = n[(n >= 5) & n.index.month.isin(range(5, 11))].index
    if len(dates) == 0:
        dates = n.index
    return dates[np.unique(np.linspace(0, len(dates) - 1, min(N_PROFILES, len(dates))).round().astype(int))]


def plot_profiles(test, out, bottom, name, path):
    dates = pick_dates(test)
    fig, axes = plt.subplots(2, len(dates), figsize=(3 * len(dates), 8), sharey=True, squeeze=False)
    for c, date in enumerate(dates):
        d = test[test["date"] == date].sort_values("depth")
        i = min(out.times.searchsorted(date + pd.Timedelta(hours=12)), len(out.times) - 1)
        for r, (key, (col, lab, _, (lo, hi))) in enumerate(VAR.items()):
            ax = axes[r, c]
            z, v = out.profile(i, key)
            ax.plot(v, z, color=MODELS["glm"][1], lw=2, label=MODELS["glm"][0])
            mc = pred_col("moe_mixture", key)
            if mc in d:
                ax.plot(d[mc], d["depth"], "s--", color=MODELS["moe_mixture"][1], ms=5, lw=1,
                        label=MODELS["moe_mixture"][0])
            ax.plot(d[col], d["depth"], "ko", ms=5, label="observed")
            ax.set_xlim(lo - 1, hi + 1)
            ax.set_ylim(bottom, 0)
            ax.set_xlabel(lab)
            if r == 0:
                ax.set_title(date.strftime("%Y-%m-%d"))
            if c == 0:
                ax.set_ylabel("depth (m)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False)
    fig.suptitle(f"{name}: test-period profiles")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_scatter(test, name, path):
    models = [m for m in ["glm", "moe_mixture"] if pred_col(m, "T") in test]
    fig, axes = plt.subplots(2, len(models), figsize=(5.5 * len(models), 10), squeeze=False)
    for r, (key, (col, lab, _, (lo, hi))) in enumerate(VAR.items()):
        for c, m in enumerate(models):
            ax = axes[r, c]
            y, p = test[col].to_numpy(float), test[pred_col(m, key)].to_numpy(float)
            sc = ax.scatter(y, p, c=test["depth"], cmap="cividis_r", s=8, alpha=0.7)
            ax.plot([lo - 1, hi + 1], [lo - 1, hi + 1], "k--", lw=1)
            ax.set_xlim(lo - 1, hi + 1)
            ax.set_ylim(lo - 1, hi + 1)
            ax.set_aspect("equal")
            ax.text(0.04, 0.96, f"RMSE {rmse(p, y):.2f}\nbias {np.nanmean(p - y):+.2f}", transform=ax.transAxes,
                    va="top", bbox=dict(fc="white", ec="0.7"))
            ax.set_xlabel(f"observed {lab}")
            ax.set_ylabel(f"predicted {lab}")
            if r == 0:
                ax.set_title(MODELS[m][0])
    fig.colorbar(sc, ax=axes, shrink=0.6, label="depth (m)")
    fig.suptitle(f"{name}: test period")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_rmse_bins(test, name, path):
    models = [m for m in MODELS if pred_col(m, "T") in test]
    labels = [f"{lo:g}-{hi:g}" if np.isfinite(hi) else f">{lo:g}" for lo, hi in zip(DEPTH_EDGES[:-1], DEPTH_EDGES[1:])]
    test = test.assign(bin=pd.cut(test["depth"], DEPTH_EDGES, labels=labels, right=False),
                       season=test["date"].dt.month.map({m: s for s, ms in SEASONS.items() for m in ms}))
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharey="row")
    w = 0.8 / len(models)
    for r, (key, (col, lab, _, _)) in enumerate(VAR.items()):
        for c, (by, cats, xlab) in enumerate([("bin", labels, "observation depth (m)"),
                                              ("season", list(SEASONS), "season")]):
            ax = axes[r, c]
            n = test.groupby(by, observed=False).size().reindex(cats, fill_value=0)
            for k, m in enumerate(models):
                e = [rmse(g[pred_col(m, key)].to_numpy(float), g[col].to_numpy(float)) if len(g) else np.nan
                     for _, g in test.groupby(by, observed=False)]
                e = pd.Series(e, index=test.groupby(by, observed=False).size().index).reindex(cats)
                ax.bar(np.arange(len(cats)) + (k - (len(models) - 1) / 2) * w, e.values, w,
                       color=MODELS[m][1], label=MODELS[m][0])
            ax.set_xticks(range(len(cats)), [f"{x}\n(n={n[x]})" for x in cats])
            ax.set_xlabel(xlab)
            if c == 0:
                ax.set_ylabel(f"RMSE, {lab}")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(models), frameon=False)
    fig.suptitle(f"{name}: test-period RMSE")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_calibration(log, path):
    stages = [s for s in ["phys", "oxy"] if s in set(log["stage"])]
    fig, axes = plt.subplots(1, len(stages), figsize=(6.5 * len(stages), 4.5), squeeze=False)
    for ax, s in zip(axes[0], stages):
        d = log[log["stage"] == s].reset_index(drop=True)
        ok = np.isfinite(d["rmse"])
        for phase, mk, colr in [("lhs", "o", "tab:gray"), ("nelder-mead", "s", "tab:blue")]:
            e = d[(d["phase"] == phase) & ok]
            ax.plot(e.index, e["rmse"], mk, color=colr, ms=5, label=phase)
        ax.plot(d.index[ok], d["rmse"][ok].cummin(), "k-", lw=1.5, label="best so far")
        if (~ok).any():
            ax.text(0.98, 0.95, f"{(~ok).sum()} failed runs", transform=ax.transAxes, ha="right", va="top")
        best = d.loc[d["rmse"].idxmin()]
        pars = [c for c in d if c not in ("stage", "phase", "rmse") and d[c].notna().any()]
        ax.set_title(("physics (temperature)" if s == "phys" else "oxygen") + "\nbest: "
                     + ", ".join(f"{p} {best[p]:.3g}" for p in pars), fontsize=10)
        ax.set_xlabel("run")
        ax.set_ylabel("training RMSE " + ("(°C)" if s == "phys" else "(mg/L)"))
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_summary(path=os.path.join(OUT_ROOT, "glm_aed_summary.csv"), out=os.path.join(OUT_ROOT, "glm_aed_summary.png")):
    """Test RMSE per lake (sorted by depth): GLM-AED and the MoE modes, temperature and oxygen."""
    s = pd.read_csv(path).sort_values("depth").reset_index(drop=True)
    if len(s) > 30:                                          # too many lakes for one strip per lake
        return plot_summary_scatter(s, out)
    tags = [("glm", "GLM-AED", "tab:blue", "o")] + [(m, f"MoE {m}", MODELS[f"moe_{m}"][1], mk)
                                                    for m, mk in zip(MODES, ["s", "^", "v"])]
    fig, axes = plt.subplots(2, 1, figsize=(max(8, 0.8 * len(s) + 3), 8), sharex=True)
    x = np.arange(len(s))
    for ax, (k, lab) in zip(axes, [("T", "test RMSE, temperature (°C)"), ("O", "test RMSE, DO (mg/L)")]):
        for tag, name, colr, mk in tags:
            c = f"{k}_{tag}"
            if c in s:
                ax.plot(x, s[c], mk, color=colr, ms=8 if tag in ("glm", "mixture") else 5,
                        alpha=1 if tag in ("glm", "mixture") else 0.6, label=f"{name} (median {s[c].median():.2f})")
        if f"{k}_mixture" in s:
            ax.vlines(x, s[[f"{k}_glm", f"{k}_mixture"]].min(axis=1), s[[f"{k}_glm", f"{k}_mixture"]].max(axis=1),
                      color="0.75", lw=1, zorder=0)
        ax.set_ylabel(lab)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=9, ncol=2)
    axes[1].set_xticks(x, [f"{n[:14]}\n{d:g} m" for n, d in zip(s["name"], s["depth"])], rotation=45, ha="right")
    fig.suptitle(f"GLM-AED vs MoE: test period, {len(s)} lakes sorted by max depth")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"saved {out}")


def plot_summary_scatter(s, out):
    """Test RMSE per lake, GLM-AED (y) vs MoE mixture (x), one point per lake coloured by max depth."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    for ax, (k, u) in zip(axes, [("T", "°C"), ("O", "mg/L")]):
        d = s[[f"{k}_mixture", f"{k}_glm", "depth"]].dropna()
        sc = ax.scatter(d[f"{k}_mixture"], d[f"{k}_glm"], c=d["depth"], cmap="viridis", norm=LogNorm(),
                        s=30, edgecolor="k", lw=0.4)
        hi = 1.05 * d[[f"{k}_mixture", f"{k}_glm"]].to_numpy().max()
        ax.plot([0, hi], [0, hi], "k--", lw=1)
        ax.set_xlim(0, hi)
        ax.set_ylim(0, hi)
        ax.set_aspect("equal")
        dd = d[f"{k}_glm"] - d[f"{k}_mixture"]
        ax.set_title(f"{'temperature' if k == 'T' else 'DO'}: median {d[f'{k}_glm'].median():.2f} vs "
                     f"{d[f'{k}_mixture'].median():.2f} {u}\nMoE better in {(dd > 0).sum()} of {len(d)} lakes",
                     fontsize=10)
        ax.set_xlabel(f"MoE mixture test RMSE ({u})")
        ax.set_ylabel(f"GLM-AED test RMSE ({u})")
    cb = fig.colorbar(sc, ax=axes, label="max depth (m)", shrink=0.8)
    cb.set_ticks([t for t in [2, 5, 10, 20, 50, 100, 200] if s["depth"].min() <= t <= s["depth"].max()])
    cb.set_ticklabels([f"{t:g}" for t in cb.get_ticks()])
    cb.minorticks_off()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")


def main(lake_id, period):
    out_dir = lake_dir(lake_id)
    lake = json.load(open(os.path.join(out_dir, "params.json")))["lake"]
    name, bottom = lake["name"], float(lake["depth"])
    pred = pd.read_csv(os.path.join(out_dir, "predictions.csv"), parse_dates=["date"])
    test = pred[pred["split"] == "test"]
    out = Output(os.path.join(out_dir, "final", "output", "output.nc"), oxygen=True)

    d = pred if period == "all" else test
    t0, t1 = d["date"].min() - pd.Timedelta(days=15), d["date"].max() + pd.Timedelta(days=15)
    plot_contours(pred, out, bottom, name, t0, t1, os.path.join(out_dir, "contours.png"))
    plot_sections(lake_id, out, bottom, name, t0, t1, out_dir)
    plot_profiles(test, out, bottom, name, os.path.join(out_dir, "profiles.png"))
    plot_scatter(test, name, os.path.join(out_dir, "scatter.png"))
    plot_rmse_bins(test, name, os.path.join(out_dir, "rmse_bins.png"))
    log_path = os.path.join(out_dir, "calibration_log.csv")
    if os.path.exists(log_path):
        plot_calibration(pd.read_csv(log_path), os.path.join(out_dir, "calibration.png"))
    print(f"figures saved to {out_dir}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--lake", type=int, help="lake_id (default: every finished lake of LAKES)")
    g.add_argument("--task", type=int, help="1-based position in LAKES")
    g.add_argument("--summary", action="store_true", help="glm_aed_summary.png from glm_aed_summary.csv")
    ap.add_argument("--period", choices=["test", "all"], default="test", help="time window of the contours*.png sections")
    a = ap.parse_args()
    if a.summary:
        plot_summary()
    else:
        lakes = [a.lake] if a.lake is not None else [LAKES[a.task - 1]] if a.task else LAKES
        for lake_id in lakes:
            if os.path.exists(os.path.join(lake_dir(lake_id), "final", "output", "output.nc")):
                main(lake_id, a.period)
            elif a.lake is not None or a.task:
                raise SystemExit(f"{lake_dir(lake_id)}/ has no finished run")
