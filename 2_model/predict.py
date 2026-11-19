"""
Step 4: predictions, physics terms and conformal intervals for a trained model (model.py).

    python3 2_model/predict.py --mode mixture       # or physics / data; from the repository root
Reads outputs/model/<mode>/ and outputs/prepared/, writes to outputs/predictions/<mode>/.
Model evaluation runs on the GPU if one is visible (chunks of CHUNK rows); the conformal part is numpy.

Outputs
    predictions.csv     every observation: lake, date, depth, split, observed T/O, the prediction (T_pred, O_pred),
                        both experts and the gates, the physics terms at that point (see PHYS_COLS), and, for
                        test / holdout rows, the conformal interval (T_lo, T_hi, T_q, O_lo, O_hi, O_q).
    boundary.csv        one row per (lake, sampling date): surface and bottom terms (heat-flux components,
                        gas exchange, sediment oxygen demand, K at surface / bottom, P20, R20, SOD20, ice).
    profiles.csv        (SAVE_PROFILES) full-depth profiles every GRID_DZ m on every sampling date: prediction,
                        experts, physics terms and the interval from the final calibration.
    physics_globals.json  learned global scalars (theta's, C_bulk, gas multiplier, I_k) and per-lake rates.
    metrics.csv         RMSE per lake x split and overall (mixture, physics expert, data expert).
    conformal_table.csv interval half-width per depth bin x month (final calibration on all test rows),
                        with the level it came from (cell / depth / global).
    coverage.csv        empirical coverage and mean width by depth bin, month and lake, for the test rows
                        (out-of-fold) and the holdout lakes.

Physics terms (units): T_t, mix_T (= d/dz K dT/dz), heat (shortwave heating), res_T  [°C/d];
                       O_t, mix_O, P (photosynthesis), R (respiration), res_O  [mg/L/d];
                       K [m2/d], K_corr [decades from Hondzo-Stefan], log10_N2 [log10 s^-2].
In data mode the physics expert was not trained: physics columns are not written.

Conformal intervals (split conformal, Mondrian by depth bin x month, cross-fitted):
    * score = |observed - predicted|, separately for T and O.
    * Calibration set = the "test" rows (seen lakes, future period). Their sampling dates are split into N_FOLDS
      folds (all lakes on a date stay together, because they share that day's weather). Each fold gets its
      intervals from a calibration on the other folds, so every test row has an out-of-sample interval.
    * In a calibration, the half-width of a cell (depth bin x month) is the conformal quantile
      q = sorted_scores[ceil((n + 1)(1 - ALPHA)) - 1] of that cell's scores. Cells with fewer than MIN_CELL rows
      fall back to the depth bin (all months), then to all rows.
    * Holdout lakes (never trained on, never used for calibration) and the profile grid use the final
      calibration on all test rows, so the holdout coverage is an honest check for unseen lakes.
    * SMOOTH = True: the cell half-widths are treated as values at the cell centres (depth-bin midpoint,
      mid-month) and interpolated: monotone cubic (PCHIP) in depth, linear and periodic over the year. The band
      is then smooth in depth and time instead of stepping at the bin edges. The out-of-fold coverage report
      uses the same smoothed widths, so it stays an honest check.
    * Interval = prediction +/- q, floored at 0 (T and O cannot be negative).
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import tensorflow as tf
from scipy.interpolate import PchipInterpolator


DATA_DIR = "outputs/prepared"
CHUNK = 16384                       # rows per GPU pass (interior terms need second derivatives)

SAVE_PROFILES = True
GRID_DZ = 0.5                       # m
GRID_MAX_POINTS = 200               # at most this many depths per profile (dz grows for deep lakes)
GRID_SPLITS = ["train", "val", "test", "holdout"]   # sampling dates to put on the grid

# conformal
ALPHA = 0.10                        # 90% intervals
N_FOLDS = 5
MIN_CELL = 30                       # rows needed for a cell-specific quantile
DEPTH_EDGES = [0, 1, 2, 4, 6, 8, 10, 12, 15, 20, 30, np.inf]   # m
SMOOTH = True                       # interpolate the cell half-widths (smooth band) instead of a step function
LAST_BIN_CENTRE = 35.0              # m, centre assigned to the open last depth bin (> 30 m)
SEED = 0
MIN_LAKE_ROWS = 20                  # lake-wise RMSE summary: lakes with at least this many rows in the split

PHYS_COLS = ["T_t", "mix_T", "heat", "res_T", "O_t", "mix_O", "P", "R", "res_O", "K", "K_corr", "log10_N2",
             "P20", "R20", "S"]                 # columns a model does not produce are skipped
BOUND_COLS = ["T_surf", "O_surf", "O_sat_surf", "T_bot", "O_bot", "Q_ns", "Q_lw", "Q_sensible", "Q_latent",
              "gas_flux", "k_w", "sod", "K_surf", "K_bot", "K_corr_surf", "K_corr_bot", "P20", "R20", "SOD20",
              "ice", "bc_heat", "bc_gas", "bc_bheat", "bc_sod", "bc_box", "R20_surf", "R20_bot",
              "S_surf", "S_bot"]
FIELD_COLS = ["T_pred", "O_pred", "T_phys", "O_phys", "T_data", "O_data", "g_T", "g_O"]
VARS = {"T": ("temp", "T_pred"), "O": ("do_con", "O_pred")}


# ============================================================
# Model evaluation (GPU)
# ============================================================
def make_runners(model, with_phys):
    sT, sO = model.cfg_["scale_T"], model.cfg_["scale_O"]

    @tf.function(reduce_retracing=True)
    def points(lake, day, depth):
        p = model.predict_fields(lake, day, depth)
        T, O = model.mix(p, 1.0)
        out = dict(p, T_pred=T, O_pred=O)
        if with_phys:
            r = model.interior(lake, day, depth)
            out.update({k: r[k] for k in PHYS_COLS if k in r})
            out["res_T"], out["res_O"] = r["res_T"] * sT, r["res_O"] * sO    # back to °C/d and mg/L/d
        return out

    @tf.function(reduce_retracing=True)
    def bounds(lake, day):
        b = model.boundaries(lake, day)
        return {k: b[k] for k in BOUND_COLS if k in b}

    return points, bounds


def run_chunks(fn, n, *cols):
    """Apply fn to column arrays in chunks; returns {name: 1-D numpy array}."""
    parts = {}
    for i0 in range(0, n, CHUNK):
        out = fn(*(tf.constant(c[i0:i0 + CHUNK]) for c in cols))
        for k, v in out.items():
            parts.setdefault(k, []).append(v.numpy().ravel())
    return {k: np.concatenate(v) for k, v in parts.items()}


# ============================================================
# Conformal
# ============================================================
def depth_bin(depth):
    return np.digitize(depth, DEPTH_EDGES[1:-1])


def depth_label(b):
    lo, hi = DEPTH_EDGES[b], DEPTH_EDGES[b + 1]
    return f"{lo:g}-{hi:g} m" if np.isfinite(hi) else f">{lo:g} m"


def conformal_q(scores):
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - ALPHA)))
    return float(np.sort(scores)[k - 1]) if 0 < k <= n else np.inf


def calibrate(cal, var):
    """Half-width per (d_bin, month), with fallbacks. Returns dict with cell / depth / global tables."""
    obs, prd = VARS[var]
    s = np.abs(cal[obs] - cal[prd]).to_numpy()
    d = pd.DataFrame({"s": s, "d_bin": cal["d_bin"].to_numpy(), "month": cal["month"].to_numpy()})
    cell = {k: conformal_q(g["s"].to_numpy()) for k, g in d.groupby(["d_bin", "month"]) if len(g) >= MIN_CELL}
    dep = {k: conformal_q(g["s"].to_numpy()) for k, g in d.groupby("d_bin") if len(g) >= MIN_CELL}
    return dict(cell=cell, depth=dep, glob=conformal_q(s))


def half_width(cal_model, d_bin, month):
    """Half-width and the level it came from, for arrays of d_bin and month."""
    q = np.empty(len(d_bin))
    level = np.empty(len(d_bin), dtype=object)
    for i, (b, m) in enumerate(zip(d_bin, month)):
        if (b, m) in cal_model["cell"]:
            q[i], level[i] = cal_model["cell"][(b, m)], "cell"
        elif b in cal_model["depth"]:
            q[i], level[i] = cal_model["depth"][b], "depth"
        else:
            q[i], level[i] = cal_model["glob"], "global"
    return q, level


def smooth_half_width(cal_model, depth, doy):
    """Half-width interpolated from the cell table: PCHIP in depth between bin centres (constant beyond the
    first / last centre), linear between mid-month values over the year (periodic)."""
    nb = len(DEPTH_EDGES) - 1
    centres = np.array([0.5 * (DEPTH_EDGES[b] + DEPTH_EDGES[b + 1]) if np.isfinite(DEPTH_EDGES[b + 1])
                        else LAST_BIN_CENTRE for b in range(nb)])
    table = np.array([[half_width(cal_model, [b], [m])[0][0] for m in range(1, 13)] for b in range(nb)])
    d = np.clip(depth, centres[0], centres[-1])
    by_month = PchipInterpolator(centres, table, axis=0)(d)          # (n, 12): width at this depth, each month
    pos = ((doy - 15.2) / (365.25 / 12)) % 12                        # 0 = mid-January, continuous
    lo = np.floor(pos).astype(int) % 12
    hi = (lo + 1) % 12
    w = pos - np.floor(pos)
    rows = np.arange(len(d))
    return (1 - w) * by_month[rows, lo] + w * by_month[rows, hi]


def apply_intervals(df, cal_models):
    """Add {var}_q, {var}_lo, {var}_hi, {var}_q_level to df (uses df d_bin / month, and depth / date if SMOOTH).
    {var}_q_level = level of the cell the row falls in (cell / depth / global)."""
    # map each (d_bin, month) pair once, then broadcast
    keys = df[["d_bin", "month"]].drop_duplicates()
    out = {}
    for var, cm in cal_models.items():
        q, lvl = half_width(cm, keys["d_bin"].to_numpy(), keys["month"].to_numpy())
        k = keys.assign(q=q, lvl=lvl)
        m = df[["d_bin", "month"]].merge(k, on=["d_bin", "month"], how="left")
        p = df[VARS[var][1]].to_numpy()
        if SMOOTH:
            out[f"{var}_q"] = smooth_half_width(cm, df["depth"].to_numpy(float), df["date"].dt.dayofyear.to_numpy(float))
        else:
            out[f"{var}_q"] = m["q"].to_numpy()
        out[f"{var}_lo"] = np.maximum(p - out[f"{var}_q"], 0.0)
        out[f"{var}_hi"] = p + out[f"{var}_q"]
        out[f"{var}_q_level"] = m["lvl"].to_numpy()
    return df.assign(**out)


def coverage(df, label):
    rows = []
    for var, (obs, _) in VARS.items():
        d = df.assign(covered=(df[obs] >= df[f"{var}_lo"]) & (df[obs] <= df[f"{var}_hi"]),
                      width=df[f"{var}_hi"] - df[f"{var}_lo"])
        for by in [None, "depths", "month", "name"]:
            g = d.assign(all="all").groupby("all") if by is None else d.groupby(by)
            t = g.agg(n=("covered", "size"), coverage=("covered", "mean"), mean_width=("width", "mean"))
            t = t.reset_index().rename(columns={(by or "all"): "group"})
            t.insert(0, "by", by or "overall")
            t.insert(0, "variable", var)
            t.insert(0, "set", label)
            rows.append(t)
    rep = pd.concat(rows, ignore_index=True)
    for var in VARS:
        r = rep[(rep["variable"] == var)]
        o = r[r["by"] == "overall"].iloc[0]
        lk = r[(r["by"] == "name") & (r["n"] >= 20)]
        print(f"[{label}] {var}: coverage {o.coverage:.3f} (target {1 - ALPHA:.2f}), mean width {o.mean_width:.2f}; "
              f"by depth {r[r['by'] == 'depths']['coverage'].min():.2f}-{r[r['by'] == 'depths']['coverage'].max():.2f}, "
              f"by month {r[r['by'] == 'month']['coverage'].min():.2f}-{r[r['by'] == 'month']['coverage'].max():.2f}"
              + (f", per lake {lk['coverage'].min():.2f}-{lk['coverage'].max():.2f}" if len(lk) else ""))
    return rep


def add_bins(df):
    b = depth_bin(df["depth"].to_numpy())
    return df.assign(d_bin=b, depths=[depth_label(x) for x in b], month=df["date"].dt.month.to_numpy())


# ============================================================
# Main
# ============================================================
def main(mode="mixture"):
    model_dir = os.path.join("outputs", "model", mode)
    out_dir = os.path.join("outputs", "predictions", mode)
    os.makedirs(out_dir, exist_ok=True)

    gpus = tf.config.list_physical_devices("GPU")
    for g in gpus:
        tf.config.experimental.set_memory_growth(g, True)
    print("GPU(s):", [g.name for g in gpus] if gpus else "none, running on CPU", flush=True)

    import model as hm             # 2_model/model.py (also loads models saved before the rename: "module" in config.json is ignored)
    model, meta, arrays = hm.load_model(model_dir, DATA_DIR)
    mode = model.mode
    with_phys = mode != "data"
    print(f"model {model_dir} (mode {mode}) -> {out_dir}/", flush=True)
    points, bounds = make_runners(model, with_phys)

    rows = pd.read_csv(os.path.join(DATA_DIR, "rows.csv"), parse_dates=["date"])
    assert len(rows) == len(arrays["obs_lake"]), "rows.csv and arrays.npz out of sync; rerun prepare_data.py"
    drop = set() if mode == "mixture" else ({"T_data", "O_data", "g_T", "g_O"} if mode == "physics"
                                            else {"T_phys", "O_phys", "g_T", "g_O"})

    # ---------------- every observation ----------------
    res = run_chunks(points, len(rows), arrays["obs_lake"], arrays["obs_day"], arrays["obs_depth"])
    pred = rows.assign(**{k: v for k, v in res.items() if k not in drop})
    pred["day"] = arrays["obs_day"]
    print(f"predicted {len(pred):,} observations", flush=True)

    # ---------------- boundary terms per (lake, sampling date) ----------------
    if with_phys:
        ld = pred[["lake_id", "name", "lake_idx", "date", "split", "day"]].drop_duplicates(["lake_idx", "day"])
        ld = ld.reset_index(drop=True)
        bres = run_chunks(bounds, len(ld), ld["lake_idx"].to_numpy("int32"), ld["day"].to_numpy("int32"))
        ld.assign(**bres).drop(columns="day").to_csv(os.path.join(out_dir, "boundary.csv"), index=False,
                                                     float_format="%.5g")
        with open(os.path.join(out_dir, "physics_globals.json"), "w") as f:
            json.dump(hm.physics_summary(model, meta, arrays), f, indent=1)
        print(f"boundary terms for {len(ld):,} lake-dates", flush=True)

    # ---------------- metrics ----------------
    rms = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))

    def metrics(d):
        m = {"n_obs": len(d), "T_rmse": rms(d["T_pred"], d["temp"]), "O_rmse": rms(d["O_pred"], d["do_con"])}
        for e in ["phys", "data"]:
            if f"T_{e}" in d:
                m[f"T_{e}_rmse"] = rms(d[f"T_{e}"], d["temp"])
                m[f"O_{e}_rmse"] = rms(d[f"O_{e}"], d["do_con"])
        if "g_T" in d:
            m["g_T_mean"], m["g_O_mean"] = d["g_T"].mean(), d["g_O"].mean()
        if "res_T" in d:
            m["res_T_rms"] = float(np.sqrt(np.mean(d["res_T"] ** 2)))
            m["res_O_rms"] = float(np.sqrt(np.mean(d["res_O"] ** 2)))
            m["K_median"] = d["K"].median()
        return pd.Series(m)

    cols = [c for c in ["temp", "do_con"] + FIELD_COLS + PHYS_COLS if c in pred.columns]
    by_lake = pred.groupby(["lake_id", "name", "split"])[cols].apply(metrics).reset_index()
    overall = pred.groupby("split")[cols].apply(metrics).reset_index().assign(lake_id="all", name="all")
    table = pd.concat([by_lake, overall], ignore_index=True)
    table.to_csv(os.path.join(out_dir, "metrics.csv"), index=False, float_format="%.5g")
    with pd.option_context("display.width", 200, "display.precision", 3):
        print(overall.drop(columns=["lake_id", "name"]).to_string(index=False))

    # ---------------- RMSE summary: global (all rows pooled) and lake-wise (one RMSE per lake) ----------------
    #   global:    RMSE over all rows of the split; IQR = 25th-75th percentile of the per-row absolute error
    #   lake-wise: median of the per-lake RMSEs (lakes with >= MIN_LAKE_ROWS rows); IQR across lakes
    summ = []
    for split in [s for s in ["train", "val", "test", "holdout"] if s in set(pred["split"])]:
        d = pred[pred["split"] == split]
        lk = by_lake[(by_lake["split"] == split) & (by_lake["n_obs"] >= MIN_LAKE_ROWS)]
        for var, obs in [("T", "temp"), ("O", "do_con")]:
            for col, mcol, label in [(f"{var}_pred", f"{var}_rmse", "prediction"),
                                     (f"{var}_phys", f"{var}_phys_rmse", "physics expert"),
                                     (f"{var}_data", f"{var}_data_rmse", "data expert")]:
                if col not in d or (label != "prediction" and mode != "mixture"):
                    continue
                ae = np.abs(d[col] - d[obs])
                q = lk[mcol].quantile([0.25, 0.5, 0.75])
                summ.append(dict(split=split, variable=var, output=label, n_rows=len(d),
                                 global_rmse=rms(d[col], d[obs]), abs_err_q25=ae.quantile(0.25),
                                 abs_err_q75=ae.quantile(0.75), n_lakes=len(lk), lake_rmse_median=q[0.5],
                                 lake_rmse_q25=q[0.25], lake_rmse_q75=q[0.75]))
    summ = pd.DataFrame(summ)
    summ.to_csv(os.path.join(out_dir, "rmse_summary.csv"), index=False, float_format="%.4g")
    print(f"\nRMSE summary (units: T °C, O mg/L). global = all rows pooled, IQR of |error|; "
          f"lake-wise = median RMSE across lakes (>= {MIN_LAKE_ROWS} rows), IQR across lakes")
    for _, r in summ.iterrows():
        print(f"  {r.split:<8s} {r.variable} {r.output:<15s} global {r.global_rmse:5.2f} "
              f"[|err| IQR {r.abs_err_q25:.2f}-{r.abs_err_q75:.2f}]   lake-wise {r.lake_rmse_median:5.2f} "
              f"[IQR {r.lake_rmse_q25:.2f}-{r.lake_rmse_q75:.2f}, {r.n_lakes} lakes]")

    # ---------------- conformal: cross-fitting over test dates ----------------
    pred = add_bins(pred)
    test = pred[pred["split"] == "test"].copy()
    dates = test["date"].drop_duplicates().to_numpy()
    fold_of = dict(zip(dates, np.random.default_rng(SEED).permutation(len(dates)) % N_FOLDS))
    test["fold"] = test["date"].map(fold_of).to_numpy()
    parts = []
    for k in range(N_FOLDS):
        cal = test[test["fold"] != k]
        cms = {v: calibrate(cal, v) for v in VARS}
        parts.append(apply_intervals(test[test["fold"] == k], cms))
    test_iv = pd.concat(parts).sort_index()
    final = {v: calibrate(test, v) for v in VARS}
    hold_iv = apply_intervals(pred[pred["split"] == "holdout"], final)
    print(f"\nconformal: {len(dates):,} test dates in {N_FOLDS} folds, {len(test):,} rows; "
          f"{len(hold_iv):,} holdout rows use the final calibration")

    iv_cols = [f"{v}_{s}" for v in VARS for s in ["lo", "hi", "q", "q_level"]]
    iv = pd.concat([test_iv[iv_cols + ["fold"]], hold_iv[iv_cols]])
    pred = pred.join(iv)
    pred.drop(columns=["day", "d_bin"]).to_csv(os.path.join(out_dir, "predictions.csv"), index=False,
                                              float_format="%.5g")

    rep = [coverage(test_iv, "test (out-of-fold)")]
    if len(hold_iv):
        rep.append(coverage(hold_iv, "holdout lakes"))
    pd.concat(rep, ignore_index=True).to_csv(os.path.join(out_dir, "coverage.csv"), index=False, float_format="%.4g")

    grid = pd.DataFrame([(b, m) for b in range(len(DEPTH_EDGES) - 1) for m in range(1, 13)], columns=["d_bin", "month"])
    n_cell = test.groupby(["d_bin", "month"]).size()
    tab = grid.assign(depths=[depth_label(b) for b in grid["d_bin"]],
                      n_test=[int(n_cell.get((b, m), 0)) for b, m in zip(grid["d_bin"], grid["month"])])
    for v, cm in final.items():
        tab[f"{v}_q"], tab[f"{v}_level"] = half_width(cm, grid["d_bin"].to_numpy(), grid["month"].to_numpy())
    tab.to_csv(os.path.join(out_dir, "conformal_table.csv"), index=False, float_format="%.4g")

    # ---------------- full-depth profiles on every sampling date ----------------
    if SAVE_PROFILES:
        ld = (pred[pred["split"].isin(GRID_SPLITS)][["lake_id", "name", "lake_idx", "date", "split", "day"]]
              .drop_duplicates(["lake_idx", "day"]).reset_index(drop=True))
        bottom = np.asarray(meta["lake_bottom"])[ld["lake_idx"].to_numpy()]
        dz = np.maximum(GRID_DZ, bottom / (GRID_MAX_POINTS - 1))
        n_pts = np.floor(bottom / dz).astype(int) + 1
        rep_idx = np.repeat(np.arange(len(ld)), n_pts)
        within = np.arange(len(rep_idx)) - np.repeat(np.cumsum(n_pts) - n_pts, n_pts)
        prof = ld.iloc[rep_idx].reset_index(drop=True)
        prof["depth"] = (within * dz[rep_idx]).astype("float32")
        print(f"\nprofiles: {len(ld):,} lake-dates, {len(prof):,} points", flush=True)
        res = run_chunks(points, len(prof), prof["lake_idx"].to_numpy("int32"), prof["day"].to_numpy("int32"),
                         prof["depth"].to_numpy("float32")[:, None])
        prof = add_bins(prof.assign(**{k: v for k, v in res.items() if k not in drop}))
        prof = apply_intervals(prof, final)
        prof.drop(columns=["day", "d_bin"]).to_csv(os.path.join(out_dir, "profiles.csv"), index=False,
                                                  float_format="%.5g")
    print(f"saved to {out_dir}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["mixture", "physics", "data"], default="mixture")
    main(ap.parse_args().mode)
