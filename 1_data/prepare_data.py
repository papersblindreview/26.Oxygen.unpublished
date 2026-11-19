"""
Step 2: build the inputs of the model.

    python3 1_data/prepare_data.py      # from the repository root
Reads outputs/data_final.csv (observations, secchi, lake attributes; from preprocess.py), data/ERA5_daily_means.csv
(daily weather) and data/lakes_list.csv (lake -> ERA5 cell). Writes everything to outputs/prepared/.

Weather comes from the DAILY ERA5 series, not from the lag/rolling columns attached to each observation. This gives
  * a daily forcing table per lake ("day_*" arrays). Observations point into it with obs_day, so the
    physics can be enforced on ANY day (collocation days), not only on sampling dates;
  * smooth drivers W for the physics field networks as exponential moving averages (EMA), whose time
    derivative is known exactly:  dE/dt = (x - E) / tau.  The model uses it in the chain rule
    dT/dt = dT/dt|_W + sum_i dT/dW_i * dW_i/dt, so the PDE residual sees the real time derivative.

Splits:
    train    seen lakes, date <  val_start      -> fitting, normalisation statistics, collocation days
    val      seen lakes, val_start <= date < test_start -> checkpoint selection
    test     seen lakes, date >= test_start      -> future-period test
    holdout  HOLDOUT lakes, all dates            -> never used in training

Outputs (outputs/prepared/):
    arrays.npz   day_* : one row per (lake, day): lake, t, forcing (raw, SI units), W_n, dW_n (per day),
                         X_n (data-expert weather), ice
                 obs_* : one row per observation: lake, day (row in day_*), depth, T, O, split masks
                 col_day: rows of day_* used as collocation days
    meta.json    lake table (bottom, area, elevation, standardised statics), column names, normalisation
    rows.csv     one row per observation (lake, date, depth, T, O, split), same order as obs_*
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.signal import lfilter

# ============================================================
# Settings
# ============================================================
DATA_DIR = "data"
OUT_DIR  = "outputs/prepared"

LAT_RANGE = (35.0, 84.0)            # North America
LON_RANGE = (-170.0, -50.0)
MIN_OBS   = 1000                    # minimum paired T + DO observations per lake
MAX_LAKES = None                    # keep at most this many lakes (largest first)

HOLDOUT_FRAC = 0.1                  # fraction of lakes never trained on (depth-stratified draw); 0 = none
HOLDOUT_SEED = 123
TEST_FRACTION = 0.2                 # shared test cutoff: ~this share of seen-lake rows on/after it
VAL_FRACTION  = 0.1                 # validation block: ~this share of the pre-test rows
MIN_TRAIN_DATES = 10

SPINUP_DAYS = 365                   # daily rows kept before a lake's first observation (EMA warm-up is done
                                    # on the full ERA5 series, this only sets where the day table starts)
# Collocation days: "train" = seen lakes, training period only (no information from after val_start).
#                   "all"   = every day of every lake, incl. test period and holdout lakes. Only the WEATHER
#                             of those days is used (never T or O), so this is legitimate when forecasting with
#                             known forcing, and it lets the physics constrain the extrapolation.
COLLOC_PERIOD = "train"

ICE_AIR_T = 0.0                     # ice proxy: 14-day EMA of air temperature below this (°C)

# EMA time scales (days)
WEATHER = ["air_temp", "short_wave", "long_wave", "humidity", "wind_speed", "rain", "snow"]
DATA_TAUS = [3, 7, 30, 90]          # data expert: every weather variable at these scales (+ the daily value)
DATA_LAGS = {"air_temp": [1, 2], "short_wave": [1, 2], "wind_speed": [1, 2]}
# Physics field networks: a few SMOOTH drivers only (noisy daily values would make dT/dt noisy)
FIELD_DRIVERS = [("air_temp", 7), ("air_temp", 30), ("air_temp", 90),
                 ("short_wave", 30), ("wind_speed", 7)]
ICE_TAU = 14

# Static lake attributes (one value per lake, standardised on the seen lakes)
LAKE_STATIC = ["lat", "lon", "elevation_m", "area_km2", "mean_depth_m", "shore_len_km",
               "dis_avg_ms3", "res_time_days", "wshd_area_km2"]
LOG_STATIC  = {"area_km2", "mean_depth_m", "shore_len_km", "dis_avg_ms3", "res_time_days", "wshd_area_km2"}
STATIC_CLIP = 4.0

ERA_COLS = {
    "Air_Temperature_celsius": "air_temp",
    "Shortwave_Radiation_Downwelling_wattPerMeterSquared": "short_wave",
    "Longwave_Radiation_Downwelling_wattPerMeterSquared": "long_wave",   # NB: values are NET longwave (< 0)
    "Relative_Humidity_percent": "humidity",
    "Ten_Meter_Elevation_Wind_Speed_meterPerSecond": "wind_speed",
    "Rain_kilogramPerMeterSquarePerSecond": "rain",
    "Snow_kilogramPerMeterSquarePerSecond": "snow",
}


# ============================================================
# Helpers
# ============================================================
def ema(x, tau):
    """Discrete EMA E_n = E_{n-1} + (x_n - E_{n-1}) / tau and its derivative (x_n - E_{n-1}) / tau (per day)."""
    a = 1.0 / tau
    e = lfilter([a], [1.0, -(1.0 - a)], x, zi=[(1.0 - a) * x[0]])[0]    # starts from E_{-1} = x_0
    e_prev = np.r_[x[0], e[:-1]]
    return e, a * (x - e_prev)


def shared_cutoff(dates, frac):
    """Date d such that the share of rows with date >= d is closest to frac."""
    per_date = pd.Series(dates).value_counts().sort_index()
    on_or_after = per_date[::-1].cumsum()[::-1]
    return pd.Timestamp(on_or_after.index[np.argmin(np.abs(on_or_after.values / len(dates) - frac))])


def pick_holdout(bottom, lake_ids):
    if HOLDOUT_FRAC <= 0 or len(lake_ids) < 2:
        return []
    k = int(np.clip(round(HOLDOUT_FRAC * len(lake_ids)), 1, len(lake_ids) - 1))
    order = sorted(lake_ids, key=lambda l: bottom[l])
    rng = np.random.default_rng(HOLDOUT_SEED)
    return [order[int(rng.choice(c))] for c in np.array_split(np.arange(len(order)), k)]


def daily_forcing(era, start, end):
    """One ERA5 cell -> daily frame on [start, end] with raw forcing, EMAs and their derivatives."""
    e = era.set_index("date").sort_index()
    e = e[~e.index.duplicated()]
    e = e.reindex(pd.date_range(e.index.min(), e.index.max(), freq="D")).interpolate(limit=5)
    e["rain"] = e["rain"].clip(lower=0) * 86400.0          # kg m-2 s-1 -> mm/d
    e["snow"] = e["snow"].clip(lower=0) * 86400.0
    e = e.ffill().bfill()
    out = {}
    taus = sorted(set(DATA_TAUS) | {tau for _, tau in FIELD_DRIVERS} | {ICE_TAU})
    for v in WEATHER:
        x = e[v].values.astype("float64")
        out[v] = x
        for tau in taus:
            out[f"{v}_ema{tau}"], out[f"d_{v}_ema{tau}"] = ema(x, tau)
        for lag in DATA_LAGS.get(v, []):
            out[f"{v}_lag{lag}"] = np.r_[np.full(lag, x[0]), x[:-lag]]
    f = pd.DataFrame(out, index=e.index)
    return f.loc[(f.index >= start) & (f.index <= end)]


# ============================================================
# Main
# ============================================================
def main():
    # ---------------- observations ----------------
    cols = ["lake_id", "name", "date", "depth", "temp", "do_con", "max_depth", "secchi", "lat", "lon"] + LAKE_STATIC
    df = pd.read_csv("outputs/data_final.csv", usecols=lambda c: c in set(cols))
    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna(subset=["depth", "temp", "do_con"])
    df["depth"] = df["depth"].clip(lower=0.0)

    coords = df.groupby("lake_id")[["lat", "lon"]].median()
    inside = coords["lat"].between(*LAT_RANGE) & coords["lon"].between(*LON_RANGE)
    df = df[df["lake_id"].isin(inside[inside].index)]

    # ---------------- ERA5 cells ----------------
    lakes_list = pd.read_csv(os.path.join(DATA_DIR, "lakes_list.csv"))
    era_of = lakes_list.set_index("lake_id")["ERA_id"].to_dict()
    era = pd.read_csv(os.path.join(DATA_DIR, "ERA5_daily_means.csv")).rename(columns=ERA_COLS)
    era["date"] = pd.to_datetime(era["date"])
    era_range = era.groupby("ERA_id")["date"].agg(["min", "max"])

    # keep observations that have forcing (with a 90-day EMA warm-up before them)
    warm = pd.Timedelta(days=max(DATA_TAUS + [t for _, t in FIELD_DRIVERS]))
    df["era_id"] = df["lake_id"].map(era_of)
    ok = df["era_id"].isin(era_range.index)
    lo = df["era_id"].map(era_range["min"]) + warm
    hi = df["era_id"].map(era_range["max"])
    ok &= (df["date"] >= lo) & (df["date"] <= hi)
    print(f"observations with ERA5 forcing: {ok.sum():,} of {len(df):,} (dropped {(~ok).sum():,})")
    df = df[ok]

    counts = df.groupby("lake_id").size().sort_values(ascending=False)
    lake_ids = counts[counts >= MIN_OBS].index.tolist()
    if MAX_LAKES is not None:
        lake_ids = lake_ids[:MAX_LAKES]
    df = df[df["lake_id"].isin(lake_ids)].sort_values(["lake_id", "date", "depth"]).reset_index(drop=True)

    g = df.groupby("lake_id")
    bottom = np.fmax(g["max_depth"].max().fillna(0), g["depth"].max()).to_dict()

    # ---------------- splits ----------------
    holdout = pick_holdout(bottom, lake_ids)
    seen_ids = [l for l in lake_ids if l not in set(holdout)]
    for _ in range(20):
        seen = df[df["lake_id"].isin(seen_ids)]
        test_start = shared_cutoff(seen["date"], TEST_FRACTION)
        pre = seen[seen["date"] < test_start]
        val_start = min(shared_cutoff(pre["date"], VAL_FRACTION), test_start)
        n_dates = pre[pre["date"] < val_start].groupby("lake_id")["date"].nunique().reindex(seen_ids, fill_value=0)
        drop = n_dates[n_dates < MIN_TRAIN_DATES].index.tolist()
        if not drop:
            break
        print(f"dropping {len(drop)} lake(s) with < {MIN_TRAIN_DATES} training dates: {drop}")
        seen_ids = [l for l in seen_ids if l not in drop]
    lake_ids = [l for l in lake_ids if l in set(seen_ids) | set(holdout)]
    df = df[df["lake_id"].isin(lake_ids)].reset_index(drop=True)
    is_hold = df["lake_id"].isin(holdout).values
    split = np.where(is_hold, "holdout",
            np.where(df["date"] < val_start, "train",
            np.where(df["date"] < test_start, "val", "test")))
    df["split"] = split
    lake_index = {l: i for i, l in enumerate(lake_ids)}
    df["lake_idx"] = df["lake_id"].map(lake_index)
    print(f"{len(lake_ids)} lakes ({len(seen_ids)} seen, {len(holdout)} holdout); val from {val_start.date()}, "
          f"test from {test_start.date()}; rows: " +
          ", ".join(f"{s} {np.sum(split == s):,}" for s in ["train", "val", "test", "holdout"]))

    # ---------------- daily table ----------------
    ref_start = df["date"].min() - pd.Timedelta(days=SPINUP_DAYS)
    secchi_obs = df.groupby(["lake_id", "date"])["secchi"].median()
    frames = []
    for lid in lake_ids:
        d = df[df["lake_id"] == lid]
        start = d["date"].min() - pd.Timedelta(days=SPINUP_DAYS)
        f = daily_forcing(era[era["ERA_id"] == era_of[lid]], start, d["date"].max())
        s = secchi_obs.loc[lid].reindex(f.index).interpolate(limit_direction="both")
        f["secchi"] = s.fillna(d["secchi"].median()).fillna(df["secchi"].median()).clip(lower=0.1).values
        f["lake_idx"] = lake_index[lid]
        f["lake_id"] = lid
        frames.append(f)
    day = pd.concat(frames).rename_axis("date").reset_index()
    day["t"] = (day["date"] - ref_start).dt.days.astype("float64")
    day["ice"] = (day[f"air_temp_ema{ICE_TAU}"] < ICE_AIR_T).astype("float32")
    day_key = pd.Series(np.arange(len(day)), index=pd.MultiIndex.from_arrays([day["lake_id"], day["date"]]))
    df["day"] = day_key.reindex(pd.MultiIndex.from_arrays([df["lake_id"], df["date"]])).values
    assert not np.isnan(df["day"].values.astype(float)).any()

    day_split = np.where(day["lake_id"].isin(holdout), "holdout",
                np.where(day["date"] < val_start, "train", "after"))
    train_days = day_split == "train"

    # ---------------- normalisation (training period of seen lakes) ----------------
    X_cols = (WEATHER + [f"{v}_ema{t}" for v in WEATHER for t in DATA_TAUS]
              + [f"{v}_lag{l}" for v, ls in DATA_LAGS.items() for l in ls] + ["secchi"])
    W_cols = [f"{v}_ema{t}" for v, t in FIELD_DRIVERS]
    stat_cols = list(dict.fromkeys(X_cols + W_cols))           # X and W share some EMAs
    mu = day.loc[train_days, stat_cols].mean()
    sd = day.loc[train_days, stat_cols].std(ddof=0).replace(0, 1.0)
    X_n = ((day[X_cols] - mu[X_cols]) / sd[X_cols]).values.astype("float32")
    W_n = ((day[W_cols] - mu[W_cols]) / sd[W_cols]).values.astype("float32")
    dW_n = (day[[f"d_{c}" for c in W_cols]].values / sd[W_cols].values).astype("float32")

    # ---------------- static lake attributes ----------------
    st = df.groupby("lake_id")[[c for c in LAKE_STATIC if c in df.columns]].median().reindex(lake_ids)
    raw_area = st["area_km2"].copy()
    raw_elev = st["elevation_m"].copy()
    for c in st.columns:
        if c in LOG_STATIC:
            st[c] = np.log1p(st[c].clip(lower=0))
    st["log_bottom"] = np.log([bottom[l] for l in lake_ids])
    seen_mask = pd.Series([l not in set(holdout) for l in lake_ids], index=lake_ids)
    dead = [c for c in st.columns if st.loc[seen_mask, c].std(ddof=0) == 0 or st.loc[seen_mask, c].notna().sum() < 2]
    st = st.drop(columns=dead)
    st = ((st - st[seen_mask].mean()) / st[seen_mask].std(ddof=0)).fillna(0.0).clip(-STATIC_CLIP, STATIC_CLIP)
    # raw values used by the physics; missing -> seen-lake median
    raw_area = raw_area.fillna(raw_area[seen_mask].median()).clip(lower=0.01)
    raw_elev = raw_elev.fillna(raw_elev[seen_mask].median()).clip(lower=0.0)

    # ---------------- collocation days ----------------
    if COLLOC_PERIOD == "train":
        col_day = np.flatnonzero(train_days)
    elif COLLOC_PERIOD == "all":
        col_day = np.arange(len(day))
    else:
        raise ValueError(COLLOC_PERIOD)

    tr = df[df["split"] == "train"]
    forcing_cols = ["air_temp", "short_wave", "long_wave", "humidity", "wind_speed", "secchi"]
    arrays = dict(
        day_lake=day["lake_idx"].values.astype("int32"),
        day_t=day["t"].values.astype("float32")[:, None],
        day_forcing=day[forcing_cols].values.astype("float32"),
        day_ice=day["ice"].values.astype("float32")[:, None],
        day_W_n=W_n, day_dW_n=dW_n, day_X_n=X_n,
        obs_lake=df["lake_idx"].values.astype("int32"),
        obs_day=df["day"].values.astype("int32"),
        obs_depth=df["depth"].values.astype("float32")[:, None],
        obs_T=df["temp"].values.astype("float32")[:, None],
        obs_O=df["do_con"].values.astype("float32")[:, None],
        obs_is_fit=split == "train", obs_is_val=split == "val",
        obs_is_test=split == "test", obs_is_holdout=split == "holdout",
        col_day=col_day.astype("int32"),
    )
    names = df.groupby("lake_id")["name"].first()
    meta = dict(
        lake_ids=[int(l) for l in lake_ids], lake_names=[str(names[l]) for l in lake_ids],
        n_lakes=len(lake_ids),
        holdout_lake_idx=[lake_index[l] for l in holdout],
        lake_bottom=[float(bottom[l]) for l in lake_ids],
        lake_area_km2=raw_area.values.tolist(), lake_elevation_m=raw_elev.values.tolist(),
        lake_lat=coords.loc[lake_ids, "lat"].tolist(), lake_lon=coords.loc[lake_ids, "lon"].tolist(),
        lake_static=st.values.astype("float32").tolist(), lake_static_names=list(st.columns),
        forcing_cols=forcing_cols, X_cols=X_cols, W_cols=W_cols,
        norm_mu={c: float(mu[c]) for c in stat_cols}, norm_sd={c: float(sd[c]) for c in stat_cols},
        ref_start=str(ref_start.date()),
        doy0=float((ref_start - pd.Timestamp(ref_start.year, 1, 1)).days),
        val_start=str(val_start.date()), test_start=str(test_start.date()),
        colloc_period=COLLOC_PERIOD, ice_air_t=ICE_AIR_T,
        T_mu=float(tr["temp"].mean()), T_sd=float(tr["temp"].std()),
        O_mu=float(tr["do_con"].mean()), O_sd=float(tr["do_con"].std()),
    )

    os.makedirs(OUT_DIR, exist_ok=True)
    np.savez_compressed(os.path.join(OUT_DIR, "arrays.npz"), **arrays)
    with open(os.path.join(OUT_DIR, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    df[["lake_id", "name", "lake_idx", "date", "depth", "temp", "do_con", "split"]].to_csv(
        os.path.join(OUT_DIR, "rows.csv"), index=False)

    print(f"daily table: {len(day):,} lake-days; collocation days: {len(col_day):,} ({COLLOC_PERIOD})")
    print(f"data-expert weather columns: {len(X_cols)}; physics field drivers: {W_cols}")
    print(f"static lake attributes: {list(st.columns)}" + (f" (dropped constant: {dead})" if dead else ""))
    print(f"saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
