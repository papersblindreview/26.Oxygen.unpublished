"""
Mechanistic baseline: GLM-AED (General Lake Model 3.3 + Aquatic EcoDynamics) for every training lake,
to compare with the physics-informed mixture of experts (2_model/model.py). Step 6, after predict.py.

    module load python
    pip install --user glm-py              # once: provides the GLM 3.3.3 binary with AED compiled in
    python3 4_glm_aed/glm_aed.py --list              # the lakes (LAKES) and their task numbers
    python3 4_glm_aed/glm_aed.py --task 3            # calibrate / run / compare the 3rd lake of LAKES  -> glm_aed_<lake_id>/ (skipped if done)
    python3 4_glm_aed/glm_aed.py --lake 33           # same, by lake_id
    python3 4_glm_aed/glm_aed.py --lake 33 --no-calib  # single run with the default parameters (quick check of the setup)
    python3 4_glm_aed/glm_aed.py --summary           # combine the lakes that are done -> glm_aed_summary.csv
    python3 4_glm_aed/glm_aed.py --task 3 --redo     # rerun a lake that has already finished
    qsub jobs/4_glm_aed.sh                 # SGE array job: one task per lake

------------------------------------------------------------------------------------------------------------
LAKES
------------------------------------------------------------------------------------------------------------
LAKES (below): every lake the MoE was trained on (all but the holdout lakes in outputs/prepared/meta.json; 175 lakes),
one SGE array task each. A lake that fails (GLM error, early stop, timeout) writes glm_aed_<lake_id>/FAILED and
is left out of the summary; the others are kept. A lake that has already finished is skipped (--redo to rerun
it), so the array job can be resubmitted after failures or time-outs. Lakes without test-period rows are run but
cannot enter the test comparison.

------------------------------------------------------------------------------------------------------------
MODEL (the same configuration for every lake)
------------------------------------------------------------------------------------------------------------
Hydrodynamics: GLM 3.3 (1-D Lagrangian layers, surface energy balance, wind / convective / shear mixing, ice and
snow). Mixing, bulk-transfer and light-band coefficients from the glm-py Sparkling Lake example (Read et al.
2019, WRR). Lake-specific: max depth and surface area (outputs/prepared/meta.json), elevation, latitude / longitude.
    hypsography  area grows linearly with height above the bottom (mean depth = max depth / 2), the shape used
                 in the Read et al. Sparkling setup; no bathymetry is available for the other lakes and the MoE
                 sees only the max depth as well
    sediment     3 zones (thirds of the depth); zone temperatures from the ERA5 mean air temperature
    water level  GLM has no inflows / outflows here, so evaporation > precipitation drained the lake (Sparkling
                 lost ~3.8 m over 18 years). A constant water-balance inflow of GW_RATE m/yr over the lake area
                 (more than any lake's evaporation deficit) enters at the surface at air temperature and
                 O2 saturation; the hypsography table ends at the initial level (GLM spills any volume above
                 the top of the table), so the level stays at the max depth. Its heat / O2 contribution is negligible (~0.1 W/m2 per K of temperature difference).
                 Checked per lake: level_start / level_min / level_max / level_end in metrics.csv; a run that
                 stops before the end of the simulation counts as failed.

Water quality: a reduced-complexity AED configuration that is common for oxygen studies:
    aed_oxygen          air-water exchange (piston velocity from wind), sediment oxygen demand
                        SOD = Fsed_oxy * theta_sed_oxy^(T-20) * O / (Ksed_oxy + O)   (bottom layers)
    aed_organic_matter  dissolved + particulate organic carbon; mineralisation of DOC consumes O2
                        (rate Rdom_minerl * theta_minerl^(T-20), O2-limited), POC settles and hydrolyses to
                        DOC, the sediment releases DOC (Fsed_doc) so the pool is resupplied over the years.
No phytoplankton: the only O2 source is the atmosphere. Production is therefore absent, which is the main
structural difference from the MoE's net source S = P - R.

Lake-specific starting values (data the MoE also has access to):
    kw          light extinction = 1.7 / median Secchi depth (Poole & Atkins), calibrated within x0.5 - x2
    DOC         initial DOC = median measured DOC (Productivity_Data.csv), 3 mg/L if none

------------------------------------------------------------------------------------------------------------
FAIRNESS OF THE COMPARISON
------------------------------------------------------------------------------------------------------------
same forcing     the ERA5 daily cell of the lake, as in the MoE (no hourly forcing for either model)
same split       calibration on the MoE training rows only (split == "train"); validation / test never used.
                 GLM is calibrated per lake (the MoE fits one model to all lakes), which favours GLM.
same rows        metrics on the rows where every model has a prediction
spin-up          start = max(ERA5 start, 15 April of the year before the first observation), uniform 4 °C,
                 saturated O2; training rows in the first BURN_IN days are not used for calibration.

Calibration, per lake:
    stage 1, physics, RMSE of temperature:  wind_factor, sw_factor, kw            (AED switched off)
    stage 2, oxygen,  RMSE of oxygen:       Fsed_oxy, Rdom_minerl, Fsed_doc        (physics fixed)
    each stage: Latin hypercube (N_LHS runs + the defaults in parallel, sized to the cores), best point kept;
    optionally (NELDER_MEAD / --nelder-mead) refined by Nelder-Mead from the best point (N_NM serial runs).

Outputs (OUT_ROOT/glm_aed_<lake_id>/; OUT_ROOT = outputs/glm_aed/, or $GLM_OUT_ROOT):
    params.json            lake setup and calibrated parameters
    calibration_log.csv    every calibration run: stage, parameters, RMSE
    predictions.csv        every observation of the lake: obs, GLM-AED, and the MoE (mixture / physics / data)
    metrics.csv            RMSE / bias by split (train / val / test) for GLM-AED and the MoE, water-level check
    timeseries.png         near-surface and near-bottom T and O in the test period
    final/                 the final GLM run (glm3.nml, aed.nml, met.csv, inflow.csv, output/output.nc, glm.log)
OUT_ROOT/glm_aed_summary.csv (--summary) test RMSE per lake, GLM-AED vs the MoE, and the differences
"""
import argparse
import glob
import json
import multiprocessing as mp
import os
import shutil
import subprocess
import tempfile
import time
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import netCDF4
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import qmc

# ============================================================
# Configuration
# ============================================================
DATA_DIR = "outputs/prepared"                          # rows.csv, meta.json (prepare_data.py)
_META = json.load(open(os.path.join(DATA_DIR, "meta.json")))
# every lake the MoE (2_model/model.py) was trained on, i.e. all but the holdout lakes, in meta.json order
LAKES = [l for i, l in enumerate(_META["lake_ids"]) if i not in _META["holdout_lake_idx"]]
ERA5 = "data/ERA5_daily_means.csv"
LAKES_LIST = "data/lakes_list.csv"
SECCHI = "data/Secchi_Data.csv"
PRODUCTIVITY = "data/Productivity_Data.csv"
OUT_ROOT = os.environ.get("GLM_OUT_ROOT", "outputs/glm_aed")   # all GLM output (large)
MOE_DIR = "outputs/predictions"                # MoE predictions: MOE_DIR/<mode>/predictions.csv (predict.py)
MODES = ["mixture", "physics", "data"]
MG_PER_MMOL_O2 = 32.0 / 1000.0                 # AED O2 in mmol/m3 -> mg/L
MMOL_C_PER_MG = 1000.0 / 12.0                  # DOC mg/L -> mmol C/m3
GW_RATE = 1.0                                  # water-balance inflow, m/yr over the lake surface area
BURN_IN = 365                                  # days after the start not used for calibration
LEVEL_WARN = 0.5                               # m: warn if the water level drifts more than this

# parameter: (default, low, high); kw is set per lake from Secchi (see phys_space)
PHYS = {"wind_factor": (1.0, 0.7, 1.3),        # multiplies ERA5 wind
        "sw_factor": (1.0, 0.8, 1.2),          # multiplies ERA5 shortwave
        "kw": (0.331, 0.15, 0.8)}              # light extinction (1/m), fallback without Secchi data
OXY = {"fsed_oxy": (-20.0, -100.0, -1.0),       # SOD at 20 °C, mmol O2/m2/d (negative = uptake)
       "rdom_minerl": (0.01, 0.001, 0.08),     # DOC mineralisation at 20 °C, 1/d
       "fsed_doc": (5.0, 0.0, 40.0)}           # sediment DOC release at 20 °C, mmol C/m2/d
FIXED_AED = dict(theta_sed_oxy=1.08, ksed_oxy=31.25, theta_minerl=1.08, kdom_minerl=31.25,
                 theta_sed_dom=1.08, ksed_dom=31.25, poc_initial=20.0,
                 rpoc_hydrol=0.05, theta_hydrol=1.07, kpom_hydrol=31.25, w_pom=-0.06)
DOC_DEFAULT = 3.0                              # mg/L, lakes without DOC data

N_WORKERS = int(os.environ.get("NSLOTS", os.cpu_count() or 1))
MIN_RUNS = 16                                  # at least this many runs per stage (Latin hypercube + defaults)
# Latin-hypercube size fills every round of parallel runs: runs per stage = smallest multiple of N_WORKERS
# >= MIN_RUNS (16 cores -> 15 + defaults; 32 cores -> 31 + defaults; 6 cores -> 17 + defaults, 3 rounds)
N_LHS = -(-MIN_RUNS // N_WORKERS) * N_WORKERS - 1
N_NM = 40                                      # Nelder-Mead runs per stage (only if NELDER_MEAD)
NELDER_MEAD = False                            # refine the Latin-hypercube optimum (slow: serial runs)
RUN_TIMEOUT = 3600                             # s per GLM run
SEED = 0


def lake_dir(lake_id):
    return os.path.join(OUT_ROOT, f"glm_aed_{lake_id}")


# ============================================================
# GLM binary and the template coefficients
# ============================================================
def glm_exe():
    path = os.environ.get("GLM_EXE")
    if not path:
        try:
            import glmpy
        except ImportError:
            raise SystemExit("glm-py is not installed: run  pip install --user glm-py  (or set GLM_EXE)")
        path = os.path.join(os.path.dirname(glmpy.__file__), "bin", "glm")
    if not os.path.isfile(path):
        raise SystemExit(f"GLM binary not found at {path}")
    return path


def template():
    """GLM namelist blocks of the glm-py Sparkling Lake example (dict of dicts, None = not set)."""
    import glmpy
    z = os.path.join(os.path.dirname(glmpy.__file__), "data", "example_sims", "sparkling_lake.glmpy")
    with zipfile.ZipFile(z) as f:
        sim = json.loads(f.read("glm_sim.json"))
    return sim["nml"]["glm"]


# ============================================================
# Lake setup
# ============================================================
def o2_sat(temp, altitude):
    """O2 saturation (mg/L), Benson & Krause polynomial, corrected for altitude."""
    t = np.clip(np.asarray(temp, float), 0, 40)
    return (14.652 - 0.41022 * t + 0.0079910 * t ** 2 - 0.000077774 * t ** 3) * np.exp(-altitude / 8434.0)


def lake_setup(lake_id):
    meta = json.load(open(os.path.join(DATA_DIR, "meta.json")))
    i = meta["lake_ids"].index(lake_id)
    if i in meta["holdout_lake_idx"]:
        raise SystemExit(f"lake {lake_id} is a holdout lake: no training rows to calibrate on")
    ll = pd.read_csv(LAKES_LIST).set_index("lake_id").loc[lake_id]
    sec = pd.read_csv(SECCHI, usecols=["lake_id", "secchi"])
    sec = sec.loc[(sec["lake_id"] == lake_id) & (sec["secchi"] > 0), "secchi"]
    doc = pd.read_csv(PRODUCTIVITY, usecols=["lake_id", "doc_mgl"])
    doc = doc.loc[(doc["lake_id"] == lake_id) & (doc["doc_mgl"] > 0), "doc_mgl"]
    return dict(lake_id=lake_id, name=meta["lake_names"][i], state=str(ll["state_prov"]),
                depth=float(meta["lake_bottom"][i]), area=float(meta["lake_area_km2"][i]) * 1e6,
                altitude=float(meta["lake_elevation_m"][i]), lat=float(meta["lake_lat"][i]),
                lon=float(meta["lake_lon"][i]), era_id=int(ll["ERA_id"]),
                secchi=float(sec.median()) if len(sec) else None,
                doc_mgl=float(doc.median()) if len(doc) else DOC_DEFAULT)


def phys_space(lake):
    space = dict(PHYS)
    if lake["secchi"]:
        kw = float(np.clip(1.7 / lake["secchi"], 0.1, 5.0))
        space["kw"] = (kw, kw / 2, kw * 2)
    return space


# ============================================================
# Namelists
# ============================================================
def fmt(v):
    if isinstance(v, bool):
        return ".true." if v else ".false."
    if isinstance(v, str):
        return f"'{v}'"
    if isinstance(v, (list, tuple, np.ndarray)):
        return ", ".join(fmt(x) for x in v)
    if isinstance(v, (float, np.floating)):
        return repr(float(v))
    return str(v)


def write_nml(path, blocks):
    with open(path, "w") as f:
        for name, params in blocks.items():
            f.write(f"&{name}\n")
            for k, v in params.items():
                if v is not None:
                    f.write(f"   {k} = {fmt(v)}\n")
            f.write("/\n")


def inflow_vars(aed):
    return ["FLOW", "TEMP", "SALT"] + (["OXY_oxy", "OGM_doc", "OGM_poc"] if aed else [])


def glm_blocks(tpl, lake, start, stop, phys, aed, sed_temp):
    keep = ["glm_setup", "time", "init_profiles", "mixing", "output", "light", "bird_model", "sediment",
            "meteorology"]
    b = {k: {p: v for p, v in tpl[k].items() if v is not None} for k in keep}
    H, A0, base = lake["depth"], lake["area"], lake["altitude"] - lake["depth"]
    b["glm_setup"]["sim_name"] = f"lake_{lake['lake_id']}"
    b["time"] = dict(timefmt=2, start=f"{start} 00:00:00", stop=f"{stop} 00:00:00", dt=3600.0,
                     timezone=float(round(lake["lon"] / 15.0)))
    # hypsography: area linear in height (mean depth = H / 2). The table ends at the crest = initial level:
    # GLM spills any volume above the top of the table, which holds the level at H. (With a table extending
    # above the crest, GLM 3.3.3 ignored crest_width / crest_factor and the lakes filled to the top of the table.)
    n = 16
    h = list(base + np.linspace(0, H, n))
    a = list(A0 * np.linspace(0, 1, n))
    b["morphometry"] = dict(lake_name=f"lake_{lake['lake_id']}", latitude=lake["lat"], longitude=lake["lon"],
                            crest_elev=base + H, bsn_len=2 * np.sqrt(A0 / np.pi), bsn_wid=2 * np.sqrt(A0 / np.pi),
                            bsn_vals=n, h=h, a=a)
    b["light"]["kw"] = phys["kw"]
    b["bird_model"]["ap"] = 1013.25 * np.exp(-lake["altitude"] / 8434.0)
    s = b["sediment"]
    s.update(n_zones=3, zone_heights=[H / 3, 2 * H / 3, H + 5.0], sed_temp_mean=sed_temp,   # top zone > level
             sed_temp_amplitude=[1.0, 1.0, 1.0], sed_temp_peak_doy=[242, 242, 242])
    m = b["meteorology"]
    m.update(meteo_fl="met.csv", subdaily=False, lw_type="LW_NET", rain_sw=False, catchrain=False,
             sw_factor=phys["sw_factor"], wind_factor=phys["wind_factor"])
    b["output"].update(out_dir="output", out_fn="output", nsave=24, csv_point_nlevs=1, csv_point_nvars=1,
                       csv_point_vars=["temp"], csv_point_frombot=[True], csv_point_at=[1.0])
    ip = b["init_profiles"]
    ip.update(lake_depth=H, num_depths=3, the_depths=[0.0, H / 2, H], the_temps=[4.0] * 3, the_sals=[0.0] * 3)
    for k in ["num_wq_vars", "wq_names", "wq_init_vals"]:
        ip.pop(k, None)
    if aed:
        names = {"OXY_oxy": o2_sat(4.0, lake["altitude"]) / MG_PER_MMOL_O2,
                 "OGM_doc": lake["doc_mgl"] * MMOL_C_PER_MG, "OGM_poc": FIXED_AED["poc_initial"]}
        ip.update(num_wq_vars=len(names), wq_names=list(names),
                  wq_init_vals=[float(v) for v in names.values() for _ in range(3)])
        b["wq_setup"] = dict(wq_lib="aed", wq_nml_file="aed.nml", ode_method=1, split_factor=1,
                             bioshade_feedback=False, repair_state=True, mobility_off=False)
    v = inflow_vars(aed)
    b["inflow"] = dict(num_inflows=1, names_of_strms=["balance"], subm_flag=[False], strm_hf_angle=[65.0],
                       strmbd_slope=[2.0], strmbd_drag=[0.016], inflow_factor=[1.0], inflow_fl=["inflow.csv"],
                       inflow_varnum=len(v), inflow_vars=v)
    b["outflow"] = dict(num_outlet=0)                       # overflow only: volume above the table spills
    order = ["glm_setup", "time", "morphometry", "init_profiles", "mixing", "output", "light", "bird_model",
             "sediment", "meteorology", "wq_setup", "inflow", "outflow"]                # as in the template
    return {k: b[k] for k in order if k in b}


def aed_blocks(oxy, lake):
    a = FIXED_AED
    return {
        "aed_models": dict(models=["aed_oxygen", "aed_organic_matter"]),
        "aed_oxygen": dict(oxy_initial=o2_sat(4.0, lake["altitude"]) / MG_PER_MMOL_O2,
                           oxy_min=0.0, oxy_max=600.0, fsed_oxy=oxy["fsed_oxy"], ksed_oxy=a["ksed_oxy"],
                           theta_sed_oxy=a["theta_sed_oxy"], altitude=lake["altitude"]),
        "aed_organic_matter": dict(
            poc_initial=a["poc_initial"], doc_initial=lake["doc_mgl"] * MMOL_C_PER_MG, pon_initial=0.0,
            don_initial=0.0, pop_initial=0.0, dop_initial=0.0, docr_initial=0.0, donr_initial=0.0,
            dopr_initial=0.0, cpom_initial=0.0, rdom_minerl=oxy["rdom_minerl"], rpoc_hydrol=a["rpoc_hydrol"],
            rpon_hydrol=a["rpoc_hydrol"], rpop_hydrol=a["rpoc_hydrol"], theta_hydrol=a["theta_hydrol"],
            theta_minerl=a["theta_minerl"], kpom_hydrol=a["kpom_hydrol"], kdom_minerl=a["kdom_minerl"],
            simdenitrification=0, dom_miner_oxy_reactant_var="OXY_oxy", doc_miner_product_variable="",
            don_miner_product_variable="", dop_miner_product_variable="", simrpools=False,
            settling=1, w_pom=a["w_pom"], resuspension=0,
            fsed_doc=oxy["fsed_doc"], fsed_don=0.0, fsed_dop=0.0, ksed_dom=a["ksed_dom"],
            theta_sed_dom=a["theta_sed_dom"], extra_diag=False),
    }


# ============================================================
# Data: forcing, inflow and observations
# ============================================================
def era5_cell(era_id):
    e = pd.read_csv(ERA5)
    e = e[e["ERA_id"] == era_id].copy()
    e["date"] = pd.to_datetime(e["date"])
    return e.set_index("date").sort_index().pipe(lambda d: d[~d.index.duplicated()])


def met_frame(e, start, stop):
    e = e.reindex(pd.date_range(start, stop, freq="D")).interpolate(limit=5).ffill().bfill()
    met = pd.DataFrame({
        "time": e.index.strftime("%Y-%m-%d"),
        "ShortWave": e["Shortwave_Radiation_Downwelling_wattPerMeterSquared"].clip(lower=0).values,
        "LongWave": e["Longwave_Radiation_Downwelling_wattPerMeterSquared"].values,      # NET longwave
        "AirTemp": e["Air_Temperature_celsius"].values,
        "RelHum": e["Relative_Humidity_percent"].clip(1, 100).values,
        "WindSpeed": e["Ten_Meter_Elevation_Wind_Speed_meterPerSecond"].clip(lower=0).values,
        "Rain": e["Rain_kilogramPerMeterSquarePerSecond"].clip(lower=0).values * 86400.0 / 1000.0,   # m/d
        "Snow": e["Snow_kilogramPerMeterSquarePerSecond"].clip(lower=0).values * 86400.0 / 1000.0,
    })
    if met.isna().any().any():
        raise ValueError("missing ERA5 forcing in the simulation period")
    return met


def inflow_frame(met, lake):
    """Water-balance inflow: GW_RATE m/yr over the lake area (m3/s), air temperature (>= 0), O2 saturated,
    DOC at the lake's initial value (no dilution)."""
    t = met["AirTemp"].clip(lower=0.0).to_numpy()
    return pd.DataFrame({
        "time": met["time"],
        "FLOW": GW_RATE * lake["area"] / (365.25 * 86400.0),
        "TEMP": t, "SALT": 0.0,
        "OXY_oxy": o2_sat(t, lake["altitude"]) / MG_PER_MMOL_O2,
        "OGM_doc": lake["doc_mgl"] * MMOL_C_PER_MG, "OGM_poc": 0.0})


def observations(lake_id):
    rows = pd.read_csv(os.path.join(DATA_DIR, "rows.csv"), parse_dates=["date"])
    obs = rows[rows["lake_id"] == lake_id].copy()
    obs["row"] = obs.index                                   # row index in rows.csv (= in MoE predictions)
    return obs.reset_index(drop=True)


# ============================================================
# Running GLM and reading its output
# ============================================================
def run_glm(run_dir, ctx, phys, oxy, aed):
    os.makedirs(run_dir, exist_ok=True)
    ctx["met"].to_csv(os.path.join(run_dir, "met.csv"), index=False, float_format="%.6g")
    ctx["inflow"][["time"] + inflow_vars(aed)].to_csv(os.path.join(run_dir, "inflow.csv"), index=False,
                                                      float_format="%.6g")
    write_nml(os.path.join(run_dir, "glm3.nml"),
              glm_blocks(ctx["tpl"], ctx["lake"], ctx["start"], ctx["stop"], phys, aed, ctx["sed_temp"]))
    if aed:
        write_nml(os.path.join(run_dir, "aed.nml"), aed_blocks(oxy, ctx["lake"]))
    with open(os.path.join(run_dir, "glm.log"), "w") as log:
        p = subprocess.run([glm_exe(), "--nml", "glm3.nml"], cwd=run_dir, stdout=log, stderr=subprocess.STDOUT,
                           timeout=RUN_TIMEOUT)
    nc = os.path.join(run_dir, "output", "output.nc")
    if p.returncode != 0 or not os.path.isfile(nc):
        with open(os.path.join(run_dir, "glm.log")) as f:
            tail = "".join(f.readlines()[-25:])
        raise RuntimeError(f"GLM failed in {run_dir} (exit {p.returncode}); end of glm.log:\n{tail}")
    return nc


class Output:
    """GLM output.nc: per output time the layer heights (top of layer, m above the bottom) and values."""

    def __init__(self, path, oxygen):
        with netCDF4.Dataset(path) as nc:
            tv = nc["time"]
            self.times = pd.to_datetime([str(d) for d in netCDF4.num2date(tv[:], tv.units)])
            sq = lambda v: np.ma.filled(np.asarray(nc[v][:], dtype=float).reshape(len(self.times), -1), np.nan)
            self.z = sq("z")
            self.ns = np.ma.filled(nc["NS"][:], 0).reshape(len(self.times)).astype(int)
            self.var = {"T": sq("temp")}
            if oxygen:
                name = next((k for k in nc.variables if k.lower() == "oxy_oxy"), None)
                if name is None:
                    raise KeyError(f"no OXY_oxy in {path}; variables: {sorted(nc.variables)}")
                self.var["O"] = sq(name) * MG_PER_MMOL_O2
        self.level = np.array([self.z[i, n - 1] for i, n in enumerate(self.ns)])   # lake depth over time

    def profile(self, i, key):
        """(depth below the surface of each layer mid-point, ascending; value) at output index i."""
        n = self.ns[i]
        top = self.z[i, :n]
        mid = 0.5 * (np.r_[0.0, top[:-1]] + top)
        depth = top[-1] - mid
        return depth[::-1], self.var[key][i, :n][::-1]

    def at(self, date, depths, key):
        """Values at the observation depths on a date: mean of the outputs at the start and end of the day."""
        out = []
        for t in [date, date + pd.Timedelta(days=1)]:
            i = self.times.searchsorted(t)
            if i >= len(self.times) or abs((self.times[i] - t).total_seconds()) > 3 * 3600:
                return np.full(len(depths), np.nan)
            d, v = self.profile(i, key)
            out.append(np.interp(depths, d, v))
        return 0.5 * (out[0] + out[1])

    def series(self, depth, key):
        """Daily series at a fixed depth below the surface."""
        return pd.Series([np.interp(depth, *self.profile(i, key)) for i in range(len(self.times))],
                         index=self.times)


def check_complete(out, stop):
    """GLM can stop early (e.g. 'STOP Water level height is higher than highest zone height') and still
    write output; such a run must not be scored on the part it did simulate."""
    if out.times[-1] < pd.Timestamp(stop) - pd.Timedelta(days=2):
        raise RuntimeError(f"GLM stopped early at {out.times[-1].date()} (simulation to {stop}); see glm.log")


def extract(out, obs, keys):
    res = {k: np.full(len(obs), np.nan) for k in keys}
    for date, g in obs.groupby("date"):
        for k in keys:
            res[k][g.index] = out.at(date, g["depth"].to_numpy(float), k)
    return res


# ============================================================
# Calibration
# ============================================================
def to_params(u, space):
    return {k: lo + float(np.clip(x, 0, 1)) * (hi - lo) for x, (k, (_, lo, hi)) in zip(u, space.items())}


def to_unit(p, space):
    return np.array([(p[k] - lo) / (hi - lo) for k, (_, lo, hi) in space.items()])


def rmse(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.sqrt(np.mean((a[m] - b[m]) ** 2))) if m.any() else np.inf


def evaluate(args):
    """One calibration run in a temporary directory; returns (params, RMSE on the calibration rows)."""
    stage, u, ctx = args
    phys = dict(ctx["phys"]) if stage == "oxy" else to_params(u, ctx["phys_space"])
    oxy = to_params(u, OXY) if stage == "oxy" else {k: v[0] for k, v in OXY.items()}
    d = tempfile.mkdtemp(prefix=f"{stage}_", dir=ctx["run_root"])
    try:
        nc = run_glm(d, ctx, phys, oxy, aed=(stage == "oxy"))
        out = Output(nc, oxygen=(stage == "oxy"))
        check_complete(out, ctx["stop"])
        tr = ctx["train"]
        key, col = ("O", "do_con") if stage == "oxy" else ("T", "temp")
        score = rmse(extract(out, tr, [key])[key], tr[col].to_numpy(float))
    except Exception as e:                                   # failed / unstable run: worst score
        print(f"   run failed: {str(e).splitlines()[0]}", flush=True)
        score = np.inf
    finally:
        shutil.rmtree(d, ignore_errors=True)
    return (phys if stage == "phys" else oxy), score


def calibrate(stage, ctx, log):
    space = ctx["phys_space"] if stage == "phys" else OXY
    u0 = qmc.LatinHypercube(d=len(space), seed=SEED).random(N_LHS)
    u0 = np.vstack([to_unit({k: v[0] for k, v in space.items()}, space), u0])    # + the defaults
    t0 = time.time()
    with mp.Pool(min(N_WORKERS, len(u0))) as pool:
        res = pool.map(evaluate, [(stage, u, ctx) for u in u0])
    for p, s in res:
        log.append(dict(stage=stage, phase="lhs", rmse=s, **p))
    best = int(np.argmin([s for _, s in res]))
    print(f"[{stage}] Latin hypercube: {len(u0)} runs in {time.time() - t0:.0f} s, best RMSE {res[best][1]:.3f}",
          flush=True)
    if not np.isfinite(res[best][1]):
        raise RuntimeError(f"[{stage}] every calibration run failed; see the 'run failed' messages above")
    if not NELDER_MEAD:
        p = res[best][0]
        print(f"[{stage}] best: " + ", ".join(f"{k} = {v:.4g}" for k, v in p.items()), flush=True)
        return p

    def f(u):
        p, s = evaluate((stage, u, ctx))
        log.append(dict(stage=stage, phase="nelder-mead", rmse=s, **p))
        return s

    r = minimize(f, u0[best], method="Nelder-Mead",
                 options=dict(maxfev=N_NM, xatol=0.01, fatol=0.005, initial_simplex=None))
    u = r.x if r.fun <= res[best][1] else u0[best]
    p = to_params(u, space)
    print(f"[{stage}] Nelder-Mead: best RMSE {min(r.fun, res[best][1]):.3f}; "
          + ", ".join(f"{k} = {v:.4g}" for k, v in p.items()), flush=True)
    return p


# ============================================================
# Comparison with the MoE
# ============================================================
def add_moe(pred):
    for mode in MODES:
        path = os.path.join(MOE_DIR, mode, "predictions.csv")
        if not os.path.exists(path):
            print(f"warning: {path} missing, {mode} not compared")
            continue
        p = pd.read_csv(path, usecols=["T_pred", "O_pred"])
        pred[f"T_moe_{mode}"] = p["T_pred"].to_numpy()[pred["row"]]
        pred[f"O_moe_{mode}"] = p["O_pred"].to_numpy()[pred["row"]]
    return pred


def metrics(pred, level):
    """RMSE / bias by split on the rows where every model has a prediction (per variable)."""
    models = ["glm"] + [m for m in MODES if f"T_moe_{m}" in pred]
    col = lambda m, k: f"{k}_glm" if m == "glm" else f"{k}_moe_{m}"
    rows = []
    for split in ["train", "val", "test"]:
        d = pred[pred["split"] == split]
        if d.empty:
            continue
        ok = {k: np.all([np.isfinite(d[col(m, k)].to_numpy(float)) for m in models], axis=0)
              & np.isfinite(d[obs].to_numpy(float)) for k, obs in [("T", "temp"), ("O", "do_con")]}
        for m in models:
            r = dict(split=split, model="GLM-AED" if m == "glm" else f"MoE {m}",
                     n_T=int(ok["T"].sum()), n_O=int(ok["O"].sum()))
            for k, obs in [("T", "temp"), ("O", "do_con")]:
                e = d[col(m, k)].to_numpy(float)[ok[k]] - d[obs].to_numpy(float)[ok[k]]
                r[f"{k}_rmse"] = float(np.sqrt(np.mean(e ** 2))) if len(e) else np.nan
                r[f"{k}_bias"] = float(np.mean(e)) if len(e) else np.nan
            rows.append(r)
    m = pd.DataFrame(rows)
    return m.assign(level_start=level[0], level_min=level.min(), level_max=level.max(), level_end=level[-1])


def plot_timeseries(pred, out, bottom, name, path):
    test = pred[pred["split"] == "test"]
    if test.empty:
        return
    t0, t1 = test["date"].min() - pd.Timedelta(days=30), test["date"].max() + pd.Timedelta(days=30)
    layers = [("near surface (≤ 2 m)", lambda d: d["depth"] <= 2.0, 1.0),
              (f"near bottom (≥ {0.75 * bottom:.0f} m)", lambda d: d["depth"] >= 0.75 * bottom, 0.9 * bottom)]
    fig, axes = plt.subplots(2, 2, figsize=(16, 8), sharex=True, sharey="row")
    for c, (lname, sel, zline) in enumerate(layers):
        for r, (key, col, lab) in enumerate([("T", "temp", "Temperature (°C)"), ("O", "do_con", "DO (mg/L)")]):
            ax = axes[r, c]
            s = out.series(zline, key)
            s = s[(s.index >= t0) & (s.index <= t1)]
            ax.plot(s.index, s.values, color="tab:blue", lw=1.2, label=f"GLM-AED at {zline:.1f} m (daily)")
            d = test[sel(test)].groupby("date")
            ax.plot(d[col].mean().index, d[col].mean().values, "ko", ms=3.5, label="observed (mean of layer)")
            mc = f"{key}_moe_mixture"
            if mc in test:
                ax.plot(d[mc].mean().index, d[mc].mean().values, "s", color="tab:red", ms=3.5,
                        label="MoE mixture (mean of layer)")
            if r == 0:
                ax.set_title(lname)
            if c == 0:
                ax.set_ylabel(lab)
    axes[0, 0].legend(loc="upper left", fontsize=9)
    fig.suptitle(f"{name}: test period")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ============================================================
# One lake
# ============================================================
def is_done(lake_id):
    f = os.path.join(lake_dir(lake_id), "metrics.csv")
    return os.path.exists(f) and "n_T" in pd.read_csv(f, nrows=1)


def run_lake(lake_id, calib):
    out_dir = lake_dir(lake_id)
    os.makedirs(out_dir, exist_ok=True)
    for f in ["metrics.csv", "predictions.csv", "FAILED"]:     # no stale result if this run fails
        if os.path.exists(os.path.join(out_dir, f)):
            os.remove(os.path.join(out_dir, f))
    lake = lake_setup(lake_id)
    print(f"GLM binary: {glm_exe()}\nlake {lake_id} {lake['name']} ({lake['state']}): max depth {lake['depth']} m, "
          f"area {lake['area'] / 1e6:.2f} km2, elevation {lake['altitude']} m, Secchi {lake['secchi']}, "
          f"DOC {lake['doc_mgl']} mg/L -> {out_dir}/   ({N_WORKERS} workers, {N_LHS + 1} runs per stage)",
          flush=True)

    obs = observations(lake_id)
    era = era5_cell(lake["era_id"])
    first = obs["date"].min()
    start = max(era.index.min(), pd.Timestamp(first.year - 1, 4, 15)).strftime("%Y-%m-%d")
    stop = min(obs["date"].max() + pd.Timedelta(days=2), era.index.max()).strftime("%Y-%m-%d")
    met = met_frame(era, start, stop)
    t_air = float(met["AirTemp"].mean())
    sed_temp = [float(np.clip(t_air, 4.0, 8.0)), float(np.clip(t_air + 1, 4.5, 9.0)),
                float(np.clip(t_air + 2, 5.0, 10.0))]
    train = obs[(obs["split"] == "train") & (obs["date"] >= pd.Timestamp(start) + pd.Timedelta(days=BURN_IN))]
    print(f"simulation {start} -> {stop} ({len(met)} days, ERA5 cell {lake['era_id']}, mean air T {t_air:.1f} °C); "
          f"observations: " + ", ".join(f"{s} {n}" for s, n in obs["split"].value_counts().items())
          + f"; calibration rows (after {BURN_IN} days of burn-in) {len(train)}", flush=True)

    ctx = dict(lake=lake, met=met, inflow=inflow_frame(met, lake), tpl=template(), start=start, stop=stop,
               sed_temp=sed_temp, phys_space=phys_space(lake), train=train.reset_index(drop=True),
               run_root=os.path.abspath(os.path.join(out_dir, "runs")))
    os.makedirs(ctx["run_root"], exist_ok=True)
    phys = {k: v[0] for k, v in ctx["phys_space"].items()}
    oxy = {k: v[0] for k, v in OXY.items()}
    log = []
    if calib:
        ctx["phys"] = phys = calibrate("phys", ctx, log)
        oxy = calibrate("oxy", ctx, log)
        pd.DataFrame(log).to_csv(os.path.join(out_dir, "calibration_log.csv"), index=False, float_format="%.5g")
    shutil.rmtree(ctx["run_root"], ignore_errors=True)
    with open(os.path.join(out_dir, "params.json"), "w") as f:
        json.dump(dict(lake=lake, calibrated=calib, nelder_mead=NELDER_MEAD, physics=phys, oxygen=oxy,
                       phys_space=ctx["phys_space"], fixed_aed=FIXED_AED, gw_rate_m_per_yr=GW_RATE,
                       sed_temp=sed_temp, start=start, stop=stop), f, indent=1)

    # final run, kept on disk
    final = os.path.join(out_dir, "final")
    shutil.rmtree(final, ignore_errors=True)
    t0 = time.time()
    nc = run_glm(final, ctx, phys, oxy, aed=True)
    print(f"final run: {time.time() - t0:.0f} s", flush=True)
    out = Output(nc, oxygen=True)
    check_complete(out, stop)
    print(f"water level (lake depth): start {out.level[0]:.2f} m, min {out.level.min():.2f} m, "
          f"max {out.level.max():.2f} m, end {out.level[-1]:.2f} m", flush=True)
    drift = np.abs(out.level - lake["depth"]).max()
    if drift > LEVEL_WARN:
        print(f"WARNING: the water level departed from the max depth by up to {drift:.2f} m", flush=True)
    sim = extract(out, obs, ["T", "O"])
    pred = add_moe(obs.assign(T_glm=sim["T"], O_glm=sim["O"]))
    pred.drop(columns=["row"]).to_csv(os.path.join(out_dir, "predictions.csv"), index=False, float_format="%.5g")
    m = metrics(pred, out.level)
    m.to_csv(os.path.join(out_dir, "metrics.csv"), index=False, float_format="%.6g")
    with pd.option_context("display.width", 200):
        print("\n" + m.drop(columns=[c for c in m if c.startswith("level_")]).round(3).to_string(index=False))
    plot_timeseries(pred, out, lake["depth"], lake["name"], os.path.join(out_dir, "timeseries.png"))
    print(f"\nsaved to {out_dir}/", flush=True)


# ============================================================
# All lakes: summary
# ============================================================
def summary(path=os.path.join(OUT_ROOT, "glm_aed_summary.csv")):
    rows, failed, no_test = [], {}, []
    for lake_id in LAKES:
        f = os.path.join(lake_dir(lake_id), "metrics.csv")
        if os.path.exists(os.path.join(lake_dir(lake_id), "FAILED")):
            failed[lake_id] = open(os.path.join(lake_dir(lake_id), "FAILED")).read().strip().splitlines()[-1][:120]
            continue
        if not os.path.exists(f):
            continue
        m = pd.read_csv(f)
        p = json.load(open(os.path.join(lake_dir(lake_id), "params.json"))).get("lake")
        if p is None or "n_T" not in m:                      # output of the earlier single-lake script
            print(f"skipping {lake_dir(lake_id)}/: old format, rerun the lake")
            continue
        t = m[m["split"] == "test"].set_index("model")
        if t.empty or not np.isfinite(t.loc["GLM-AED", ["T_rmse", "O_rmse"]].astype(float)).any():
            no_test.append(lake_id)
            continue
        r = dict(lake_id=lake_id, name=p["name"], state=p["state"], depth=p["depth"],
                 area_km2=round(p["area"] / 1e6, 2), n_T=int(t["n_T"].iloc[0]), n_O=int(t["n_O"].iloc[0]),
                 level_drift=round(max(abs(p["depth"] - m["level_min"].iloc[0]),
                                       abs(m.get("level_max", m["level_end"]).iloc[0] - p["depth"])), 2))
        for k in ["T", "O"]:
            for model in t.index:
                tag = "glm" if model == "GLM-AED" else model.split()[-1]
                r[f"{k}_{tag}"] = t.loc[model, f"{k}_rmse"]
            if "MoE mixture" in t.index:
                r[f"{k}_glm_minus_mixture"] = t.loc["GLM-AED", f"{k}_rmse"] - t.loc["MoE mixture", f"{k}_rmse"]
        rows.append(r)
    if not rows:
        print("no lake finished yet")
        return
    s = pd.DataFrame(rows).sort_values("depth")
    s.to_csv(path, index=False, float_format="%.6g")
    done = [l for l in LAKES if l in set(s["lake_id"])]
    with pd.option_context("display.width", 250, "display.max_columns", 50):
        print(s.round(2).to_string(index=False))
    print(f"\n{len(done)} of {len(LAKES)} lakes; test RMSE (median over lakes):")
    for k, u in [("T", "°C"), ("O", "mg/L")]:
        cols = [c for c in [f"{k}_glm"] + [f"{k}_{m}" for m in MODES] if c in s]
        med = ", ".join(f"{c[2:]} {s[c].median():.2f}" for c in cols)
        if f"{k}_glm_minus_mixture" in s:
            dd = s[f"{k}_glm_minus_mixture"]
            med += (f" | GLM - MoE mixture: median {dd.median():+.2f} {u}, MoE mixture better in "
                    f"{(dd > 0).sum()} of {dd.notna().sum()} lakes")
        print(f"   {k}: {med}")
    if no_test:
        print(f"finished but no test-period comparison (left out): {no_test}")
    if failed:
        print(f"failed (left out): {len(failed)}")
        for l, e in failed.items():
            print(f"   {l}: {e}")
    missing = [l for l in LAKES if l not in done and l not in failed and l not in no_test]
    if missing:
        print(f"not done yet: {missing}")
    print(f"saved {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--lake", type=int, help="lake_id")
    g.add_argument("--task", type=int, help="1-based position in LAKES (default: $SGE_TASK_ID)")
    g.add_argument("--summary", action="store_true", help="combine the finished lakes")
    g.add_argument("--list", action="store_true", help="print LAKES with their task numbers")
    ap.add_argument("--no-calib", action="store_true", help="single run with the default parameters")
    ap.add_argument("--nelder-mead", action="store_true", help="refine the calibration with Nelder-Mead (slow)")
    ap.add_argument("--redo", action="store_true", help="rerun a lake that has already finished")
    a = ap.parse_args()
    NELDER_MEAD = NELDER_MEAD or a.nelder_mead
    if a.list:
        meta = json.load(open(os.path.join(DATA_DIR, "meta.json")))
        for t, l in enumerate(LAKES, 1):
            print(t, l, meta["lake_names"][meta["lake_ids"].index(l)], "(done)" if is_done(l) else "")
    elif a.summary:
        summary()
    else:
        task = a.task or (int(os.environ["SGE_TASK_ID"]) if os.environ.get("SGE_TASK_ID", "undefined").isdigit()
                          else None)
        lake_id = a.lake if a.lake is not None else (LAKES[task - 1] if task else None)
        if lake_id is None:
            raise SystemExit("give --lake ID or --task N (or run as an SGE array task)")
        if is_done(lake_id) and not a.redo:
            print(f"lake {lake_id} already finished ({lake_dir(lake_id)}/metrics.csv); --redo to rerun it")
        else:
            try:
                run_lake(lake_id, calib=not a.no_calib)
            except BaseException as e:                       # kept out of the summary; the other lakes go on
                import traceback
                msg = traceback.format_exc()
                print(msg, flush=True)
                os.makedirs(lake_dir(lake_id), exist_ok=True)
                with open(os.path.join(lake_dir(lake_id), "FAILED"), "w") as fh:
                    fh.write(msg)
                raise SystemExit(f"lake {lake_id} failed: {e}")
