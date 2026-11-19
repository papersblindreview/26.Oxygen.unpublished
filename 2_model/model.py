"""
Physics-informed mixture of experts for lake temperature (T) and dissolved oxygen (O).

The physics expert estimates only the vertical diffusivity K(z, t), oxygen production
P(z, t) and oxygen consumption R(z, t). TensorFlow 2 / Keras, runs on GPU if present.

Step 3 (from the repository root):
    python3 2_model/model.py                    # mixture (default)  -> outputs/model/mixture/
    python3 2_model/model.py --mode physics     # physics expert only (gate = 1)
    python3 2_model/model.py --mode data        # data expert only   (gate = 0)
    then: python3 2_model/predict.py --mode <mode>

Inputs : outputs/prepared/arrays.npz, outputs/prepared/meta.json   (from prepare_data.py)
Outputs: outputs/model/<mode>/weights.npz, config.json, training_log.csv, physics_summary.json

Training schedule: phase 1 = physics expert alone, phase 2 = data expert and gate switched on.

Simplifications of the physics expert, and why
    * surface boundary conditions (bulk heat flux, longwave, sensible/latent heat, gas exchange): they only
      determine the surface fluxes, which are not of interest. Near the surface the fields are pinned by the
      observations, and the PDEs below are still enforced there.
    * sediment oxygen demand as a separate bottom flux: consumption is one volumetric rate R that may vary
      with depth, so sediment demand shows up as larger R near the bottom (a separate sediment flux was ~0 in earlier tests).
    * learned global scalars (theta_P, theta_R, I_k, C_bulk, gas multiplier): fixed at literature values,
      since several of them ended at their bounds.

------------------------------------------------------------------------------------------------------------
PHYSICS (z = depth in m, positive down; t in days)
------------------------------------------------------------------------------------------------------------
Two field networks give T(z, t) and O(z, t) from relative depth, seasonal harmonics, smooth weather drivers
W(t) (EMAs) and lake attributes. dX/dt = dX/dt|_W + sum_i dX/dW_i * dW_i/dt (chain rule, dW/dt known).

  heat    dT/dt = d/dz( K dT/dz ) + H                H = (1 - albedo) SW kd exp(-kd z) / (rho c_p)   (fixed)
  oxygen  dO/dt = d/dz( K dO/dz ) + P - R
          P = P20(t, lake)    * theta_P^(T-20) * PAR / (I_k + PAR)          light-limited photosynthesis
          R = R20(z, t, lake) * theta_R^(T-20) * O / (0.5 + O)              all consumption (water + sediment)
  bottom  K dT/dz = 0,  K dO/dz = 0                                          closed bottom (no flux)
  K       K = K_HS(N^2, area) * 10^c,   K_HS = Hondzo & Stefan (1993), N^2 from the model's own dT/dz
          c = c_max tanh(NN(rel. depth, log N^2, wind, ice)), weakly penalised towards 0: where the data say
          nothing about K (well-mixed water, dT/dz ~ 0), K falls back to the empirical law.

Learned quantities: K correction (decades), P20 [mg/L/d] (season, secchi, lake), R20 [mg/L/d]
(relative depth, season, secchi, lake). Both rates are bounded.

DATA EXPERT: free MLP of (depth, season, ~40 weather columns, lake attributes).
GATE: g = weight on the physics expert, from (relative depth, season, ice, lake attributes); a small penalty
favours the physics expert.
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import tensorflow as tf
from tensorflow import keras

from tensorflow.keras import layers

DATA_DIR = "outputs/prepared"

# ---- constants ----
G, RHO_CP = 9.81, 4.18e6
SEC = 86400.0
F_AIR, F_SW, F_LW, F_RH, F_WIND, F_SECCHI = range(6)       # columns of day_forcing


# ============================================================
# Helpers
# ============================================================
def mlp(n_in, n_out, hidden, n_layers=3, out_bias=0.0):
    return keras.Sequential([layers.Input(shape=(n_in,))]
                            + [layers.Dense(hidden, activation="tanh") for _ in range(n_layers)]
                            + [layers.Dense(n_out, bias_initializer=keras.initializers.Constant(out_bias))])


def logit(p):
    return float(np.log(p / (1.0 - p)))


def pos(x, beta=5.0):
    return tf.nn.softplus(beta * x) / beta


def tf_median(x):
    x = tf.sort(tf.reshape(x, [-1]))
    n = tf.shape(x)[0]
    return tf.cond(n > 0, lambda: x[n // 2], lambda: tf.constant(float("nan")))


class WarmupCosine(keras.optimizers.schedules.LearningRateSchedule):
    def __init__(self, peak, floor, warmup, total):
        super().__init__()
        self.peak, self.floor, self.warmup, self.total = peak, floor, warmup, total

    def __call__(self, step):
        s = tf.cast(step, tf.float32)
        prog = tf.clip_by_value((s - self.warmup) / float(self.total - self.warmup), 0.0, 1.0)
        cos = self.floor + 0.5 * (self.peak - self.floor) * (1.0 + tf.cos(np.pi * prog))
        return tf.where(s < self.warmup, self.peak * (s + 1.0) / self.warmup, cos)

    def get_config(self):
        return dict(peak=self.peak, floor=self.floor, warmup=self.warmup, total=self.total)


def load_prepared(data_dir=DATA_DIR):
    with open(os.path.join(data_dir, "meta.json")) as f:
        meta = json.load(f)
    with np.load(os.path.join(data_dir, "arrays.npz")) as z:
        arrays = {k: z[k] for k in z.files}
    return meta, arrays


def save_weights(model, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    np.savez(os.path.join(out_dir, "weights.npz"), *[v.numpy() for v in model.weights])


OUT_BASE = "outputs/model"
MODES = ("mixture", "physics", "data")

# ============================================================
# Configuration (saved to config.json)
# ============================================================
CFG = dict(
    mode="mixture",
    module="model",            # read by predict.py to load this file
    hidden=64,                 # field networks and data expert
    hidden_small=32,           # K correction, P20, R20, gate
    gate_init=0.9,             # initial weight on physics
    # fixed physical constants / assumptions
    albedo=0.07, par_frac=0.45, kd_coef=1.7,     # kd = kd_coef / secchi (1/m)
    ice_light=0.1,             # share of shortwave that gets through ice
    hs_N2_min=7.5e-5,          # s^-2, Hondzo-Stefan lower limit
    theta_P=1.036, theta_R=1.047,                # temperature coefficients (Arrhenius-type)
    I_k=40.0,                  # W/m2 PAR, light saturation
    half_sat_R=0.5,            # mg/L
    # bounded learned quantities
    K_corr_decades=3.0,        # |log10(K / K_HS)| <= this
    P20_max=5.0, R20_max=3.0,  # mg/L/d
    # residual scales (a residual of this size counts as 1)
    scale_T=0.5,               # °C/d
    scale_O=0.5,               # mg/L/d
    scale_flux_T=1.0,          # °C m/d
    scale_flux_O=1.0,          # g/m2/d
)

# ---- loss weights ----
W_MIX, W_PHYS_FIT, W_DATA_FIT = 1.0, 0.5, 0.5     # fit terms are MSE / variance (T and O on equal footing)
W_PDE, W_BC = 0.1, 0.1
W_K_PRIOR = 0.001              # (log10 correction of K)^2
W_GATE = 0.005                 # mean(1 - g): prefer physics unless data clearly helps

# ---- schedule ----
N_ITER = 20000
PHYS_ONLY_STEPS = 4000         # mixture mode: physics alone before the data expert and the gate start
PDE_WARMUP, PDE_RAMP = 200, 1000
BATCH, N_COLLOC = 1024, 1024
LR, LR_MIN, LR_WARMUP = 2e-3, 1e-5, 200
CLIP_NORM = 5.0
EMA_DECAY = 0.999
EVAL_EVERY, PATIENCE = 250, 12
PRED_CHUNK = 65536
SEED = 0


# ============================================================
# Model
# ============================================================
class SimpleLake(keras.Model):
    def __init__(self, meta, arrays, cfg):
        super().__init__()
        self.cfg_ = cfg
        self.mode = cfg["mode"]
        f32 = lambda x: tf.constant(np.asarray(x, dtype="float32"))

        self.bottom = f32(meta["lake_bottom"])
        self.area = f32(meta["lake_area_km2"])
        self.static = f32(meta["lake_static"])
        n_s = len(meta["lake_static_names"])

        self.day_t = f32(arrays["day_t"])
        self.day_F = f32(arrays["day_forcing"])
        self.day_ice = f32(arrays["day_ice"])
        self.day_W = f32(arrays["day_W_n"])
        self.day_dW = f32(arrays["day_dW_n"])
        self.day_X = f32(arrays["day_X_n"])
        self.i_secchi = meta["X_cols"].index("secchi")
        self.i_wind_ema = meta["W_cols"].index("wind_speed_ema7")
        self.doy0 = float(meta["doy0"])
        self.T_mu, self.T_sd = float(meta["T_mu"]), float(meta["T_sd"])
        self.O_mu, self.O_sd = float(meta["O_mu"]), float(meta["O_sd"])
        n_W, n_X = self.day_W.shape[1], self.day_X.shape[1]

        H, h = cfg["hidden"], cfg["hidden_small"]
        # data expert and gate
        self.D_net = mlp(2 + 4 + n_X + n_s, 2, H)
        self.gate_net = mlp(1 + 4 + 1 + n_s, 2, h, n_layers=2, out_bias=logit(cfg["gate_init"]))
        # physics expert
        self.T_net = mlp(1 + 4 + n_W + n_s, 1, H, out_bias=logit(self.T_mu / 40.0))
        self.O_net = mlp(1 + 4 + n_W + 1 + n_s, 1, H)
        self.K_net = mlp(4, 1, h, n_layers=2)                                  # zr, log N2, wind, ice
        self.P_net = mlp(4 + 1 + n_s, 1, h, n_layers=2, out_bias=logit(0.1))   # season, secchi, lake
        self.R_net = mlp(1 + 4 + 1 + n_s, 1, h, n_layers=2, out_bias=logit(0.1))  # + rel. depth

    # ---------------- inputs ----------------
    def season(self, t):
        w = 2.0 * np.pi / 365.25
        d = t + self.doy0
        return tf.concat([tf.sin(w * d), tf.cos(w * d), tf.sin(2 * w * d), tf.cos(2 * w * d)], axis=1)

    def day_inputs(self, day):
        g = lambda x: tf.gather(x, day)
        return dict(t=g(self.day_t), F=g(self.day_F), ice=g(self.day_ice), W=g(self.day_W),
                    dW=g(self.day_dW), X=g(self.day_X))

    def lake_inputs(self, lake):
        return dict(lf=tf.gather(self.static, lake), bottom=tf.gather(self.bottom, lake)[:, None],
                    area=tf.gather(self.area, lake)[:, None])

    @staticmethod
    def rel_depth(depth, bottom):
        return 2.0 * tf.clip_by_value(depth / bottom, 0.0, 1.0) - 1.0

    # ---------------- physics ----------------
    def fields(self, depth, t, W, L):
        zr, s = self.rel_depth(depth, L["bottom"]), self.season(t)
        T = 40.0 * tf.sigmoid(self.T_net(tf.concat([zr, s, W, L["lf"]], axis=1)))
        T_n = (T - self.T_mu) / self.T_sd
        O = pos(self.O_mu + self.O_sd * self.O_net(tf.concat([zr, s, W, T_n, L["lf"]], axis=1)))
        return T, O

    def diffusivity(self, T, T_z, depth, D, L):
        """K (m2/d) = Hondzo-Stefan(N^2, area) * 10^corr; returns K, corr (decades), log10 N^2."""
        N2_min = self.cfg_["hs_N2_min"]
        N2 = (G / 1000.0) * (-0.0136 * (T - 4.0)) * T_z                       # s^-2, > 0 when stable
        N2_eff = N2_min * (1.0 + tf.nn.softplus(5.0 * (N2 / N2_min - 1.0)) / 5.0)   # smooth max(N2, N2_min)
        K_HS = 8.17e-4 * L["area"] ** 0.56 * N2_eff ** -0.43 * 8.64           # cm2/s -> m2/d
        lgN2 = tf.math.log(N2_eff) / np.log(10.0)
        x = tf.concat([self.rel_depth(depth, L["bottom"]), (lgN2 + 3.5) / 1.5,
                       D["W"][:, self.i_wind_ema:self.i_wind_ema + 1], D["ice"]], axis=1)
        corr = self.cfg_["K_corr_decades"] * tf.tanh(self.K_net(x))
        return K_HS * 10.0 ** corr, corr, lgN2

    def light(self, depth, D):
        c = self.cfg_
        SW = D["F"][:, F_SW:F_SW + 1] * (1.0 - (1.0 - c["ice_light"]) * D["ice"])
        kd = c["kd_coef"] / tf.maximum(D["F"][:, F_SECCHI:F_SECCHI + 1], 0.1)
        att = tf.exp(-kd * depth)
        heat = (1.0 - c["albedo"]) * SW * kd * att / RHO_CP * SEC              # °C/d
        par = c["par_frac"] * SW * att                                        # W/m2
        return heat, par

    def rates20(self, depth, D, L):
        """P20 (no depth input: depth enters P only through light) and R20 (depth-dependent), mg/L/d."""
        base = tf.concat([self.season(D["t"]), D["X"][:, self.i_secchi:self.i_secchi + 1], L["lf"]], axis=1)
        zr = self.rel_depth(depth, L["bottom"])
        c = self.cfg_
        return (c["P20_max"] * tf.sigmoid(self.P_net(base)),
                c["R20_max"] * tf.sigmoid(self.R_net(tf.concat([zr, base], axis=1))))

    def interior(self, lake, day, depth):
        """PDE residuals and terms at (lake, day, depth). All terms in °C/d or mg/L/d."""
        c = self.cfg_
        D, L = self.day_inputs(day), self.lake_inputs(lake)
        t, W = D["t"], D["W"]
        with tf.GradientTape(persistent=True) as outer:
            outer.watch([depth, t, W])
            with tf.GradientTape(persistent=True) as inner:
                inner.watch(depth)
                T, O = self.fields(depth, t, W, L)
            T_z, O_z = inner.gradient(T, depth), inner.gradient(O, depth)
            K, corr, lgN2 = self.diffusivity(T, T_z, depth, D, L)
            flux_T, flux_O = K * T_z, K * O_z
        T_t = outer.gradient(T, t) + tf.reduce_sum(outer.gradient(T, W) * D["dW"], axis=1, keepdims=True)
        O_t = outer.gradient(O, t) + tf.reduce_sum(outer.gradient(O, W) * D["dW"], axis=1, keepdims=True)
        mix_T, mix_O = outer.gradient(flux_T, depth), outer.gradient(flux_O, depth)
        del inner, outer

        heat, par = self.light(depth, D)
        P20, R20 = self.rates20(depth, D, L)
        P = P20 * c["theta_P"] ** (T - 20.0) * par / (c["I_k"] + par)
        R = R20 * c["theta_R"] ** (T - 20.0) * O / (c["half_sat_R"] + O)
        return dict(T=T, O=O, T_t=T_t, O_t=O_t, mix_T=mix_T, mix_O=mix_O, heat=heat, P=P, R=R,
                    P20=P20, R20=R20, K=K, K_corr=corr, log10_N2=lgN2, zr=self.rel_depth(depth, L["bottom"]),
                    res_T=(T_t - mix_T - heat) / c["scale_T"],
                    res_O=(O_t - mix_O - P + R) / c["scale_O"])

    def _point(self, depth, D, L):
        with tf.GradientTape(persistent=True) as tape:
            tape.watch(depth)
            T, O = self.fields(depth, D["t"], D["W"], L)
        T_z, O_z = tape.gradient(T, depth), tape.gradient(O, depth)
        del tape
        K, corr, _ = self.diffusivity(T, T_z, depth, D, L)
        return T, O, T_z, O_z, K, corr

    def bottom_bc(self, lake, day):
        """No-flux bottom: residuals of K dT/dz = 0 and K dO/dz = 0."""
        c = self.cfg_
        D, L = self.day_inputs(day), self.lake_inputs(lake)
        Tb, Ob, Tzb, Ozb, Kb, cb = self._point(L["bottom"], D, L)
        return dict(bc_bheat=Kb * Tzb / c["scale_flux_T"], bc_box=Kb * Ozb / c["scale_flux_O"],
                    T_bot=Tb, O_bot=Ob, K_bot=Kb, K_corr_bot=cb)

    def boundaries(self, lake, day):
        """Bottom residuals plus surface / bottom diagnostics per (lake, day)."""
        D, L = self.day_inputs(day), self.lake_inputs(lake)
        out = self.bottom_bc(lake, day)
        z0 = tf.zeros_like(D["t"])
        Ts, Os, _, _, K0, c0 = self._point(z0, D, L)
        P20, R20s = self.rates20(z0, D, L)
        _, R20b = self.rates20(L["bottom"], D, L)
        out.update(T_surf=Ts, O_surf=Os, K_surf=K0, K_corr_surf=c0, P20=P20, R20_surf=R20s, R20_bot=R20b,
                   ice=D["ice"])
        return out

    # ---------------- data expert, gate, prediction ----------------
    def predict_fields(self, lake, day, depth):
        D, L = self.day_inputs(day), self.lake_inputs(lake)
        T_p, O_p = self.fields(depth, D["t"], D["W"], L)
        zr, s = self.rel_depth(depth, L["bottom"]), self.season(D["t"])
        d = self.D_net(tf.concat([zr, depth / 20.0, s, D["X"], L["lf"]], axis=1))
        T_d = self.T_mu + self.T_sd * d[:, 0:1]
        O_d = pos(self.O_mu + self.O_sd * d[:, 1:2])
        g = tf.sigmoid(self.gate_net(tf.concat([zr, s, D["ice"], L["lf"]], axis=1)))
        if self.mode == "physics":
            g = tf.ones_like(g)
        elif self.mode == "data":
            g = tf.zeros_like(g)
        return dict(T_phys=T_p, O_phys=O_p, T_data=T_d, O_data=O_d, g_T=g[:, 0:1], g_O=g[:, 1:2])

    @staticmethod
    def mix(p, joint):
        """joint = 0 during the physics-only phase (prediction = physics expert)."""
        g_T = joint * p["g_T"] + (1.0 - joint)
        g_O = joint * p["g_O"] + (1.0 - joint)
        return g_T * p["T_phys"] + (1 - g_T) * p["T_data"], g_O * p["O_phys"] + (1 - g_O) * p["O_data"]


# ============================================================
# Build / load / summary
# ============================================================
def build(model, arrays):
    lake = tf.constant(arrays["obs_lake"][:4])
    day = tf.constant(arrays["obs_day"][:4])
    depth = tf.constant(arrays["obs_depth"][:4])
    model.predict_fields(lake, day, depth)
    model.interior(lake, day, depth)
    model.boundaries(lake, day)
    return model


def load_model(model_dir, data_dir=DATA_DIR):
    meta, arrays = load_prepared(data_dir)
    with open(os.path.join(model_dir, "config.json")) as f:
        cfg = json.load(f)
    model = build(SimpleLake(meta, arrays, cfg), arrays)
    with np.load(os.path.join(model_dir, "weights.npz")) as w:
        for i, v in enumerate(model.weights):
            v.assign(w[f"arr_{i}"])
    return model, meta, arrays


def physics_summary(model, meta, arrays):
    """Fixed constants and per-lake mean rates at 20 °C (P20; R20 at the surface and at the bottom)."""
    c = model.cfg_
    out = dict(globals={k: c[k] for k in ["theta_P", "theta_R", "I_k", "half_sat_R"]}, lakes=[])
    for i, name in enumerate(meta["lake_names"]):
        days = np.flatnonzero(arrays["day_lake"] == i)[::7]
        if not len(days):
            continue
        D, L = model.day_inputs(tf.constant(days)), model.lake_inputs(tf.fill([len(days)], i))
        P20, R20s = model.rates20(tf.zeros_like(D["t"]), D, L)
        _, R20b = model.rates20(L["bottom"], D, L)
        out["lakes"].append(dict(lake_id=meta["lake_ids"][i], name=name, holdout=i in meta["holdout_lake_idx"],
                                 P20_mean=float(tf.reduce_mean(P20)), R20_surf_mean=float(tf.reduce_mean(R20s)),
                                 R20_bot_mean=float(tf.reduce_mean(R20b))))
    return out


# ============================================================
# Training
# ============================================================
def main(mode):
    cfg = dict(CFG, mode=mode)
    out_dir = os.path.join(OUT_BASE, mode)
    use_phys, use_data = mode in ("mixture", "physics"), mode in ("mixture", "data")
    phys_only_steps = PHYS_ONLY_STEPS if mode == "mixture" else 0

    gpus = tf.config.list_physical_devices("GPU")
    for g in gpus:
        tf.config.experimental.set_memory_growth(g, True)
    print("GPU(s):", [g.name for g in gpus] if gpus else "none, running on CPU", flush=True)
    keras.utils.set_random_seed(SEED)

    meta, arrays = load_prepared()
    model = build(SimpleLake(meta, arrays, cfg), arrays)
    tvars = model.trainable_variables
    print(f"mode {mode} -> {out_dir}/   trainable parameters: {sum(int(np.prod(v.shape)) for v in tvars):,}")

    obs = {k: tf.constant(arrays[f"obs_{k}"]) for k in ["lake", "day", "depth", "T", "O"]}
    fit_ix = tf.constant(np.flatnonzero(arrays["obs_is_fit"]).astype("int32"))
    col_day = tf.constant(arrays["col_day"])
    day_lake = tf.constant(arrays["day_lake"])
    T_var, O_var = meta["T_sd"] ** 2, meta["O_sd"] ** 2
    sets = {s: np.flatnonzero(arrays[f"obs_is_{k}"]) for s, k in
            [("val", "val"), ("test", "test"), ("hold", "holdout")]}

    schedule = WarmupCosine(LR, LR_MIN, LR_WARMUP, N_ITER)
    opt = keras.optimizers.Adam(learning_rate=schedule)
    ema_vars = [tf.Variable(v, trainable=False) for v in tvars]

    @tf.function
    def train_step(w_pde, joint, decay):
        i = tf.gather(fit_ix, tf.random.uniform([BATCH], 0, tf.shape(fit_ix)[0], tf.int32))
        b = {k: tf.gather(v, i) for k, v in obs.items()}
        cd = tf.gather(col_day, tf.random.uniform([N_COLLOC], 0, tf.shape(col_day)[0], tf.int32))
        cl = tf.gather(day_lake, cd)
        cz = tf.random.uniform([N_COLLOC, 1]) * tf.gather(model.bottom, cl)[:, None]
        with tf.GradientTape() as tape:
            p = model.predict_fields(b["lake"], b["day"], b["depth"])
            T_pred, O_pred = model.mix(p, joint)
            nmse = lambda a, y, var: tf.reduce_mean(tf.square(a - y)) / var
            L = dict(mix=nmse(T_pred, b["T"], T_var) + nmse(O_pred, b["O"], O_var),
                     phys_fit=nmse(p["T_phys"], b["T"], T_var) + nmse(p["O_phys"], b["O"], O_var),
                     data_fit=nmse(p["T_data"], b["T"], T_var) + nmse(p["O_data"], b["O"], O_var),
                     gate=tf.reduce_mean(2.0 - p["g_T"] - p["g_O"]))
            zero = tf.constant(0.0)
            if use_phys:
                r = model.interior(cl, cd, cz)
                bc = model.bottom_bc(cl, cd)
                L["pde_T"], L["pde_O"] = tf.reduce_mean(r["res_T"] ** 2), tf.reduce_mean(r["res_O"] ** 2)
                L["bc"] = tf.reduce_mean(bc["bc_bheat"] ** 2) + tf.reduce_mean(bc["bc_box"] ** 2)
                L["K_prior"] = tf.reduce_mean(tf.concat([r["K_corr"], bc["K_corr_bot"]], 0) ** 2)
            else:
                L["pde_T"] = L["pde_O"] = L["bc"] = L["K_prior"] = zero
            loss = (W_MIX * L["mix"]
                    + (W_PHYS_FIT * L["phys_fit"] if use_phys else 0.0)
                    + (joint * W_DATA_FIT * L["data_fit"] if use_data else 0.0)
                    + w_pde * (W_PDE * (L["pde_T"] + L["pde_O"]) + W_BC * L["bc"])
                    + W_K_PRIOR * L["K_prior"]
                    + (joint * W_GATE * L["gate"] if mode == "mixture" else 0.0))
        grads = tape.gradient(loss, tvars)
        grads = [tf.zeros_like(v) if g is None else g for g, v in zip(grads, tvars)]
        grads, _ = tf.clip_by_global_norm(grads, CLIP_NORM)
        opt.apply_gradients(zip(grads, tvars))
        for e, v in zip(ema_vars, tvars):
            e.assign(decay * e + (1.0 - decay) * v)
        diag = dict(loss=loss, **L, g_T=tf.reduce_mean(p["g_T"]), g_O=tf.reduce_mean(p["g_O"]))
        if use_phys:
            top, deep = r["zr"][:, 0] < -0.6, r["zr"][:, 0] > 0.2
            diag.update(K_top=tf_median(tf.boolean_mask(r["K"], top)),
                        K_deep=tf_median(tf.boolean_mask(r["K"], deep)),
                        K_corr_abs=tf.reduce_mean(tf.abs(r["K_corr"])), P=tf.reduce_mean(r["P"]),
                        R_top=tf.reduce_mean(tf.boolean_mask(r["R"], top)),
                        R_deep=tf.reduce_mean(tf.boolean_mask(r["R"], deep)))
        return diag

    @tf.function(reduce_retracing=True)
    def predict_chunk(lake, day, depth, joint):
        p = model.predict_fields(lake, day, depth)
        T, O = model.mix(p, joint)
        return dict(p, T_pred=T, O_pred=O)

    def evaluate(idx, joint):
        keys = ["T", "O", "Tphys", "Ophys", "Tdata", "Odata"]
        if not len(idx):
            return {f"{k}_rmse": float("nan") for k in keys}
        s = dict.fromkeys(keys, 0.0)
        for i0 in range(0, len(idx), PRED_CHUNK):
            j = idx[i0:i0 + PRED_CHUNK]
            p = predict_chunk(*(tf.constant(arrays[f"obs_{k}"][j]) for k in ["lake", "day", "depth"]),
                              tf.constant(joint))
            T, O = arrays["obs_T"][j], arrays["obs_O"][j]
            for k, pk, y in [("T", "T_pred", T), ("O", "O_pred", O), ("Tphys", "T_phys", T),
                             ("Ophys", "O_phys", O), ("Tdata", "T_data", T), ("Odata", "O_data", O)]:
                s[k] += float(np.sum((p[pk].numpy() - y) ** 2))
        return {f"{k}_rmse": float(np.sqrt(v / len(idx))) for k, v in s.items()}

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    best, best_step, bad, writer, t0 = np.inf, 0, 0, None, time.time()
    with open(os.path.join(out_dir, "training_log.csv"), "w", newline="") as flog:
        for step in range(1, N_ITER + 1):
            w_pde = float(np.clip((step - PDE_WARMUP) / PDE_RAMP, 0.0, 1.0))
            joint = 0.0 if step <= phys_only_steps else 1.0
            decay = min(EMA_DECAY, (1.0 + step) / (10.0 + step))
            if step == phys_only_steps + 1 and phys_only_steps:      # restart the EMA when the experts join
                for e, v in zip(ema_vars, tvars):
                    e.assign(v)
            diag = train_step(tf.constant(w_pde), tf.constant(joint), tf.constant(decay, tf.float32))
            if step % EVAL_EVERY:
                continue

            backup = [v.numpy() for v in tvars]
            for v, e in zip(tvars, ema_vars):
                v.assign(e)
            ev = {s: evaluate(idx, joint) for s, idx in sets.items()}
            score = ev["val"]["T_rmse"] / meta["T_sd"] + ev["val"]["O_rmse"] / meta["O_sd"]
            improved = step > phys_only_steps and score < best
            if improved:
                best, best_step, bad = score, step, 0
                save_weights(model, out_dir)
                with open(os.path.join(out_dir, "physics_summary.json"), "w") as f:
                    json.dump(physics_summary(model, meta, arrays), f, indent=1)
            elif step > phys_only_steps:
                bad += 1
            for v, bk in zip(tvars, backup):
                v.assign(bk)

            row = dict(step=step, lr=float(schedule(step)), w_pde=w_pde, joint=joint, val_score=score,
                       best=int(improved), seconds=round(time.time() - t0, 1),
                       **{k: float(v) for k, v in diag.items()},
                       **{f"{s}_{k}": v for s, e in ev.items() for k, v in e.items()})
            if writer is None:
                writer = csv.DictWriter(flog, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            flog.flush()
            d, v, te = row, ev["val"], ev["test"]
            msg = (f"{step:5d} loss={d['loss']:.3f} | val T={v['T_rmse']:.2f} O={v['O_rmse']:.2f} "
                   f"(phys {v['Tphys_rmse']:.2f}/{v['Ophys_rmse']:.2f}, data {v['Tdata_rmse']:.2f}/{v['Odata_rmse']:.2f})"
                   f" | test T={te['T_rmse']:.2f} O={te['O_rmse']:.2f} | hold T={ev['hold']['T_rmse']:.2f} "
                   f"O={ev['hold']['O_rmse']:.2f} | gate {d['g_T']:.2f}/{d['g_O']:.2f}")
            if use_phys:
                msg += (f"\n      pde T={d['pde_T']:.3f} O={d['pde_O']:.3f} bc={d['bc']:.3f} | K top={d['K_top']:.3g} "
                        f"deep={d['K_deep']:.3g} m2/d |corr|={d['K_corr_abs']:.2f} dec | P={d['P']:.3f} "
                        f"R top={d['R_top']:.3f} deep={d['R_deep']:.3f} mg/L/d")
            print(msg + ("  * best" if improved else ""), flush=True)
            if bad >= PATIENCE:
                print(f"early stop: no validation improvement for {PATIENCE} evaluations")
                break
    print(f"best checkpoint: step {best_step}, val score {best:.3f}; saved to {out_dir}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=MODES, default=CFG["mode"])
    main(ap.parse_args().mode)
