"""
Describe the prepared dataset: summary tables and figures for the Data section.

    python3 1_data/describe_data.py     # from the repository root

Reads outputs/prepared/rows.csv and meta.json (output of prepare_data.py).
Training = train + validation rows of the training lakes (before the cutoff), Testing = their rows after
the cutoff, Holdout = all rows of the holdout lakes.
Writes to outputs/data_description/:
    F1_data_overview.png/.pdf    2x2: coverage in time, season, depth, DO distribution
    F2_example_profiles.png/.pdf   T and DO profiles of one lake at three times of the year
    table_summary.tex            train / test / all summary (tabular, paste into the manuscript)
    table_lakes.csv              one row per lake (supplement)
"""
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PREP, OUT = "outputs/prepared", "outputs/data_description"
HYPOXIA = 2.0          # mg/L
os.makedirs(OUT, exist_ok=True)

rows   = pd.read_csv(f"{PREP}/rows.csv", parse_dates=["date"])
meta   = json.load(open(f"{PREP}/meta.json"))
ts = meta["test_start"]
cutoff = pd.Timestamp(next(iter(ts.values())) if isinstance(ts, dict) else ts)   # shared cutoff
coords = pd.DataFrame({"lake_id": meta["lake_ids"], "lat": meta["lake_lat"], "lon": meta["lake_lon"]})

rows["bottom"]    = rows["lake_idx"].map(dict(enumerate(meta["lake_bottom"])))
rows["rel_depth"] = rows["depth"] / rows["bottom"]
rows["year"], rows["month"] = rows["date"].dt.year, rows["date"].dt.month
train = rows[rows.split.isin(["train", "val"])]
test, hold = rows[rows.split == "test"], rows[rows.split == "holdout"]

# ---------------------------------------------------------------- summary table
def column(d):
    prof = d.groupby(["lake_id", "date"]).ngroups
    return {
        "Lakes": f"{d.lake_id.nunique()}",
        "Observations": f"{len(d):,}".replace(",", "{,}"),
        "Profiles (lake--date)": f"{prof:,}".replace(",", "{,}"),
        "Period": f"{d.date.min().year}--{d.date.max().year}",
        "Depth, median (max) (m)": f"{d.depth.median():.1f} ({d.depth.max():.1f})",
        "Temperature, mean $\\pm$ SD ($^{\\circ}$C)": f"{d.temp.mean():.1f} $\\pm$ {d.temp.std():.1f}",
        "Temperature, range ($^{\\circ}$C)": f"{d.temp.min():.1f} to {d.temp.max():.1f}",
        "DO, mean $\\pm$ SD (mg/L)": f"{d.do_con.mean():.2f} $\\pm$ {d.do_con.std():.2f}",
        "DO, range (mg/L)": f"{d.do_con.min():.2f} to {d.do_con.max():.2f}",
        f"Observations with DO $<$ {HYPOXIA:g} mg/L (\\%)": f"{100 * (d.do_con < HYPOXIA).mean():.1f}",
        "Observations in Jun--Sep (\\%)": f"{100 * d.month.between(6, 9).mean():.1f}",
    }

summ = pd.DataFrame({"Training": column(train), "Testing": column(test), "Holdout lakes": column(hold),
                     "All": column(rows)})
with open(f"{OUT}/table_summary.tex", "w") as f:
    f.write("\\begin{tabular}{lrrrr}\n\\hline\n & " + " & ".join(summ.columns) + " \\\\\n\\hline\n")
    for k, r in summ.iterrows():
        f.write(k + " & " + " & ".join(r.values) + " \\\\\n")
    f.write("\\hline\n\\end{tabular}\n")
print(summ.to_string())

# ---------------------------------------------------------------- per-lake table
g = rows.groupby("lake_idx")
lakes = pd.DataFrame({
    "lake_id": g.lake_id.first(), "name": g.name.first(),
    "max_depth_m": pd.Series(meta["lake_bottom"]),
    "n_obs": g.size(), "n_profiles": g.apply(lambda d: d.groupby("date").ngroups),
    "first_year": g.year.min(), "last_year": g.year.max(),
    "n_test_obs": g.apply(lambda d: int((d.split == "test").sum())),
    "pct_hypoxic": g.apply(lambda d: 100 * (d.do_con < HYPOXIA).mean()),
}).merge(coords[["lake_id", "lat", "lon"]], on="lake_id").sort_values("n_obs", ascending=False)
lakes.round(2).to_csv(f"{OUT}/table_lakes.csv", index=False)
print("\nobservations per lake: median %d, min %d, max %d" % (lakes.n_obs.median(), lakes.n_obs.min(), lakes.n_obs.max()))
print("profiles per lake:     median %d, min %d, max %d" % (lakes.n_profiles.median(), lakes.n_profiles.min(), lakes.n_profiles.max()))
print("max depth (m):         median %.1f, min %.1f, max %.1f" % (lakes.max_depth_m.median(), lakes.max_depth_m.min(), lakes.max_depth_m.max()))

# ---------------------------------------------------------------- overview figure
fig, ax = plt.subplots(2, 2, figsize=(15, 8))
ax = ax.ravel()

# (a) coverage in time
yr = rows.groupby(["year", "split"]).size().unstack(fill_value=0).reindex(columns=["train", "val", "test", "holdout"], fill_value=0)
yr["train"] += yr["val"]
ax[0].bar(yr.index, yr["train"], label="Training", color="tab:blue")
ax[0].bar(yr.index, yr["test"], bottom=yr["train"], label="Testing", color="tab:orange")
ax[0].bar(yr.index, yr["holdout"], bottom=yr["train"] + yr["test"], label="Holdout lakes", color="tab:green")
ax[0].axvline(cutoff.year + cutoff.dayofyear / 365.25, color="k", ls="--", lw=1)
ax[0].set(xlabel="Year", ylabel="Observations", title="(a) Coverage in time"); ax[0].legend()

# (b) seasonality
mo = rows.groupby("month").size().reindex(range(1, 13), fill_value=0)
ax[1].bar(mo.index, mo.values, color="tab:gray")
ax[1].set(xlabel="Month", ylabel="Observations", title="(b) Seasonality", xticks=range(1, 13))

# (c) depth coverage
ax[2].hist(rows.rel_depth.clip(0, 1), bins=40, color="tab:gray")
ax[2].set(xlabel="Depth / maximum depth of the lake", ylabel="Observations", title="(c) Depth coverage")

# (d) DO distribution
bins = np.linspace(0, rows.do_con.quantile(0.999), 50)
ax[3].hist(train.do_con, bins=bins, alpha=0.6, density=True, label="Training")
ax[3].hist(test.do_con, bins=bins, alpha=0.6, density=True, label="Testing")
ax[3].hist(hold.do_con, bins=bins, alpha=0.6, density=True, label="Holdout lakes")
ax[3].axvline(HYPOXIA, color="r", ls="--", lw=1)
ax[3].set(xlabel="DO (mg/L)", ylabel="Density", title=f"(d) DO (dashed: {HYPOXIA:g} mg/L)"); ax[3].legend()

fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(f"{OUT}/F1_data_overview.{ext}", dpi=200)
plt.close(fig)

# ---------------------------------------------------------------- example profiles
lid = lakes.iloc[0]["lake_id"]                                    # lake with the most observations
ex = lakes.iloc[0]
print(f"\nexample lake: {ex['name']} (id={lid}), lat = {ex['lat']:.4f}, lon = {ex['lon']:.4f}, "
      f"max depth = {ex['max_depth_m']:.1f} m")

L = rows[rows.lake_id == lid]
prof = L.groupby("date").agg(n=("depth", "size"), year=("year", "first")).query("n >= 8")
year = prof.groupby("year").size().idxmax()                       # year with the most well-sampled profiles
prof = prof[prof.year == year]
targets = [(6, 1), (8, 15), (10, 15)]                             # early summer, late summer, autumn
dates = []
for m, d in targets:
    t0 = pd.Timestamp(year, m, d)
    dates.append((prof.index.to_series() - t0).abs().idxmin())
fig, ax = plt.subplots(1, 2, figsize=(8, 5), sharey=True)
for dt, c, mk in zip(dates, ["tab:green", "tab:red", "tab:blue"], ["o", "s", "^"]):
    p = L[L.date == dt].sort_values("depth")
    ax[0].plot(p.temp, p.depth, marker=mk, ls="-", color=c, ms=4, label=str(dt.date()))
    ax[1].plot(p.do_con, p.depth, marker=mk, ls="-", color=c, ms=4)
ax[0].invert_yaxis()
ax[0].set(title="Temperature", xlabel="$^{\\circ}$C", ylabel="Depth (m)"); ax[0].legend()
ax[1].set(title="Oxygen", xlabel="mg/L")
ax[0].set_xlim(-1,26)
ax[1].set_xlim(-1,26)
ax[0].grid(True, ls="--", alpha=0.5)
ax[1].grid(True, ls="--", alpha=0.5)
fig.suptitle(f'{lakes.iloc[0]["name"]} Lake')
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(f"{OUT}/F2_example_profiles.{ext}", dpi=200)
plt.close(fig)
print(f"\nsaved to {OUT}/")