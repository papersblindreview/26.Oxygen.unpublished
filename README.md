# Physics-informed mixture of experts for lake dissolved oxygen and temperature

Code for the manuscript

> L. Menicali, S. F. Jane, D. H. Richter, D. Bolster, S. Jones, S. Castruccio.
> *A Mixture-of-Experts, Physics-Informed Neural Network Approach to Dissolved Oxygen and Temperature in Lakes.*

The model predicts temperature (T) and dissolved oxygen (DO) profiles jointly across 195 North American lakes.
For each variable, a **physics-informed expert** is combined with an unconstrained **data-driven expert** through
a gate whose weights vary with depth and season. The physics-informed experts are constrained by one-dimensional
vertical transport equations for heat and oxygen:

- both variables share the same vertical diffusivity K(z, t) (Hondzo–Stefan form with a learned correction), so
  the thermal structure controls how much oxygen reaches deeper water;
- oxygen production P (light-driven) and consumption R (temperature-dependent, larger near the bottom) are
  learned from the observations.

90% prediction intervals come from Mondrian conformal prediction (by depth bin and month). The mixture is compared
with its two ablations (physics-informed only, data-driven only) and with the process-based model **GLM-AED**
(General Lake Model 3.3 + Aquatic EcoDynamics), calibrated separately for each lake.

<!-- TODO before publishing: add the Zenodo DOI here and in the Data section -->
Data: [Zenodo archive, DOI to be added](#data)

<p align="center"><img src="docs/map.png" width="85%"><br>
<em>The 195 lakes: 175 training lakes (blue) and 20 holdout lakes (orange) never seen in training.</em></p>

## Results at a glance

Test-period lake-wise RMSE across the 173 training lakes with test observations (median and IQR):

| Model                    | Temperature (°C)   | DO (mg/L)          |
|--------------------------|--------------------|--------------------|
| **Mixture**              | **1.16** (1.00–1.43) | **1.35** (1.11–1.72) |
| Data-driven only         | 1.23 (1.04–1.54)   | 1.42 (1.14–1.74)   |
| Physics-informed only    | 1.29 (1.11–1.57)   | 1.43 (1.15–1.78)   |
| GLM-AED (per-lake calibration) | 2.03 (1.59–2.57) | 2.14 (1.63–2.69) |

<p align="center"><img src="docs/trout_seasons.png" width="95%"><br>
<em>Trout Lake (WI), test period: seasonal mean profiles of the mixture, the two ablations, the 90% conformal
interval and the observations.</em></p>

<p align="center"><img src="docs/glm_aed_summary.png" width="80%"><br>
<em>Test RMSE per lake, GLM-AED vs the mixture (points above the diagonal: the mixture is more accurate).</em></p>

<p align="center"><img src="docs/heatmaps_test_mixture.png" width="80%"><br>
<em>Mixture test RMSE by season and observation depth: errors are largest in the transitions between
stratification and mixing.</em></p>

<p align="center"><img src="docs/physics_pooled_K.png" width="95%"><br>
<em>Learned vertical diffusivity K, pooled across lakes: mixing follows the seasonal cycle of stratification.</em></p>

## Repository layout

The folders are numbered in the order they are run. Every script is run from the repository root, reads its
inputs from `data/` (the input data) or `outputs/` (earlier steps), and writes to `outputs/`.

```
1_data/                      steps 1-2: from the raw data to the model inputs
    preprocess.py              match each lake's observations to the daily ERA5 weather of its grid cell
                               data/ -> outputs/data_final.csv
    prepare_data.py            lake selection (>= 1,000 obs), holdout lakes, train / validation / test split in
                               time, covariates (EMAs, light at depth, ice indicator), collocation days,
                               standardization -> outputs/prepared/
    describe_data.py           data figures and tables -> outputs/data_description/
2_model/                     steps 3-4: the physics-informed mixture of experts
    model.py                   the model (physics-informed experts for T and DO with a shared diffusivity K and
                               separate production P and consumption R, data-driven expert, gate) and its
                               training; --mode mixture | physics | data -> outputs/model/<mode>/
    predict.py                 predictions, physics terms, lake-wise RMSE and conformal intervals
                               -> outputs/predictions/<mode>/
3_figures/                   step 5: figures of the manuscript -> outputs/figures/
    plot_results.py            RMSE heatmaps, coverage, learned K and P - R, per-lake profiles
    plot_three_lakes.py        observed vs predicted profiles of three example lakes
    plot_map.py                lake map (Fig. S1)
    map_cache/                 Natural Earth 1:50m countries / states and 1:10m lakes (public domain)
4_glm_aed/                   step 6: process-based baseline -> outputs/glm_aed/
    glm_aed.py                 GLM-AED per lake: setup, Latin-hypercube calibration on the training period,
                               final run, comparison with the MoE; --summary -> glm_aed_summary.csv
    plot_glm_aed.py            GLM-AED figures (per lake, and the summary of Fig. S4)
jobs/                        SGE job scripts, one per step (see below)
docs/                        images of this README
data/                        input data, from the Zenodo archive (not tracked by git)
outputs/                     everything the scripts write (not tracked by git)
```

## Requirements

Python 3.12 with the versions used for the manuscript (see `requirements.txt`):
numpy 2.3, pandas 3.0, scipy 1.17, tensorflow 2.19, matplotlib 3.11, cartopy 0.25, geopandas 1.1, netCDF4 1.7 and
glm-py 0.5.0 (which ships the GLM 3.3.3 binary with AED compiled in; needed only for step 6).

```bash
pip install -r requirements.txt
```

A GPU is recommended for steps 3–4 but not required.

## Data

Place the following files in `data/` (all are in the Zenodo archive):

<!-- TODO before publishing: describe how oxygen_data_clean.csv, ERA5_daily_means.csv and lakes_list.csv were
     made (they are derived files; no script in this repository creates them) -->

| File | Content | Used by |
|------|---------|---------|
| `oxygen_data_clean.csv` | DO and temperature profiles with lake attributes and Secchi depth | `preprocess.py` |
| `ERA5_daily_means.csv`  | Daily ERA5 means per ERA5 grid cell (`ERA_id`) | `preprocess.py`, `prepare_data.py`, `glm_aed.py` |
| `lakes_list.csv`        | Lake attributes and the ERA5 cell of each lake (`lake_id` → `ERA_id`) | `preprocess.py`, `prepare_data.py`, `glm_aed.py` |
| `Secchi_Data.csv`, `Productivity_Data.csv` | Secchi depth and DOC per lake | `glm_aed.py` |
| `Use_Data.csv` | Watershed land use (% agriculture) per lake | `plot_results.py` |

The lake observations come from the EDI data package *Long-term lake dissolved oxygen and temperature data,
1941–2018* (Stetler et al., 2024, [doi:10.6073/pasta/7686da566d3589b95b01c530c8cd0a22](https://doi.org/10.6073/pasta/7686da566d3589b95b01c530c8cd0a22)),
which also provides `Secchi_Data.csv`, `Productivity_Data.csv` and `Use_Data.csv`, and the weather from ERA5
(Hersbach et al., 2020).

## How to run

From the repository root, in this order:

```bash
python3 1_data/preprocess.py                    # 1. data/ -> outputs/data_final.csv                (~3 min)
python3 1_data/prepare_data.py                  # 2. -> outputs/prepared/                           (~5 min)
python3 1_data/describe_data.py                 #    -> outputs/data_description/

python3 2_model/model.py --mode mixture         # 3. -> outputs/model/mixture/       (~10 min on a GPU)
python3 2_model/model.py --mode physics         #    -> outputs/model/physics/       (ablation, gate = 1)
python3 2_model/model.py --mode data            #    -> outputs/model/data/          (ablation, gate = 0)

python3 2_model/predict.py --mode mixture       # 4. -> outputs/predictions/mixture/ (~5 min on a GPU)
python3 2_model/predict.py --mode physics
python3 2_model/predict.py --mode data

python3 3_figures/plot_results.py               # 5. -> outputs/figures/
python3 3_figures/plot_three_lakes.py
python3 3_figures/plot_map.py

python3 4_glm_aed/glm_aed.py --list             # 6. GLM-AED: the 175 training lakes and their task numbers
python3 4_glm_aed/glm_aed.py --task 1           #    one lake (calibration + final run + comparison)
python3 4_glm_aed/glm_aed.py --summary          #    -> outputs/glm_aed/glm_aed_summary.csv
python3 4_glm_aed/plot_glm_aed.py --summary     #    -> outputs/glm_aed/glm_aed_summary.png
```

`predict.py` prints the lake-wise RMSE summary for the test and holdout sets and the conformal coverage.
Table 1 of the manuscript is the median and IQR of the RMSE columns of `outputs/glm_aed/glm_aed_summary.csv`,
which holds the test RMSE of GLM-AED and of the three MoE models for the 173 lakes with both a GLM-AED run and
test observations. Step 6 must run after step 4, since each lake is compared with the MoE predictions in
`outputs/predictions/`.

### On an SGE cluster

The job scripts in `jobs/` run the same steps (queue and parallel-environment names in the `#$` lines are
cluster-specific; adapt them to your scheduler). Submit them from the repository root:

```bash
qsub jobs/1_data.sh        # steps 1-2
qsub jobs/2_train.sh       # step 3: array job, task 1 = mixture, 2 = physics, 3 = data (GPU)
qsub jobs/2_predict.sh     # step 4: array job, waits for the train job (GPU)
qsub jobs/3_figures.sh     # step 5: waits for the predict job
qsub jobs/4_glm_aed.sh     # step 6: one array task per lake (175), at most 20 at a time, 8 cores each
```

GLM-AED takes from about half an hour to several hours per lake (each calibration runs 8 GLM simulations in
parallel) and writes 1–2 GB per lake; set `GLM_OUT_ROOT` to put its output on a large disk. Finished lakes are
skipped when the array job is resubmitted, and a lake that fails is marked `FAILED` and left out of the summary.

### Starting from a later step

Each step only needs the outputs of the previous steps at the paths above, so the pipeline can start at any step
when those outputs already exist (for example, after unpacking the trained models and predictions from the
archive into `outputs/` with the same layout):

| To run | Needs |
|--------|-------|
| `1_data/preprocess.py`        | `data/` |
| `1_data/prepare_data.py`      | `data/`, `outputs/data_final.csv` |
| `2_model/model.py`            | `outputs/prepared/` |
| `2_model/predict.py`          | `outputs/prepared/`, `outputs/model/<mode>/` |
| `3_figures/*.py`              | `outputs/prepared/`, `outputs/model/<mode>/`, `outputs/predictions/<mode>/`, `data/Use_Data.csv` |
| `4_glm_aed/glm_aed.py`        | `data/`, `outputs/prepared/`, `outputs/predictions/<mode>/` |
| `4_glm_aed/plot_glm_aed.py --summary` | `outputs/glm_aed/glm_aed_summary.csv` |

`data/` and any folder in `outputs/` can also be a symbolic link to results kept elsewhere, e.g.
`ln -s /path/to/glm/output outputs/glm_aed` for the large GLM-AED output. Scripts write into the linked folder.

## Manuscript figures

| Figure | Script | Output |
|--------|--------|--------|
| Fig. 1 (example profiles)          | `1_data/describe_data.py` | `outputs/data_description/F2_example_profiles.png` |
| Fig. 2 (RMSE by season and depth)  | `3_figures/plot_results.py` | `outputs/figures/heatmaps_test_mixture.png` |
| Fig. 3 (Trout Lake profiles)       | `3_figures/plot_results.py` | `outputs/figures/deep/35_seasons.png` |
| Fig. 4 (learned diffusivity K)     | `3_figures/plot_results.py` | `outputs/figures/physics_pooled_K.png` |
| Fig. 5 (net source and agriculture)| `3_figures/plot_results.py` | `outputs/figures/physics_pooled_S_agriculture.png` |
| Fig. S1 (map)                      | `3_figures/plot_map.py` | `outputs/figures/S1_map.png` |
| Fig. S2 (data overview)            | `1_data/describe_data.py` | `outputs/data_description/F1_data_overview.png` |
| Fig. S3 (conformal coverage)       | `3_figures/plot_results.py` | `outputs/figures/coverage.png` |
| Fig. S4 (GLM-AED vs mixture)       | `4_glm_aed/plot_glm_aed.py --summary` | `outputs/glm_aed/glm_aed_summary.png` |
| Figs. S5–S6 (ablation RMSE)        | `3_figures/plot_results.py` | `outputs/figures/heatmaps_test_{data,physics}.png` |
| Figs. S7–S8 (Sparkling, Allequash) | `3_figures/plot_results.py` | `outputs/figures/mid/33_seasons.png`, `outputs/figures/shallow/26_seasons.png` |

<!-- TODO before publishing: add a License section and a LICENSE file -->

## Reproducibility

The holdout lakes, the data split and the GLM-AED Latin hypercube use fixed seeds. Neural-network training on a
GPU is not bit-for-bit deterministic, so retrained models give slightly different numbers from those in the
manuscript.
