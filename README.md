# Physics-informed mixture of experts for lake dissolved oxygen and temperature

Code for the manuscript

> *A Mixture-of-Experts, Physics-Informed Neural Network Approach to Dissolved Oxygen and Temperature in Lakes.*

The model predicts temperature and dissolved oxygen (DO) profiles jointly across 195 North American lakes. For each
variable, it combines a physics-informed expert, constrained by vertical transport equations for heat and oxygen,
with a data-driven expert, weighting the two by depth and season. Prediction intervals come from conformal
prediction. The model is compared with its two experts alone and with the process-based lake model GLM-AED.

Data: [Hugging Face Dataset](https://huggingface.co/datasets/papersblindreview/26.Oxygen.unpublished)

<p align="center"><img src="docs/map.png" width="85%"><br>
<em>The 195 lakes: 175 training lakes (blue) and 20 holdout lakes (orange) never seen in training.</em></p>

## Results at a glance

Test-period RMSE across the 173 training lakes with test observations (median across lakes and IQR):

| Model                          | Temperature (°C)     | DO (mg/L)            |
|--------------------------------|----------------------|----------------------|
| **Mixture**                    | **1.16** (1.00–1.43) | **1.35** (1.11–1.72) |
| Data-driven only               | 1.23 (1.04–1.54)     | 1.42 (1.14–1.74)     |
| Physics-informed only          | 1.29 (1.11–1.57)     | 1.43 (1.15–1.78)     |
| GLM-AED (calibrated per lake)  | 2.03 (1.59–2.57)     | 2.14 (1.63–2.69)     |

<p align="center"><img src="docs/trout_seasons.png" width="95%"><br>
<em>Trout Lake (WI), test period: predicted and observed seasonal profiles, with the 90% prediction interval.</em></p>

<p align="center"><img src="docs/glm_aed_summary.png" width="80%"><br>
<em>Test RMSE per lake, GLM-AED vs the mixture (above the diagonal: the mixture is more accurate).</em></p>

<p align="center"><img src="docs/heatmaps_test_mixture.png" width="80%"><br>
<em>Mixture test RMSE by season and depth.</em></p>

<p align="center"><img src="docs/physics_pooled_K.png" width="95%"><br>
<em>Learned vertical mixing, pooled across lakes.</em></p>

## Repository layout

The folders are numbered in the order they are run.

```
1_data/       prepare the data: match observations to weather, split, build model inputs
2_model/      train the model (model.py) and make predictions (predict.py)
3_figures/    figures of the manuscript
4_glm_aed/    process-based baseline (GLM-AED) and its comparison with the model
jobs/         job scripts to run each step on an SGE cluster
docs/         images of this README
data/         input data, from the Hugging Face dataset (not tracked by git)
outputs/      everything the scripts write (not tracked by git)
```

## Requirements

Python 3.12 and the packages in `requirements.txt` (the versions used for the manuscript):

```bash
pip install -r requirements.txt
```

A GPU is recommended for training and prediction but not required. `glm-py` is needed only for the GLM-AED
baseline.

## Data

Place the input files from the
[Hugging Face dataset](https://huggingface.co/datasets/papersblindreview/26.Oxygen.unpublished) in `data/`, for
example with:

```bash
pip install -U huggingface_hub
hf download papersblindreview/26.Oxygen.unpublished --repo-type dataset --local-dir data
```

| File | Content |
|------|---------|
| `oxygen_data_clean.csv` | Temperature and DO profiles with lake attributes |
| `ERA5_daily_means.csv`  | Daily weather (ERA5) |
| `lakes_list.csv`        | Lake attributes and the ERA5 grid cell of each lake |
| `Secchi_Data.csv`, `Productivity_Data.csv`, `Use_Data.csv` | Water clarity, organic carbon and watershed land use |

`oxygen_data_clean.csv`, `ERA5_daily_means.csv` and `lakes_list.csv` were prepared by the authors. The lake
observations come from the EDI data package *Long-term lake dissolved oxygen and temperature data, 1941–2018*
([doi:10.6073/pasta/7686da566d3589b95b01c530c8cd0a22](https://doi.org/10.6073/pasta/7686da566d3589b95b01c530c8cd0a22)),
which also provides the Secchi, productivity and land-use files, and the weather is the daily mean of the ERA5
reanalysis ([doi:10.1002/qj.3803](https://doi.org/10.1002/qj.3803)) at the grid cell of each lake.

## How to run

From the repository root, in this order:

```bash
python3 1_data/preprocess.py                    # 1. match observations and weather -> outputs/data_final.csv
python3 1_data/prepare_data.py                  # 2. model inputs
python3 1_data/describe_data.py                 #    data figures and tables

python3 2_model/model.py --mode mixture         # 3. train the model
python3 2_model/model.py --mode physics         #    physics-informed expert only
python3 2_model/model.py --mode data            #    data-driven expert only

python3 2_model/predict.py --mode mixture       # 4. predictions and prediction intervals
python3 2_model/predict.py --mode physics
python3 2_model/predict.py --mode data

python3 3_figures/plot_results.py               # 5. figures
python3 3_figures/plot_three_lakes.py
python3 3_figures/plot_map.py

python3 4_glm_aed/glm_aed.py --task 1           # 6. GLM-AED for one lake (1 to 175; --list shows them)
python3 4_glm_aed/glm_aed.py --summary          #    comparison across lakes
python3 4_glm_aed/plot_glm_aed.py --summary
```

Each step reads the outputs of the previous ones from `outputs/`, so the pipeline can also start from a later step
when those outputs exist. Training and prediction take minutes on a GPU; GLM-AED takes from about half an hour to
several hours per lake and writes 1–2 GB per lake (set `GLM_OUT_ROOT` to write it elsewhere).

On an SGE cluster, the scripts in `jobs/` run the same steps (adapt the queue names to your cluster):

```bash
qsub jobs/1_data.sh        # steps 1-2
qsub jobs/2_train.sh       # step 3
qsub jobs/2_predict.sh     # step 4 (waits for training)
qsub jobs/3_figures.sh     # step 5 (waits for prediction)
qsub jobs/4_glm_aed.sh     # step 6, one task per lake
```

## Manuscript figures

| Figure | Script |
|--------|--------|
| Figs. 1, S2       | `1_data/describe_data.py` |
| Figs. 2–5, S3, S5–S8 | `3_figures/plot_results.py` |
| Fig. S1           | `3_figures/plot_map.py` |
| Fig. S4, Table 1  | `4_glm_aed/plot_glm_aed.py --summary`, `4_glm_aed/glm_aed.py --summary` |

## Reproducibility

The data split and the GLM-AED calibration use fixed seeds. Neural-network training on a GPU is not bit-for-bit
deterministic, so retrained models give slightly different numbers from those in the manuscript.
