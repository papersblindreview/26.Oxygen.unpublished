#!/bin/bash

#$ -cwd
#$ -pe smp 8
#$ -q long
#$ -N figures
#$ -hold_jid predict

# Step 5 (3_figures/): figures -> outputs/figures/
# Submit from the repository root:   qsub jobs/3_figures.sh   (waits for the predict job if it is running)

export OMP_NUM_THREADS=8

python3 3_figures/plot_results.py
python3 3_figures/plot_three_lakes.py
python3 3_figures/plot_map.py
