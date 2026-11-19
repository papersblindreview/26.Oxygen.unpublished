#!/bin/bash

#$ -cwd
#$ -pe smp 8
#$ -q long
#$ -N data

# Steps 1-2 (1_data/): data/ -> outputs/data_final.csv -> outputs/prepared/ (+ outputs/data_description/)
# Submit from the repository root:   qsub jobs/1_data.sh
# Then: jobs/2_train.sh -> jobs/2_predict.sh -> jobs/3_figures.sh, and jobs/4_glm_aed.sh.
# Queue (-q) and parallel environment (-pe) names are cluster-specific: adapt them to your scheduler.

export OMP_NUM_THREADS=8

set -e
echo "=== preprocess.py  $(date)";    python3 1_data/preprocess.py
echo "=== prepare_data.py  $(date)";  python3 1_data/prepare_data.py
echo "=== describe_data.py  $(date)"; python3 1_data/describe_data.py
echo "=== done  $(date)"
