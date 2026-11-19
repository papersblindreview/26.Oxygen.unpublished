#!/bin/bash

#$ -cwd
#$ -pe smp 8
#$ -q long
#$ -N glm_aed
#$ -t 1-175
#$ -tc 20

# Step 6 (4_glm_aed/): GLM-AED baseline for every training lake (175): one array task per lake, at most 20 at a
# time (-tc). Run after jobs/2_predict.sh: each lake is compared with the MoE predictions in outputs/predictions/.
# A lake that fails is left out (glm_aed_<lake_id>/FAILED); finished lakes are skipped on resubmission.
# Each task calibrates on the training period with NSLOTS parallel GLM runs, does the final run, compares with
# the MoE and makes its figures -> outputs/glm_aed/glm_aed_<lake_id>/ (~1-2 GB per lake; set GLM_OUT_ROOT to
# write elsewhere). Every task then rebuilds glm_aed_summary.csv / .png from the lakes finished so far.
# Submit from the repository root:   qsub jobs/4_glm_aed.sh   (python3 4_glm_aed/glm_aed.py --list: task -> lake)
# One lake again (e.g. task 6):      qsub -t 6 jobs/4_glm_aed.sh   (add --redo below if it had finished)
# Quick check of one lake (single run, default parameters):   python3 4_glm_aed/glm_aed.py --lake 33 --no-calib
# Queue (-q) and -pe names are cluster-specific: adapt them to your scheduler.

export OMP_NUM_THREADS=1

python3 4_glm_aed/glm_aed.py --task "$SGE_TASK_ID"
python3 4_glm_aed/plot_glm_aed.py --task "$SGE_TASK_ID"
python3 4_glm_aed/glm_aed.py --summary
python3 4_glm_aed/plot_glm_aed.py --summary
