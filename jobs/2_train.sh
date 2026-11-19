#!/bin/bash

#$ -cwd
#$ -pe smp 8
#$ -q gpu
#$ -l gpu_card=1
#$ -N train
#$ -t 1-3

# Step 3 (2_model/model.py): train the mixture and the two ablations -> outputs/model/<mode>/
# task 1 -> mixture, 2 -> physics-informed only (gate = 1), 3 -> data-driven only (gate = 0)
# Submit from the repository root:   qsub jobs/2_train.sh
# Queue (-q), GPU request (-l) and -pe names are cluster-specific: adapt them to your scheduler.

export OMP_NUM_THREADS=8
export TF_CPP_MIN_LOG_LEVEL=2

MODES=(mixture physics data)
MODE=${MODES[$((SGE_TASK_ID - 1))]}
echo "task $SGE_TASK_ID -> mode $MODE"

python3 2_model/model.py --mode "$MODE"
