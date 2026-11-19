#!/bin/bash

#$ -cwd
#$ -pe smp 8
#$ -q gpu
#$ -l gpu_card=1
#$ -N predict
#$ -t 1-3
#$ -hold_jid train

# Step 4 (2_model/predict.py): predictions, physics terms and conformal intervals
# task 1 -> mixture, 2 -> physics, 3 -> data:   outputs/model/<mode>/ -> outputs/predictions/<mode>/
# predict.py prints "GPU(s): [...]" at the start; on CPU it still works, just slower.
# Submit from the repository root:   qsub jobs/2_predict.sh   (waits for the train job if it is running)

export OMP_NUM_THREADS=8
export TF_CPP_MIN_LOG_LEVEL=2

MODES=(mixture physics data)
MODE=${MODES[$((SGE_TASK_ID - 1))]}
echo "task $SGE_TASK_ID -> mode $MODE"

python3 2_model/predict.py --mode "$MODE"
