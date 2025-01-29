#!/bin/bash

# Path to your SLURM script
# SBATCH_SCRIPT="bash_scripts/slurm_scripts/train_EdifyImage_DiT_Celeb.sbatch"
SBATCH_SCRIPT="bash_scripts/slurm_scripts/train_LFM_DiT_Celeb_single_node.sbatch"
# SBATCH_SCRIPT="bash_scripts/jan16_imagenet_LFM_DiT_L.sbatch"
# SBATCH_SCRIPT="bash_scripts/multi_node_slurm_scripts/train_LFM_DiT_Celeb.sbatch"
# SBATCH_SCRIPT="bash_scripts/jan16_multi_node_slurm_script.sbatch"
# SBATCH_SCRIPT="bash_scripts/slurm_script.sbatch"
# 8 gpus should change to two hours when using this

# Time interval between submissions (1 hours = 3600 seconds)
INTERVAL=7250

# Loop indefinitely
while true; do
    echo "Submitting SLURM job: $SBATCH_SCRIPT"
    sbatch "$SBATCH_SCRIPT"

    echo "Waiting for $INTERVAL seconds before the next submission..."
    sleep $INTERVAL
done
