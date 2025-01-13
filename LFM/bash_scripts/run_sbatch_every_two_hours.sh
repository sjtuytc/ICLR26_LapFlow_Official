#!/bin/bash

# Path to your SLURM script
SBATCH_SCRIPT="bash_scripts/slurm_script.sbatch"

# Time interval between submissions (2 hours = 7200 seconds)
INTERVAL=7260

# Loop indefinitely
while true; do
    echo "Submitting SLURM job: $SBATCH_SCRIPT"
    sbatch "$SBATCH_SCRIPT"

    echo "Waiting for $INTERVAL seconds before the next submission..."
    sleep $INTERVAL
done