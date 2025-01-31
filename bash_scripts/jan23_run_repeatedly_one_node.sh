#!/bin/bash

# Check if a script argument is provided
if [ -z "$1" ]; then
    echo "Usage: $0 <SBATCH_SCRIPT>"
    exit 1
fi

SBATCH_SCRIPT="./bash_scripts/slurm_scripts/train_one_node.sbatch"
ADDITIONAL_ARG="$@"

# Time interval between submissions (1 hours = 3600 seconds)
INTERVAL=7250

# Loop indefinitely
while true; do
    echo "Submitting SLURM job: $SBATCH_SCRIPT"
    sbatch "$SBATCH_SCRIPT" "$ADDITIONAL_ARG"

    echo "Waiting for $INTERVAL seconds before the next submission..."
    sleep $INTERVAL
done
