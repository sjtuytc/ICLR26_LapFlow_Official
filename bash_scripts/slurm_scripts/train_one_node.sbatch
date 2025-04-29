#!/bin/bash
#SBATCH --job-name=ours
#SBATCH --time=2:00:00                 # Time limit (hh:mm:ss)
#SBATCH --gres=gpu:H200:8              # Request 8 H100 GPUs
#SBATCH --partition=coe-gpu            # Specify the partition
#SBATCH --cpus-per-task=16              # Request 8 CPU cores per task
#SBATCH --mem-per-cpu=32G              # Allocate 32 GB per CPU core
#SBATCH --output=./saved_info/latest/O-%x.%j
#SBATCH --error=./saved_info/latest/O-%x.%jE
#SBATCH --exclude=atl1-1-03-013-26-0,atl1-1-03-014-2-0,atl1-1-03-015-16-0,atl1-1-03-014-16-0,atl1-1-03-015-23-0

ADDITIONAL_ARG="$@" 
# Load necessary modules and activate the environment if needed
echo "Starting job on $(hostname)"
echo "SLURM Job ID: $SLURM_JOB_ID"
echo "Additional args: $ADDITIONAL_ARG"

# Execute the training command
# this is the baseline

# default LR is 2e-4
$ADDITIONAL_ARG
echo "Job completed."
