#!/bin/bash
#SBATCH --job-name=multinode_EdifyImage
#SBATCH --time=2:00:00                 # Time limit (hh:mm:ss)
#SBATCH --gres=gpu:H200:8              # Request 8 H100 GPUs
#SBATCH --partition=coe-gpu            # Specify the partition
#SBATCH --cpus-per-task=16              # Request 8 CPU cores per task
#SBATCH --mem-per-cpu=32G              # Allocate 32 GB per CPU core
#SBATCH --output=./saved_info/2025-01-23/O-%x.%j
#SBATCH --error=./saved_info/2025-01-23/E-%x.%j
#SBATCH --exclude=atl1-1-03-012-8-0

# Load necessary modules and activate the environment if needed
echo "Starting job on $(hostname)"
echo "SLURM Job ID: $SLURM_JOB_ID"

# Execute the training command
# this is the baseline

# default LR is 2e-4
accelerate launch --multi_gpu --num_processes 8 --main_process_port 12414 train_flow_latent.py --exp C3BaselineF_jan28_LFM_1e-3 \
    --dataset celeba_256 --datadir ./data/celeba-lmdb \
    --batch_size 32 --num_epoch 500 \
    --image_size 128 --f 1 --num_in_channels 3 --num_out_channels 3 \
    --nf 256 --ch_mult 1 2 3 4 --attn_resolution 16 8 4 --num_res_blocks 2 \
    --lr 1e-3 --scale_factor 0.18215 --no_lr_decay \
    --model_type DiT-B/2 --num_classes 1 --label_dropout 0.0 \
    --save_content --save_content_every 1 \
    --use_grad_checkpointing --image_space
echo "Job completed."
