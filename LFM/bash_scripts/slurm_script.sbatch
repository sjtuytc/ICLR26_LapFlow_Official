#!/bin/bash
#SBATCH -J=train_flow_matching  # Job name
#SBATCH --time=2:00:00                 # Time limit (hh:mm:ss)
#SBATCH --gres=gpu:H100:8              # Request 8 H100 GPUs
#SBATCH --partition=coe-gpu            # Specify the partition
#SBATCH --cpus-per-task=8              # Request 8 CPU cores per task
#SBATCH --mem-per-cpu=32G              # Allocate 32 GB per CPU core
#SBATCH --output=saved_info/slurm-%j.out          # Save stdout to file (%j expands to job ID)
#SBATCH --error=saved_info/slurm-%j.err           # Save stderr to file

# Load necessary modules and activate the environment if needed
# Example:
# module load cuda/11.8
# source activate my_conda_env
echo "Starting job on $(hostname)"
echo "SLURM Job ID: $SLURM_JOB_ID"

# Execute the training command
accelerate launch --multi_gpu --num_processes 8 --main_process_port 12452 train_flow_latent.py \
    --exp dec27_imagenetfull_LFM --run_id 4qth2hjl \
    --dataset imagenet_256 --datadir ./data/imagenet/train \
    --batch_size 200 --num_epoch 1000 --label_dim 1000 \
    --image_size 256 --f 8 --num_in_channels 4 --num_out_channels 4 \
    --nf 256 --ch_mult 1 2 3 4 --attn_resolution 16 8 4 --num_res_blocks 2 \
    --lr 1e-4 --scale_factor 0.18215 --no_lr_decay \
    --model_type DiT-B/2 --num_classes 1000 --label_dropout 0.1 \
    --save_content --save_content_every 1 \
    --use_grad_checkpointing

echo "Job completed."