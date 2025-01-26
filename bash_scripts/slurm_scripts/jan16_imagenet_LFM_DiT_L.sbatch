#!/bin/bash
#SBATCH --job-name=multinode_FM
#SBATCH --time=1:00:00                 # Time limit (hh:mm:ss)
#SBATCH --gres=gpu:H100:8              # Request 8 H100 GPUs
#SBATCH --partition=coe-gpu            # Specify the partition
#SBATCH --cpus-per-task=16              # Request 8 CPU cores per task
#SBATCH --mem-per-cpu=32G              # Allocate 32 GB per CPU core
#SBATCH --output=./saved_info/2025-01-16-imagenet-LFM-DiT-L/O-%x.%j
#SBATCH --error=./saved_info/2025-01-16-imagenet-LFM-DiT-L/E-%x.%j
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1          # crucial - only 1 task per dist per node!

set -x -e

echo "START TIME: $(date)"

# Training setup
GPUS_PER_NODE=8
# so processes know who to talk to
MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
MASTER_PORT=12352
NNODES=$SLURM_NNODES
NODE_RANK=$SLURM_PROCID 
WORLD_SIZE=$(($GPUS_PER_NODE*$NNODES))

CMD=" \
    train_flow_latent.py \
    --exp jan16_imagenet_dit_L2_LFM --run_id rpsrflu3 \
    --dataset imagenet_256 --datadir ./data/imagenet/train \
    --batch_size 256 --num_epoch 1000 --label_dim 1000 \
    --image_size 256 --f 8 --num_in_channels 4 --num_out_channels 4 \
    --nf 256 --ch_mult 1 2 3 4 --attn_resolution 16 8 4 --num_res_blocks 2 \
    --lr 1e-4 --scale_factor 0.18215 --no_lr_decay \
    --model_type DiT-L/2 --num_classes 1000 --label_dropout 0.1 \
    --save_content --save_content_every 1 \
    --use_grad_checkpointing \
    "

LAUNCHER="accelerate launch \
    --multi_gpu \
    --num_machines $NNODES \
    --num_processes $WORLD_SIZE \
    --main_process_ip "$MASTER_ADDR" \
    --main_process_port $MASTER_PORT \
    --num_processes $WORLD_SIZE \
    --machine_rank \$SLURM_PROCID \
    --role $SLURMD_NODENAME: \
    --rdzv_conf rdzv_backend=c10d \
    --max_restarts 0 \
    --tee 3 \
"

SRUN_ARGS=" \
    --wait=20 \
    --kill-on-bad-exit=1 \
    "

clear; srun $SRUN_ARGS --jobid $SLURM_JOB_ID bash -c "$LAUNCHER $CMD" 2>&1 | tee ./saved_info/2025-01-16/%x-%j.txt

echo "END TIME: $(date)"