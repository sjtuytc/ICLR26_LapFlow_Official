#!/bin/bash

# This script is used for Pyramid-Flow Video Generation Training (Using Temporal Pyramid and autoregressive training)
# It enables the autoregressive video generative training with temporal pyramid
# make sure to set, NUM_FRAMES % VIDEO_SYNC_GROUP == 0; GPUS % VIDEO_SYNC_GROUP == 0

GPUS=6  # The gpu number
SHARD_STRATEGY=zero2   # zero2 or zero3
VIDEO_SYNC_GROUP=8     # values in [4, 8, 16] The number of process that accepts the same input video, used for temporal pyramid AR training.
MODEL_NAME=pyramid_flux   # The model name, `pyramid_flux` or `pyramid_mmdit`
VARIANT=diffusion_transformer_image  # The DiT Variant
OUTPUT_DIR=./results/dec4_pf_from_scratch    # The checkpoint saving dir
BATCH_SIZE=24    # It should satisfy batch_size % 4 == 0
GRAD_ACCU_STEPS=2
RESOLUTION="192p"     # 384p or 768p / 192p for imagenet-256
NUM_FRAMES=16         # e.g., 16 for 5s, 32 for 10s
CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7

# For the 768p version, make sure to add the args:  --gradient_checkpointing

torchrun --nproc_per_node $GPUS \
    train/train_pyramid_flow.py \
    --num_workers 8 \
    --task t2i \
    --use_temporal_causal \
    --use_temporal_pyramid \
    --interp_condition_pos \
    --sync_video_input \
    --video_sync_group $VIDEO_SYNC_GROUP \
    --load_text_encoder \
    --model_name $MODEL_NAME \
    --model_path ./pretrained_models/pyramid_flow_flux_model \
    --anno_file data/imagenet-100/imagenet_100_train_annotation.jsonl \
    --model_dtype bf16 \
    --model_variant $VARIANT \
    --schedule_shift 1.0 \
    --gradient_accumulation_steps $GRAD_ACCU_STEPS \
    --output_dir $OUTPUT_DIR \
    --batch_size $BATCH_SIZE \
    --max_frames $NUM_FRAMES \
    --resolution $RESOLUTION \
    --frame_per_unit 1 \
    --lr_scheduler constant_with_warmup \
    --opt adamw \
    --opt_beta1 0.9 \
    --opt_beta2 0.95 \
    --seed 42 \
    --weight_decay 1e-4 \
    --clip_grad 1.0 \
    --lr 5e-5 \
    --warmup_steps 1000 \
    --epochs 1000 \
    --iters_per_epoch 200 \
    --print_freq 40 \
    --save_ckpt_freq 1 \
    --load_vae \
    --report_to wandb \
    --from_scratch \
    --experiment_name "Pyramid-Flow-From-Scratch"