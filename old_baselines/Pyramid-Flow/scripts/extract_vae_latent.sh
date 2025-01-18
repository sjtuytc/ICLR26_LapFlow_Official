#!/bin/bash

# This script is used for batch extract the vae latents for video generation training
# Since the video latent extract is very slow, pre-extract the video vae latents will save the training time

GPUS=1  # The gpu number, default is 8
MODEL_NAME=pyramid_flux     # The model name, `pyramid_flux` or `pyramid_mmdit`
VAE_MODEL_PATH=./pretrained_models/pyramid_flow_flux_model/causal_video_vae  # The VAE CKPT dir.
ANNO_FILE=data/imagenet-100/imagenet_100_train_annotation.jsonl   # The video annotation file path
WIDTH=256
HEIGHT=256
NUM_FRAMES=1

torchrun --nproc_per_node $GPUS \
    tools/extract_video_vae_latents.py \
    --batch_size 1 \
    --model_dtype bf16 \
    --model_path $VAE_MODEL_PATH \
    --anno_file $ANNO_FILE \
    --width $WIDTH \
    --height $HEIGHT \
    --num_frames $NUM_FRAMES


# python tools/extract_video_vae_latents.py --batch_size 1 --model_dtype bf16 --model_path ./pretrained_models/pyramid_flow_flux_model/causal_video_vae --anno_file data/imagenet-100/imagenet_100_train_annotation.jsonl --width 256 --height 256 --num_frames 1