# training command

# VAR
# eight cards
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 torchrun --nproc_per_node=8 train.py --depth=16 --bs=300 --ep=200 --fp16=1 --alng=1e-3 --wpe=0.1 --data_path=data/imagenet-100 --local_out_dir_path exp/oct15-var-reproduce
# six cards
CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 torchrun --nproc_per_node=6 train.py --depth=16 --bs=300 --ep=200 --fp16=1 --alng=1e-3 --wpe=0.1 --data_path=data/imagenet --local_out_dir_path exp/occupy
# Autoregressive
# CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 torchrun --nproc_per_node=6 train.py --depth=16 --bs=600 --ep=200 --fp16=1 --alng=1e-3 --wpe=0.1 --data_path=data/imagenet --local_out_dir_path exp/ar_sep_29_correct_embed --model_name ar
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 torchrun --nproc_per_node=6 train.py --depth=16 --bs=600 --ep=200 --fp16=1 --alng=1e-3 --wpe=0.1 --data_path=data/imagenet --local_out_dir_path exp/oct_5_var_baseline --model_name ar
# torchrun --nproc_per_node=8 train.py --depth=16 --bs=768 --ep=200 --fp16=1 --alng=1e-3 --wpe=0.1 --data_path=data/imagenet

# debug command
python train.py --depth=16 --bs=8 --ep=200 --fp16=1 --alng=1e-3 --wpe=0.1 --data_path=data/imagenet

##########################################################################################
# DIT Commands
##########################################################################################


# cd into DiT, train the baseline DiT, use --load_pretrained to load pretraning model
CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 torchrun --nnodes=1 --nproc_per_node=6 --master_port=12312 train.py --model DiT-B/2 --data-path ../data/imagenet-100/train --global-batch-size 3072 --ckpt-every 5000 --num-classes 100 --use-wandb
CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 torchrun --nnodes=1 --nproc_per_node=6 --master_port=12312 train.py --model DiT-XL/2 --data-path ../data/imagenet-100/train --global-batch-size 150 --ckpt-every 5000 --num-classes 1000 --load_pretrained pretrained_ckpts/DiT-XL-2-256x256.pt --use-wandb
# DiT on imagenet-10
CUDA_VISIBLE_DEVICES=0,1 torchrun --nnodes=1 --nproc_per_node=2 --master_port=12342 train.py --model DiT-B/4 --data-path /ssdscratch/zzhao465/code/VAR/data/imagenet-10/train --global-batch-size 256 --ckpt-every 5000 --num-classes 10 --use-wandb --log-every 10

# Multi-scale DiT training command
CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 torchrun --nnodes=1 --nproc_per_node=6 --master_port=12355 train.py --model MultiScaleDiT-B/4 --data-path ../data/imagenet-100/train --global-batch-size 768 --ckpt-every 5000 --num-classes 100 --use-multi-scale --use_cosmos --use-wandb
# debug
CUDA_VISIBLE_DEVICES=1 python train.py --single-card --model DiT-B/4 --data-path ../data/imagenet-10/train --global-batch-size 12 --ckpt-every 5000 --num-classes 100