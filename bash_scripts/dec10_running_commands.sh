############################################################################################################
# Flow Matching Baseline (LFM) commands summary
############################################################################################################
# use run_sbatch_every_two_hours.sh to auto requeue jobs
srun --time=4:00:00 --gres=gpu:H100:4 --partition=ice-gpu --cpus-per-task=4 --mem-per-cpu=6G --pty bash
srun --time=2:00:00 --gres=gpu:H200:8 --partition=coe-gpu --cpus-per-task=8 --mem-per-cpu=32G --pty --exclude=atl1-1-03-012-8-0 bash
srun --time=2:00:00 --gres=gpu:H200:8 --partition=coe-gpu --cpus-per-task=8 --mem-per-cpu=32G --pty --nodelist=atl1-1-03-013-26-0 bash

bash bash_scripts/jan23_run_repeatedly_one_node.sh + Running command

# [train][SiT][ImagenetFull][Dice-8GPUs-H200]
export WANDB_KEY="05f0a1690d6802d6714bfe7d8aea302e690f7c27"
export ENTITY="flair-gen"
export PROJECT="multidim_diffusion"
torchrun --nnodes=1 --nproc_per_node=8 train.py --model SiT-XL/2 --data-path ./data/imagenet/train --wandb --ckpt results/C1-SiT-XL-2-Linear-velocity-None/checkpoints/content.pt
torchrun --nnodes=1 --nproc_per_node=1 train.py --model SiT-XL/2 --data-path ./data/imagenet/train --wandb --ckpt results/C1-SiT-XL-2-Linear-velocity-None/checkpoints/content.pt

# [train][Flow Matching][ImagenetFull][Dice-8GPUs]
accelerate launch --multi_gpu --num_processes 8 --main_process_port 12452 train_flow_latent.py --exp jan16_imagenet_dit_L2_LFM --run_id rpsrflu3\
    --dataset imagenet_256 --datadir ./data/imagenet/train \
    --batch_size 200 --num_epoch 1000 --label_dim 1000 \
    --image_size 256 --f 8 --num_in_channels 4 --num_out_channels 4 \
    --nf 256 --ch_mult 1 2 3 4 --attn_resolution 16 8 4 --num_res_blocks 2 \
    --lr 1e-4 --scale_factor 0.18215 --no_lr_decay \
    --model_type DiT-L/2 --num_classes 1000 --label_dropout 0.1 \
    --save_content --save_content_every 1 \
    --use_grad_checkpointing--num_res_blocks 2 \
    --lr 1e-4 --scale_factor 0.18215 --no_lr_decay \
    --model_type DiT-B/2 --num_classes 1000 --label_dropout

# [train][Flow Matching][ImagenetFull][Dice-4GPUs]
accelerate launch --multi_gpu --num_processes 4 --main_process_port 12452 train_flow_latent.py --exp dec27_imagenetfull_LFM \
    --dataset imagenet_256 --datadir ./data/imagenet/train \
    --batch_size 200 --num_epoch 1000 --label_dim 1000 \
    --image_size 256 --f 8 --num_in_channels 4 --num_out_channels 4 \
    --nf 256 --ch_mult 1 2 3 4 --attn_resolution 16 8 4  0.1 \
    --save_content --save_content_every 100 \
    --use_grad_checkpointing

# [Overfit Exp Only][LFM][Celeb][1GPU]
CUDA_VISIBLE_DEVICES=6 python train_flow_latent.py --exp Overfit_jan28v2_LFM \
    --dataset celeba_256 --datadir ./data/celeba-lmdb \
    --batch_size 8 --num_epoch 5000 \
    --image_size 128 --f 1 --num_in_channels 3 --num_out_channels 3 \
    --nf 256 --ch_mult 1 2 3 4 --attn_resolution 16 8 4 --num_res_blocks 2 \
    --lr 2e-4 --scale_factor 0.18215 --no_lr_decay \
    --model_type DiT-B/2 --num_classes 1 --label_dropout 0.0 \
    --save_content --save_content_every 1 --image_space --overfit_exp

# [train][LFM - Two Levels][Celeb256 Latent][8GPUs]
accelerate launch --multi_gpu --num_processes 8 --main_process_port 12414 dec25_train_edify_image_flow.py --exp Feb7LatentReproduceLFM \
    --dataset celeba_256 --datadir ./data/celeba-lmdb \
    --batch_size 32 --num_epoch 500 \
    --image_size 256 --f 8 --num_in_channels 4 --num_out_channels 4 \
    --ch_mult 1 2 3 4 --attn_resolution 16 8 4 --num_res_blocks 2 \
    --lr 2e-4 --scale_factor 0.18215 --no_lr_decay \
    --model_type DiT-L/2 --num_classes 1 --label_dropout 0.0 \
    --save_content --save_content_every 1 --num_levels 2 --time_seg_small 0.9 --scale_selector 1 --use_lfm

# [train][Edify Image DiT - Two Levels][Celeb256 Latent][8GPUs]
accelerate launch --multi_gpu --num_processes 8 --main_process_port 12414 dec25_train_edify_image_flow.py --exp Feb7LatentRecoverDownProposalEdify \
    --dataset celeba_256 --datadir ./data/celeba-lmdb \
    --batch_size 32 --num_epoch 2000 \
    --image_size 256 --f 8 --num_in_channels 4 --num_out_channels 4 \
    --ch_mult 1 2 3 4 --attn_resolution 16 8 4 --num_res_blocks 2 \
    --lr 2e-4 --scale_factor 0.18215 --no_lr_decay \
    --model_type DiT-L/2 --num_classes 1 --label_dropout 0.0 \
    --save_content --save_content_every 1 --num_levels 2 --time_seg_small 0.9 --scale_selector 1

# [test][Edify Image DiT - Two Levels][Celeb][8GPUs][Note n_sample is important]
python dec28_test_edify_image_flow.py --exp Feb5LatentEdify \
        --dataset celeba_256 --batch_size 64 \
        --image_size 256 --f 8 --num_in_channels 4 --num_out_channels 4 \
        --nf 256 --num_res_blocks 2 --ch_mult 1 2 3 4\
        --master_port 13344 --num_process_per_node 8 \
        --method dopri5 --num_steps 50 --attn_resolution 16 8 4 \
        --model_type DiT-L/2 --num_classes 1 --label_dropout 0. --compute_fid --n_sample 50000 --cfg_scale 1.0 --epoch_id 400 --num_levels 2 --time_seg_small 0.9

# [train][Edify Image DiT - Two Levels][Celeb128x128][8GPUs][w/ EMA]
accelerate launch --multi_gpu --num_processes 8 --main_process_port 12414 dec25_train_edify_image_flow.py --exp Feb7RecoeverDownProposalEdify \
    --dataset celeba_256 --datadir ./data/celeba-lmdb \
    --batch_size 32 --num_epoch 500 \
    --image_size 128 --f 1 --num_in_channels 3 --num_out_channels 3 \
    --ch_mult 1 2 3 4 --attn_resolution 16 8 4 --num_res_blocks 2 \
    --lr 2e-4 --scale_factor 0.18215 --no_lr_decay \
    --model_type DiT-B/2 --num_classes 1 --label_dropout 0.0 \
    --save_content --save_content_every 1 --image_space --num_levels 2 --time_seg_small 0.9 --scale_selector 0 --use_ema --ema_decay 0.9

# [train][Edify Image DiT - Two Levels][Celeb128x128][8GPUs][w/o EMA]
accelerate launch --multi_gpu --num_processes 8 --main_process_port 12414 dec25_train_edify_image_flow.py --exp Feb5fTwoStageSeparationwoEMA \
    --dataset celeba_256 --datadir ./data/celeba-lmdb \
    --batch_size 32 --num_epoch 500 \
    --image_size 128 --f 1 --num_in_channels 3 --num_out_channels 3 \
    --nf 256 --ch_mult 1 2 3 4 --attn_resolution 16 8 4 --num_res_blocks 2 \
    --lr 2e-4 --scale_factor 0.18215 --no_lr_decay \
    --model_type DiT-B/2 --num_classes 1 --label_dropout 0.0 \
    --save_content --save_content_every 1 --image_space --num_levels 2 --time_seg_small 0.9 --scale_selector 1

# [train][Edify Image UNet - Two Levels][Celeb128x128][8GPUs]
accelerate launch --multi_gpu --num_processes 8 --main_process_port 12414 dec25_train_edify_image_flow.py --exp Feb10fEdfiyUNet128 \
    --dataset celeba_256 --datadir ./data/celeba-lmdb \
    --batch_size 32 --num_epoch 500 \
    --image_size 128 --f 1 --num_in_channels 3 --num_out_channels 3 \
    --nf 256 --ch_mult 1 2 3 4 --attn_resolution 16 8 4 --num_res_blocks 2 \
    --lr 2e-5 --scale_factor 0.18215 --no_lr_decay \
    --num_classes 1 --label_dropout 0.0 --use_origin_adm \
    --save_content --save_content_every 1 --image_space --num_levels 2 --time_seg_small 0.9 --scale_selector 0

# [test][Edify Image DiT - Two Levels][Celeb][8GPUs][Note n_sample is important]
python dec28_test_edify_image_flow.py --exp C8_first_only_feb_1 \
        --dataset celeba_256 --batch_size 64 \
        --image_size 128 --f 1 --num_in_channels 3 --num_out_channels 3 \
        --nf 256 --num_res_blocks 2 --ch_mult 1 2 3 4\
        --master_port 13324 --num_process_per_node 8 \
        --method dopri5 --num_steps 50 --attn_resolution 16 8 4 \
        --model_type DiT-B/2 --num_classes 1 --label_dropout 0. --compute_fid --n_sample 500 --image_space --cfg_scale 1.0 --epoch_id 400 --num_levels 2

# [train][Edify Image DiT - Upsampler Only][Celeb128x128][8GPUs]
accelerate launch --multi_gpu --num_processes 8 --main_process_port 12414 feb2_train_upsampler.py --exp C10UpsamplerOnly \
    --dataset celeba_256 --datadir ./data/celeba-lmdb \
    --batch_size 32 --num_epoch 500 \
    --image_size 128 --f 1 --num_in_channels 3 --num_out_channels 3 \
    --nf 256 --ch_mult 1 2 3 4 --attn_resolution 16 8 4 --num_res_blocks 2 \
    --lr 2e-4 --scale_factor 0.18215 --no_lr_decay \
    --model_type DiT-B/2 --num_classes 1 --label_dropout 0.0 \
    --save_content --save_content_every 1 --image_space --num_levels 2

# [test][Edify Image DiT - Upsampler Only][Celeb128x128][8GPUs]
python feb3_test_upsampler.py --exp C10UpsamplerOnly \
    --dataset celeba_256  --batch_size 64 \
    --image_size 128 --f 1 --num_in_channels 3 --num_out_channels 3 \
    --nf 256 --num_res_blocks 2 --ch_mult 1 2 3 4\
    --master_port 13324 --num_process_per_node 8 \
    --method dopri5 --num_steps 50 --attn_resolution 16 8 4 \
    --model_type DiT-B/2 --num_classes 1 --label_dropout 0. --compute_fid --n_sample 50000 --image_space --cfg_scale 1.0 --epoch_id -1 --num_levels 2

# [train][Edify Image DiT][Celeb][8GPUs]
accelerate launch --multi_gpu --num_processes 8 --main_process_port 12414 dec25_train_edify_image_flow.py --exp B20p_jan23_fix_edify_image --run_id knnaw7um \
    --dataset celeba_256 --datadir ./data/celeba-lmdb \
    --batch_size 32 --num_epoch 500 \
    --image_size 256 --f 8 --num_in_channels 4 --num_out_channels 4 \
    --nf 256 --ch_mult 1 2 3 4 --attn_resolution 16 8 4 --num_res_blocks 2 \
    --lr 2e-4 --scale_factor 0.18215 --no_lr_decay \
    --model_type DiT-L/2 --num_classes 1 --label_dropout 0.0 \
    --save_content --save_content_every 1

# [train][Flow Matching DiT][Celeb64x64][8GPUs][Note Zelin Exp]
accelerate launch --multi_gpu --num_processes 8 --main_process_port 12414 train_flow_latent.py --exp C6f_DiT_64_res_use_down \
    --dataset celeba_256 --datadir ./data/celeba-lmdb \
    --batch_size 32 --num_epoch 500 \
    --image_size 64 --f 1 --num_in_channels 3 --num_out_channels 3 \
    --nf 256 --ch_mult 1 2 3 4 --attn_resolution 16 8 4 --num_res_blocks 2 \
    --lr 2e-4 --scale_factor 0.18215 --no_lr_decay \
    --model_type DiT-B/2 --num_classes 1 --label_dropout 0.0 \
    --save_content --save_content_every 1 \
    --use_grad_checkpointing --image_space --zelin_exp

# [train][Flow Matching UNet][Celeb128x128][8GPUs]
accelerate launch --multi_gpu --num_processes 8 --main_process_port 12414 train_flow_latent.py --exp Feb10fLFM_UNet128 \
    --dataset celeba_256 --datadir ./data/celeba-lmdb \
    --batch_size 32 --num_epoch 500 \
    --image_size 128 --f 1 --num_in_channels 3 --num_out_channels 3 \
    --nf 256 --ch_mult 1 2 3 4 --attn_resolution 16 8 4 --num_res_blocks 2 \
    --lr 2e-5 --scale_factor 0.18215 --no_lr_decay \
    --num_classes 1 --label_dropout 0.0 \
    --save_content --save_content_every 2 --image_space --use_origin_adm

# [Overfit Exp Only][train][LFM DiT][Celeb128x128][8GPUs]
accelerate launch --multi_gpu --num_processes 8 --main_process_port 12414 train_flow_latent.py --exp OverFitC6_LFM_UNet \
    --dataset celeba_256 --datadir ./data/celeba-lmdb \
    --batch_size 32 --num_epoch 500 \
    --image_size 128 --f 1 --num_in_channels 3 --num_out_channels 3 \
    --nf 256 --ch_mult 1 2 3 4 --attn_resolution 16 8 4 --num_res_blocks 2 \
    --lr 2e-4 --scale_factor 0.18215 --no_lr_decay \
    --model_type DiT-B/2 --num_classes 1 --label_dropout 0.0 \
    --save_content --save_content_every 1 --image_space --overfit_exp --use_origin_adm

# [Overfit Exp Only][Edify Image DiT - Two Levels][Celeb][1GPU]
accelerate launch --multi_gpu --num_processes 8 --main_process_port 12445 dec25_train_edify_image_flow.py --exp OverFitC7_Edify_UNet \
    --dataset celeba_256 --datadir ./data/celeba-lmdb \
    --batch_size 32 --num_epoch 1500 \
    --image_size 128 --f 1 --num_in_channels 3 --num_out_channels 3 \
    --nf 256 --ch_mult 1 2 3 4 --attn_resolution 16 8 4 --num_res_blocks 2 \
    --lr 2e-4 --scale_factor 0.18215 --no_lr_decay \
    --model_type DiT-B/2 --num_classes 1 --label_dropout 0.0 \
    --save_content --save_content_every 1 --image_space --num_levels 2 --overfit_exp --use_origin_adm  --scale_selector 1

# [test][LFM DiT][Celeb 128][8 GPUs]
MKL_NUM_THREADS=1 python test_flow_latent.py --exp C2BaselineF_jan28_LFM \
        --dataset celeba_256 --batch_size 64 --epoch_id 475 \
        --image_size 128 --f 1 --num_in_channels 3 --num_out_channels 3 --image_space\
        --nf 256 --num_res_blocks 2 \
        --master_port 12421 \
        --method dopri5 --num_steps 0 \
        --model_type DiT-B/2 --num_classes 1 --label_dropout 0. --compute_fid --num_process_per_node 8 --cfg_scale 1.0 --n_sample 50000

# [train][Flow Matching][ImagenetFull][6GPUs], EMA not implemented yet
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 accelerate launch --multi_gpu --num_processes 8 --main_process_port 12452 train_flow_latent.py --exp jan21_imagenet_full_LFM_retrain \
    --dataset imagenet_256 --datadir ./data/imagenet/train \
    --batch_size 160 --num_epoch 1000 --label_dim 1000 \
    --image_size 256 --f 8 --num_in_channels 4 --num_out_channels 4 \
    --nf 256 --ch_mult 1 2 3 4 --attn_resolution 16 8 4 --num_res_blocks 2 \
    --lr 1e-4 --scale_factor 0.18215 --no_lr_decay \
    --model_type DiT-B/2 --num_classes 1000 --label_dropout 0.1 \
    --save_content --save_content_every 10 \
    --use_grad_checkpointing --use_ema

# [test][baseline][imagenet-full][multi-gpu]
python test_flow_latent.py --exp dec27_imagenetfull_LFM \
        --dataset imagenet_256 --batch_size 100 --epoch_id 875 \
        --image_size 256 --f 8 --num_in_channels 4 --num_out_channels 4 \
        --nf 256 --num_res_blocks 2 \
        --master_port 12421 \
        --method dopri5 --num_steps 0 \
        --model_type DiT-B/2 --num_classes 1001 --label_dropout 0. --compute_fid --num_process_per_node 8 --cfg_scale 1.5 --real_img_dir ./pytorch_fid/imagenet_stat.npy

# [train][Flow Matching][Imagenet10][6GPUs]
CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 accelerate launch --multi_gpu --num_processes 6 --main_process_port 12452 train_flow_latent.py --exp dec27_imagenetfull_LFM \
    --dataset imagenet_256 --datadir ./data/imagenet-10/ \
    --batch_size 160 --num_epoch 1000 --label_dim 1000 \
    --image_size 256 --f 8 --num_in_channels 4 --num_out_channels 4 \
    --nf 256 --ch_mult 1 2 3 4 --attn_resolution 16 8 4 --num_res_blocks 2 \
    --lr 1e-4 --scale_factor 0.18215 --no_lr_decay \
    --model_type DiT-B/2 --num_classes 10 --label_dropout 0.1 \
    --save_content --save_content_every 10 \
    --use_grad_checkpointing

# [train][Flow Matching-DiT][cifar10][1GPU]
CUDA_VISIBLE_DEVICES=5 python train_flow_latent.py --exp B12_dec19_baseline_cifar10 \
    --dataset cifar10 --datadir ./data/cifar10/ \
    --batch_size 160 --num_epoch 500 \
    --image_size 256 --f 8 --num_in_channels 3 --num_out_channels 4 --ch_mult 1 2 3 4 --attn_resolution 16 8 4 --num_res_blocks 2 \
    --lr 1e-4 --scale_factor 0.18215 --no_lr_decay \
    --model_type DiT-B/2 --num_classes 10 --label_dropout 0.1 --save_ckpt_every 100 \
    --save_content --save_content_every 10 --image_space

# [test][Flow Matching-DiT][cifar10]
CUDA_VISIBLE_DEVICES=3,4,5,6,7 python test_flow_latent.py --exp B12_dec19_baseline_cifar10 \
        --dataset cifar10 --batch_size 100 --epoch_id -1 \
        --image_size 256 --f 8 --num_in_channels 3 --num_out_channels 4 \
        --nf 256 --num_res_blocks 2 \
        --master_port 12004 --num_process_per_node 5 \
        --method dopri5 --num_steps 0 \
        --model_type DiT-B/2 --num_classes 11 --label_dropout 0. --compute_fid --n_sample 50000 --image_space

# [train][Flow Matching-UNet][cifar10][1GPU]
CUDA_VISIBLE_DEVICES=1 python train_flow_latent.py --exp B17_jan5_FM_UNet_cifar10 \
    --dataset cifar10 --datadir ./data/cifar10/ \
    --batch_size 160 --num_epoch 500 \
    --image_size 256 --f 8 --num_in_channels 3 --num_out_channels 3 --ch_mult 1 2 3 4 --attn_resolution 16 8 4 --num_res_blocks 2 \
    --lr 1e-4 --scale_factor 0.18215 --no_lr_decay \
    --model_type DiT-B/2 --num_classes 10 --label_dropout 0.1 --save_ckpt_every 1000 \
    --save_content --save_content_every 10 --image_space --use_origin_adm

# [test][Flow Matching-UNet][cifar10]
CUDA_VISIBLE_DEVICES=1 python test_flow_latent.py --exp B17_jan5_FM_UNet_cifar10 \
        --dataset cifar10 --batch_size 100 --epoch_id 499 \
        --image_size 256 --f 8 --num_in_channels 3 --num_out_channels 3 \
        --nf 256 --num_res_blocks 2 --ch_mult 1 2 3 4\
        --master_port 12004 --num_process_per_node 1 \
        --method dopri5 --num_steps 0 --attn_resolution 16 8 4\
        --model_type DiT-B/2 --num_classes 10 --label_dropout 0. --compute_fid --n_sample 500 --image_space --use_origin_adm

# [train][Edify-Image-FM-DiT][Cifar10][1GPU]
CUDA_VISIBLE_DEVICES=4 python dec25_train_edify_image_flow.py --exp B19_jan23_fix_edify_image_dit \
    --dataset cifar10 --datadir ./data/cifar10/ \
    --batch_size 160 --num_epoch 500 \
    --image_size 256 --f 8 --num_in_channels 3 --num_out_channels 3 --ch_mult 1 2 3 4 --attn_resolution 16 8 4 --num_res_blocks 2 \
    --lr 1e-4 --scale_factor 0.18215 --no_lr_decay \
    --model_type DiT-B/2 --num_classes 10 --label_dropout 0.1 --save_ckpt_every 100 \
    --save_content --save_content_every 10 --image_space --plot_every 1

# [train][Edify-Image-FM-UNet][Cifar10][1GPU], note model_type is not used
CUDA_VISIBLE_DEVICES=5 python dec25_train_edify_image_flow.py --exp B18ppp_jan22_fix_edify_image \
    --dataset cifar10 --datadir ./data/cifar10/ \
    --batch_size 160 --num_epoch 500 \
    --image_size 256 --f 8 --num_in_channels 3 --num_out_channels 3 --ch_mult 1 2 3 4 --attn_resolution 16 8 4 --num_res_blocks 2 \
    --lr 1e-4 --scale_factor 0.18215 --no_lr_decay \
    --model_type DiT-B/2 --num_classes 10 --label_dropout 0.1 --save_ckpt_every 100 \
    --save_content --save_content_every 10 --image_space --plot_every 1 --use_origin_adm 

# [test][Edify-Image-FM-UNet][cifar10][1GPU], deprecating
CUDA_VISIBLE_DEVICES=1 python dec28_test_edify_image_flow.py --exp B18pp_jan22_fix_edify_image \
        --dataset cifar10 --batch_size 100 \
        --image_size 256 --f 8 --num_in_channels 3 --num_out_channels 3 \
        --nf 256 --num_res_blocks 2 --ch_mult 1 2 3 4\
        --master_port 12124 --num_process_per_node 1 \
        --method dopri5 --num_steps 0 --use_origin_adm --attn_resolution 16 8 4 \
        --model_type DiT-B/2 --num_classes 10 --label_dropout 0. --compute_fid --n_sample 500 --image_space --cfg_scale 1.0 --epoch_id -1

# [test][Edify-Image-FM-UNet][cifar10][MultiGPU]
CUDA_VISIBLE_DEVICES=0,1,2,3,4 python dec28_test_edify_image_flow.py --exp B18pp_jan22_fix_edify_image \
        --dataset cifar10 --batch_size 32 --epoch_id -1 \
        --image_size 256 --f 8 --num_in_channels 3 --num_out_channels 3 \
        --nf 256 --num_res_blocks 2 --n_sample 50000  --ch_mult 1 2 3 4 \
        --master_port 12421 \
        --method dopri5 --num_steps 0 --attn_resolution 16 8 4 \
        --model_type DiT-B/2 --num_classes 10 --label_dropout 0. --compute_fid --num_process_per_node 5 --image_space --cfg_scale 0.0  --use_origin_adm
        
# train ours on Imagenet_256, 6 GPUs todo: check bs and num_epoch here
CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 accelerate launch --multi_gpu --num_processes 6 --main_process_port 12124 dec11_train_laplacian_flow.py --exp dec14_ours_w_procedurelly_training \
    --dataset imagenet_256 --datadir ./data/imagenet-10/ \
    --batch_size 160 --num_epoch 3800 \
    --image_size 256 --f 8 --num_in_channels 4 --num_out_channels 4 \
    --ch_mult 1 2 3 4 --attn_resolution 16 8 4 --num_res_blocks 2 \
    --lr 1e-4 --scale_factor 0.18215 --no_lr_decay \
    --model_type MultiScaleDiT-B/2 --num_classes 10 --label_dropout 0.1 --save_ckpt_every 1000 \
    --save_content --save_content_every 10

# [Train][Ours][ImageNet], 5 GPUs
CUDA_VISIBLE_DEVICES=3,4,5,6,7 accelerate launch --multi_gpu --num_processes 5 --main_process_port 12124 dec11_train_laplacian_flow.py --exp dec23_ours \
    --dataset imagenet_256 --datadir ./data/imagenet/train \
    --batch_size 135 --num_epoch 38000 \
    --image_size 256 --f 8 --num_in_channels 4 --num_out_channels 4 \
    --ch_mult 1 2 3 4 --attn_resolution 16 8 4 --num_res_blocks 2 \
    --lr 1e-4 --scale_factor 0.18215 --no_lr_decay \
    --model_type MultiScaleDiT-B/2 --num_classes 1000 --label_dropout 0.1 --save_ckpt_every 1000 \
    --save_content --save_content_every 30 --loss_0_balance_factor 0.2 --loss_1_balance_factor 0.3 --loss_2_balance_factor 0.5

# [Train][Ours][ImageNet-10], 5 GPUs
CUDA_VISIBLE_DEVICES=3,4,5,6,7 accelerate launch --multi_gpu --num_processes 5 --main_process_port 12124 dec11_train_laplacian_flow.py --exp dec14_ours_w_procedurelly_training \
    --dataset imagenet_256 --datadir ./data/imagenet-10/ \
    --batch_size 135 --num_epoch 38000 \
    --image_size 256 --f 8 --num_in_channels 4 --num_out_channels 4 \
    --ch_mult 1 2 3 4 --attn_resolution 16 8 4 --num_res_blocks 2 \
    --lr 1e-4 --scale_factor 0.18215 --no_lr_decay \
    --model_type MultiScaleDiT-B/2 --num_classes 10 --label_dropout 0.1 --save_ckpt_every 1000 \
    --save_content --save_content_every 30 --loss_0_balance_factor 0.2 --loss_1_balance_factor 0.3 --loss_2_balance_factor 0.5

# [Train][Ours][Cifar-10]
CUDA_VISIBLE_DEVICES=2 python dec11_train_laplacian_flow.py --exp B15_dec25_cifar10 \
    --dataset cifar10 --datadir ./data/cifar10/ \
    --batch_size 160 --num_epoch 500 \
    --image_size 256 --f 8 --num_in_channels 3 --num_out_channels 4 --ch_mult 1 2 3 4 --attn_resolution 16 8 4 --num_res_blocks 2 \
    --lr 1e-4 --scale_factor 0.18215 --no_lr_decay \
    --model_type MultiScaleDiT-B/2 --num_classes 10 --label_dropout 0.1 --save_ckpt_every 1000 \
    --save_content --save_content_every 10 --image_space --plot_every 1 --loss_0_balance_factor 0.2 --loss_1_balance_factor 0.3 --loss_2_balance_factor 0.5

############################################################################################################
# Testing commands summary
############################################################################################################

# [test][Edify-Image-FM-DiT][cifar10]
CUDA_VISIBLE_DEVICES=3 python dec28_test_edify_image_flow.py --exp B16v7_dec27_edify_image_switch_0_1 \
        --dataset cifar10 --batch_size 100 --epoch_id 875 \
        --image_size 256 --f 8 --num_in_channels 3 --num_out_channels 3 \
        --nf 256 --num_res_blocks 2 \
        --master_port 12004 --num_process_per_node 1 \
        --method dopri5 --num_steps 0 \
        --model_type DiT-B/2 --num_classes 11 --label_dropout 0. --compute_fid --n_sample 500 --image_space

# [test][baseline][imagenet-full][single-gpu]
CUDA_VISIBLE_DEVICES=7 python test_flow_latent.py --exp imnet_f8_ditb2 \
        --dataset imagenet_256 --batch_size 100 --epoch_id 875 \
        --image_size 256 --f 8 --num_in_channels 4 --num_out_channels 4 \
        --nf 256 --num_res_blocks 2 \
        --master_port 12005 \
        --method dopri5 --num_steps 0 \
        --model_type DiT-B/2 --num_classes 1001 --label_dropout 0. --compute_fid --num_process_per_node 1 --cfg_scale 1.5 --real_img_dir ./pytorch_fid/imagenet_stat.npy

# test ours on imagenet-10
CUDA_VISIBLE_DEVICES=1 python dec12_test_laplacian_flow.py --exp dec14_ours_w_procedurelly_training \
        --dataset imagenet_256 --batch_size 100 --epoch_id 3800 \
        --image_size 256 --f 8 --num_in_channels 4 --num_out_channels 4 \
        --nf 256 --num_res_blocks 2 \
        --master_port 12001 --num_process_per_node 1 \
        --method dopri5 --num_steps 0 --cfg_scale 0.0 \
        --model_type MultiScaleDiT-B/2 --num_classes 11 --label_dropout 0. --compute_fid --n_sample 500

# [test][ours][cifar10][single-gpu]
CUDA_VISIBLE_DEVICES=2 python dec12_test_laplacian_flow.py --exp B7_dec16_cifar10 \
        --dataset cifar10 --batch_size 100 --epoch_id 3800 \
        --image_size 256 --f 8 --num_in_channels 3 --num_out_channels 4 \
        --nf 256 --num_res_blocks 2 \
        --master_port 12001 --num_process_per_node 1 \
        --method dopri5 --num_steps 0 --cfg_scale 1.5 \
        --model_type MultiScaleDiT-B/2 --num_classes 11 --label_dropout 0. --compute_fid --image_space --real_img_dir ./pytorch_fid/cifar10_train_stat.npy

############################################################################################################
# Old commands (deprecating)
############################################################################################################

CUDA_VISIBLE_DEVICES=7 bash bash_scripts/run_test.sh test_args/imnet_dit.txt
CUDA_VISIBLE_DEVICES=2,3,4,6,7 bash bash_scripts/run_test.sh test_args/celeb256_dit.txt

# LSGM command
CUDA_VISIBLE_DEVICES=1 python evaluate_vae.py --data data/cifar10 --root checkpoints --save checkpoints/eval_vae --eval_mode evaluate \
        --checkpoint checkpoints/vae2/checkpoint.pt --num_process_per_node 1 --fid_dir checkpoints/vae_fid \
        --fid_eval --nll_eval --master_address localhost

# FlexVAR
torchrun --nnodes=1 --nproc_per_node=2 --node_rank=0  eval_c2i.py  --batch_size 4  --cfg 2.5 --top_k 900 \
                                                                    --maxpn 16  --infer_patch_nums $args_infer_patch_nums \
                                                                    --depth 20 --var_ckpt pretrained/FlexVARd20-epo249.pth

python openai_evaluator.py vis/VIRTUAL_imagenet256_labeled.npz vis/eval_c2i/d20_cfg2.5_shape256_9step_maxpn16.npz