CUDA_VISIBLE_DEVICES=0 python train_pyramid_flow.py --exp pyramid_flow_oft \
    --dataset celeba_256 --datadir ../celeba-lmdb \
    --batch_size 8 --num_epoch 1500 \
    --image_size 128 --f 1 --num_in_channels 3 --num_out_channels 3 \
    --nf 256 --ch_mult 1 2 3 4 --attn_resolution 16 8 4 --num_res_blocks 2 \
    --lr 2e-4 --scale_factor 0.18215 --no_lr_decay \
    --model_type DiT-B/2 --num_classes 1 --label_dropout 0.0 \
    --start_times 0 0.5 \
    --save_content --save_content_every 1 --image_space --overfit_exp