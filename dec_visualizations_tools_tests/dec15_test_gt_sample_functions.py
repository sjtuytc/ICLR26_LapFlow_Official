# ---------------------------------------------------------------
# Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
#
# This work is licensed under the NVIDIA Source Code License
# for Denoising Diffusion GAN. To view a copy of this license, see the LICENSE file.
# ---------------------------------------------------------------

import argparse
import os
import wandb
import shutil
from functools import partial
from time import time
import datetime
import numpy as np
import torch
from omegaconf import OmegaConf
from random import randint
import torch.nn.functional as F
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision
from accelerate import Accelerator, DistributedDataParallelKwargs
from accelerate.utils import set_seed
from torchdiffeq import odeint_adjoint as odeint
from diffusers.models import AutoencoderKL
from PIL import Image


# faster training
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
LAPLACIAN_SCALING_FACTOR = 2 # won't change the scaling factor
TIME_SEG_T1 = 0.67
TIME_SEG_T2 = 0.33


def down(x):
    x_height, x_width = x.shape[-2], x.shape[-1]
    return F.interpolate(x, size=(x_height // LAPLACIAN_SCALING_FACTOR, x_width // LAPLACIAN_SCALING_FACTOR), mode='bilinear')


def up(x):
    x_height, x_width = x.shape[-2], x.shape[-1]
    return F.interpolate(x, size=(x_height * LAPLACIAN_SCALING_FACTOR, x_width * LAPLACIAN_SCALING_FACTOR), mode='nearest')


def generate_laplacian_pyramid(max_res_data, disable_residual=False):
    if disable_residual:
        laplacian_data = [down(down(max_res_data)), down(max_res_data), max_res_data]
    else:
        # only support 3 scales for now
        x3 = down(down(max_res_data)) # smallest scale # 2a
        x2 = down(max_res_data) - up(x3) # 2b
        x1 = max_res_data - up(down(max_res_data)) # 2c
        laplacian_data = [x3, x2, x1]
    return laplacian_data # List of tensors, ordered min_res to max_res


def recover_from_laplacian_pyramid(laplacian_data, disable_residual=False):
    if disable_residual:
        return laplacian_data[2]
    else:
        x2 = up(laplacian_data[0]) + laplacian_data[1]
        x3 = up(x2) + laplacian_data[2]
        return x3


def gt_denoiser(x_0_all_scales, x_1_all_scales):
    def model(a, b):
        u_all_scales, idx = [], 0
        for x_0, x_1 in zip(x_0_all_scales, x_1_all_scales):
            if idx == 0:  # smallest scale
                u = (1 - 1e-5) * x_1 - x_0  # eq 4c
            elif idx == 1:
                u = (1 - 1e-5) * x_1 / (1 - TIME_SEG_T2) - x_0  # eq 7
            else:  # largest scale
                assert idx == 2, "only support 3 scales for now"
                u = (1 - 1e-5) * x_1 / (1 - TIME_SEG_T1) - x_0  # eq 11
            idx += 1
            u_all_scales.append(u)
        return u_all_scales
    return model

def sample_from_laplacian_model_gt(x_0_all_scales, x_1_all_scales, args, separated_targets=True):
    options = {"dtype": torch.float64}
    
    if separated_targets:  # this should be consistent with train_laplacian_flow.py sample_from_laplacian_model
        dtype = x_0_all_scales[0].dtype
        denoiser = gt_denoiser(x_0_all_scales[:1], x_1_all_scales[:1])
        t = torch.tensor([0.0, TIME_SEG_T2], dtype=dtype, device="cuda")
        noise_stage_0 = tuple([x_0_all_scales[0]])
        denoised_stage_0 = odeint(denoiser, noise_stage_0, t, method=args.method,
            atol=args.atol, rtol=args.rtol, adjoint_method=args.method, adjoint_atol=args.atol,
            adjoint_rtol=args.rtol, options=options, adjoint_params=())
        denoised_stage_0 = [x[-1] for x in denoised_stage_0]
        assert len(denoised_stage_0) == 1, "stage 0 only takes 1 scale"
        t = torch.tensor([TIME_SEG_T2, TIME_SEG_T1], dtype=dtype, device="cuda")
        noise_stage_1 = tuple([denoised_stage_0[0], x_0_all_scales[1] * (1 - TIME_SEG_T2)])  # use the denoised result from stage 0
        denoiser = gt_denoiser(x_0_all_scales[:2], x_1_all_scales[:2])
        denoised_stage_1 = odeint(denoiser, noise_stage_1, t, method=args.method,
            atol=args.atol, rtol=args.rtol, adjoint_method=args.method, adjoint_atol=args.atol,
            adjoint_rtol=args.rtol, options=options, adjoint_params=())
        denoised_stage_1 = [x[-1] for x in denoised_stage_1]
        assert len(denoised_stage_1) == 2, "stage 1 takes 2 scales"
        t = torch.tensor([TIME_SEG_T1, 1.0], dtype=dtype, device="cuda")
        denoiser = gt_denoiser(x_0_all_scales[:3], x_1_all_scales[:3])
        noise_stage_2 = tuple([denoised_stage_1[0], denoised_stage_1[1], x_0_all_scales[2] * (1 - TIME_SEG_T1)])  # use the denoised result from stage 1
        denoised_stage_2 = odeint(denoiser, noise_stage_2, t, method=args.method,
            atol=args.atol, rtol=args.rtol, adjoint_method=args.method, adjoint_atol=args.atol,
            adjoint_rtol=args.rtol, options=options, adjoint_params=())
        denoised_stage_2 = [x[-1] for x in denoised_stage_2]
        assert len(denoised_stage_2) == 3, "stage 2 takes 3 scales"
        fake_image = recover_from_laplacian_pyramid(denoised_stage_2)       

    return fake_image


        
def add_pyramid_noise(x_0_all_scales, x_1_all_scales, t, procedually_training=True, separated_targets=True, phase_selector=None):
    # 0 is real noise, 1 is real data
    # add noise to the pure data, and get noised latent (model input) and training targets
    z_t_all_scales, u_all_scales = [], []
    if procedually_training:
        assert phase_selector is not None, "phase_selector must be provided"
        x_0_all_scales, x_1_all_scales = x_0_all_scales[:phase_selector+1], x_1_all_scales[:phase_selector+1]
    if separated_targets:
        idx = 0
        for x_0, x_1 in zip(x_0_all_scales, x_1_all_scales):
            if idx == 0:  # smallest scale
                z_t = (1e-5 + (1 - 1e-5) * t) * x_1  + (1 - t) * x_0   # eq 4a 
                u = (1 - 1e-5) * x_1 - x_0  # eq 4c
            elif idx == 1:
                z_t = (1e-5 + (1 - 1e-5) * t - TIME_SEG_T2) * x_1 / (1 - TIME_SEG_T2) + (1 - t) * x_0  # eq 6
                u = (1 - 1e-5) * x_1 / (1 - TIME_SEG_T2) - x_0  # eq 7
            else:  # largest scale
                assert idx == 2, "only support 3 scales for now"
                z_t = (1e-5 + (1 - 1e-5) * t - TIME_SEG_T1) * x_1 / (1 - TIME_SEG_T1) + (1 - t) * x_0 # eq 10
                u = (1 - 1e-5) * x_1 / (1 - TIME_SEG_T1) - x_0  # eq 11
            idx += 1
            z_t_all_scales.append(z_t)
            u_all_scales.append(u)
    else:
        for x_0, x_1 in zip(x_0_all_scales, x_1_all_scales):
            z_t = (1 - t) * x_0 + (1e-5 + (1 - 1e-5) * t) * x_1
            u = (1 - 1e-5) * x_1 - x_0
            z_t_all_scales.append(z_t)
            u_all_scales.append(u)
    return z_t_all_scales, u_all_scales


def center_crop_arr(pil_image, image_size):
    """
    Center cropping implementation from ADM.
    https://github.com/openai/guided-diffusion/blob/8fb3ad9197f16bbc40620447b2742e13458d2831/guided_diffusion/image_datasets.py#L126
    """
    while min(*pil_image.size) >= 2 * image_size:
        pil_image = pil_image.resize(tuple(x // 2 for x in pil_image.size), resample=Image.BOX)

    scale = image_size / min(*pil_image.size)
    pil_image = pil_image.resize(tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC)

    arr = np.array(pil_image)
    crop_y = (arr.shape[0] - image_size) // 2
    crop_x = (arr.shape[1] - image_size) // 2
    return Image.fromarray(arr[crop_y : crop_y + image_size, crop_x : crop_x + image_size])



if __name__ == "__main__":
    parser = argparse.ArgumentParser("flow-matching parameters")
    parser.add_argument("--atol", type=float, default=1e-5, help="absolute tolerance error")
    parser.add_argument("--rtol", type=float, default=1e-5, help="absolute tolerance error")
    parser.add_argument(
        "--method",
        type=str,
        default="dopri5",
        help="solver_method",
        choices=[
            "dopri5",
            "dopri8",
            "adaptive_heun",
            "bosh3",
            "euler",
            "midpoint",
            "rk4",
            "heun",
            "multistep",
            "stochastic",
            "dpm",
        ],
    )
    args = parser.parse_args()
    device = "cuda"
    dtype = torch.float32
    scale_factor = 0.18215
    image_path = "./input_image_ILSVRC2012_val_00000906.jpg"
    image = Image.open(image_path)
    image = image.resize((256, 256))
    image.save("./resized_input_image.png")
    print("Resized image saved to ./resized_input_image.png")
    initial_image_loaded = Image.open("./resized_input_image.png")
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
    image_tensor = transform(image).unsqueeze(0).to(device=device, dtype=dtype)
    to_range_0_1 = lambda x: (x + 1.0) / 2.0
    first_stage_model = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse").to(device=device, dtype=dtype)
    first_stage_model = first_stage_model.eval()
    first_stage_model.train = False
    for param in first_stage_model.parameters():
        param.requires_grad = False

    def decode_and_return_img(latent, clap_to_0_1=True):
        res_image = first_stage_model.decode(latent / scale_factor).sample
        if clap_to_0_1:
            res_image = torch.clamp(to_range_0_1(res_image), 0, 1)
        return res_image
    
    def l2(x, y):
        assert x.max() < 5.1 and y.max() < 5.1, "Input images must be in the range [-1, 1]."
        assert x.min() < 0 and y.min() < 0, "Input images must be in the range [-1, 1]."
        x, y = torch.clamp(to_range_0_1(x), 0, 1), torch.clamp(to_range_0_1(y), 0, 1)  # transfer into 0, 1
        diff_matrix = x.to(device) - y.to(device)
        norm = torch.linalg.vector_norm(diff_matrix, ord=2)
        norm_per_pixel = norm / diff_matrix.numel()
        return norm, norm_per_pixel

    x_1 = first_stage_model.encode(image_tensor).latent_dist.sample().mul_(scale_factor)
    direct_decode_original_image = decode_and_return_img(x_1, clap_to_0_1=False)
    direct_compare_l2_norm, direct_compare_l2_norm_per_pixel = l2(image_tensor, direct_decode_original_image)
    print(f"L2 norm caused by VAE encoding and decoding: {direct_compare_l2_norm.item()}; per pixel: {direct_compare_l2_norm_per_pixel.item()}.")
    x_0 = torch.rand_like(x_1).to(device=device, dtype=dtype)
    x_0_all_scales, x_1_all_scales = generate_laplacian_pyramid(x_0), generate_laplacian_pyramid(x_1)
    res_image = sample_from_laplacian_model_gt(x_0_all_scales, x_1_all_scales, args, True)
    res_image = decode_and_return_img(res_image, clap_to_0_1=True)
    torchvision.utils.save_image(res_image, "./reconstructed_image.png")
    reconstructed_image = Image.open("./reconstructed_image.png")
    recon_norm, recon_norm_per_pixel = l2(transform(reconstructed_image), transform(initial_image_loaded))
    print(f"L2 norm of [original - reconstructed] in original image space: {recon_norm.item()}; per pixel: {recon_norm_per_pixel.item()}.")
    reconstructed_image_tensor = transform(reconstructed_image).unsqueeze(0).to(device=device, dtype=dtype)
    reconstructed_latent = first_stage_model.encode(reconstructed_image_tensor).latent_dist.sample().mul_(scale_factor)
    recon_norm_latent, recon_norm_latent_per_pixel = l2(x_1, reconstructed_latent)
    print(f"L2 norm of [original - reconstructed] in latent space: {recon_norm_latent.item()}; per pixel: {recon_norm_latent_per_pixel.item()}.")
    print("Done")
