# ---------------------------------------------------------------
# Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
#
# This work is licensed under the NVIDIA Source Code License
# for Denoising Diffusion GAN. To view a copy of this license, see the LICENSE file.
# ---------------------------------------------------------------

import argparse
import math
import os

import numpy as np
import torch
import torch.distributed as dist
import torchvision
from ddp_utils import init_processes
from models import create_network as single_scale_create_network
from pytorch_fid.fid_score import calculate_fid_given_paths
from sampler.karras_sample import karras_sample
from sampler.random_util import get_generator
from torch import nn
from torch.multiprocessing import Process
from tqdm import tqdm
from sampler.edify_image_sample import *
from PIL import Image
import lmdb
import torchvision.transforms as transforms
import io
from datasets_prep.lmdb_datasets import LMDBDataset


ADAPTIVE_SOLVER = ["dopri5", "dopri8", "adaptive_heun", "bosh3"]
FIXER_SOLVER = ["euler", "rk4", "midpoint", "stochastic"]


class NFECount(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.register_buffer("nfe", torch.tensor(0.0))

    def __call__(self, t, x, *args, **kwargs):
        self.nfe += 1.0
        return self.model(t, x, *args, **kwargs)


def sample_from_model_with_fixed_step_solver(model, x, model_kwargs, generator, args):
    sample = karras_sample(
        model,
        x,
        steps=args.num_steps,
        model_kwargs=model_kwargs,
        device=x.device,
        clip_denoised=False,
        sigma_min=1e-5,
        sigma_max=1.0,
        s_tmin=0.0,
        s_tmax=1.0,
        s_churn=0.0,
        sampler=args.method,
        rho=1.0,
        ts=range(0, args.num_steps, 15),
        generator=generator,
    )
    return sample


def zelin_test_two_level(rank, gpu, args):
    from diffusers.models import AutoencoderKL


    # torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_grad_enabled(False)

    seed = args.seed + rank
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda:{}".format(gpu))

    if args.dataset == "cifar10":
        real_img_dir = "pytorch_fid/cifar10_train_stat.npy"
    elif args.dataset == "celeba_256":
        if args.image_size == 256:
            real_img_dir = "pytorch_fid/celebahq_stat.npy"
        else:
            assert args.image_size == 128, "Only support 128x128 CelebA"
            data_dir = "data/celeba-lmdb"
            real_img_dir = "data/celeba_128"
            if not os.path.exists(real_img_dir):
                os.makedirs(real_img_dir, exist_ok=True)
                train_transform = transforms.Compose(
                    [
                        transforms.Resize(args.image_size),
                    ]
                )
                dataset = LMDBDataset(root=data_dir, name="celeba", train=True, transform=train_transform)
                for idx, one_d in enumerate(dataset):
                    if idx >= len(dataset):
                        break
                    img = one_d[0]
                    img.save(os.path.join(real_img_dir, f"{idx}.jpg"))
    elif args.dataset == "lsun_church":
        real_img_dir = "pytorch_fid/lsun_church_stat.npy"
    elif args.dataset == "ffhq_256":
        real_img_dir = "pytorch_fid/ffhq_stat.npy"
    elif args.dataset == "lsun_bedroom":
        real_img_dir = "pytorch_fid/lsun_bedroom_stat.npy"
    elif args.dataset in ["latent_imagenet_256", "imagenet_256"]:
        real_img_dir = "pytorch_fid/imagenet_stat.npy"
    else:
        real_img_dir = args.real_img_dir

    to_range_0_1 = lambda x: (x + 1.0) / 2.0
    first_stage_model = AutoencoderKL.from_pretrained(args.pretrained_autoencoder_ckpt).to(device)
    parent_dir = "./saved_info/latent_flow/{}".format(args.dataset)
    dtype = torch.float32

    # load smallest model (content model)
    model_scale_1_exp_path = os.path.join(parent_dir, args.exp + f"_scale_1")
    model_scale_1 = os.path.join(model_scale_1_exp_path, f"content.pth")
    model_scale_1_ckpt = torch.load(model_scale_1, map_location=device)[f'model_dict']
    for key in list(model_scale_1_ckpt.keys()):
        if key.startswith("module."):
            model_scale_1_ckpt[key[7:]] = model_scale_1_ckpt.pop(key)
    args.image_size = args.image_size // 2
    model_scale_1 = single_scale_create_network(args).to(device)
    model_scale_1.load_state_dict(model_scale_1_ckpt, strict=True)
    model_scale_1.eval()
    for param in model_scale_1.parameters():
        param.requires_grad = False
    args.image_size = args.image_size * 2
    # load model scale 0
    model_scale_0 = single_scale_create_network(args).to(device, dtype=dtype)
    model_scale_0_exp_path = os.path.join(parent_dir, args.exp + f"_scale_0")
    if args.epoch_id < 0:
        print("Loading content model...")
        model_scale_0_ckpt = torch.load(
           os.path.join(model_scale_0_exp_path, f"content.pth"),
            map_location=device,
        )['model_dict']
    else:
        model_path = os.path.join(model_scale_0_exp_path, f"model_{args.epoch_id}.pth")
        print("Loading model from", model_path)
        model_scale_0_ckpt = torch.load(
            model_path,
            map_location=device,
        )['model_dict']   # use this to load pretrained official released ckpt
    print("Finish loading model")
    # loading weights from ddp in single gpu             
    for key in list(model_scale_0_ckpt.keys()):
        if key.startswith("module."):
            model_scale_0_ckpt[key[7:]] = model_scale_0_ckpt.pop(key)
    model_scale_0.load_state_dict(model_scale_0_ckpt, strict=True)
    model_scale_0.eval()
    for param in model_scale_0.parameters():
        param.requires_grad = False

    iters_needed = args.n_sample // args.batch_size
    save_dir = "./generated_samples/{}/exp{}_ep{}_m{}".format(args.dataset, args.exp, args.epoch_id, args.method)
    
    if args.method in FIXER_SOLVER:
        save_dir += "_s{}".format(args.num_steps)

    if rank == 0 and not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # seed generator 
    # seed should be aligned with rank
    # as the same seed can cause identical generation on other gpus
    generator = get_generator(args.generator, args.n_sample, seed)

    def run_sampling(num_samples, generator, cls_index=None):
        x = generator.randn(num_samples, args.num_in_channels, args.image_size // args.f, args.image_size // args.f).to(device)
        if args.num_classes in [None, 1]:
            model_kwargs = {}
        else:
            if cls_index is None:
                y = generator.randint(0, args.num_classes, (num_samples,), device=device)
            else:
                y = torch.ones(num_samples, device=device, dtype=torch.long) * cls_index
                y = y.long()

            # Setup classifier-free guidance:
            if args.cfg_scale > 1.0:
                x = torch.cat([x, x], 0)
                y_null = (
                    torch.tensor([args.num_classes - 1] * num_samples, device=device)
                    if "DiT" in args.model_type
                    else torch.zeros_like(y)
                )
                y = torch.cat([y, y_null], 0)
                model_kwargs = dict(y=y, cfg_scale=args.cfg_scale)
            else:
                model_kwargs = dict(y=y)

        sample_models = [model_scale_0, model_scale_1]
        if not args.use_karras_samplers:
            fake_sample = edify_image_sample_from_model(sample_models, 0, x, model_kwargs, args, use_lfm=False, largest_only=True)
        else:
            raise NotImplementedError("Not implemented")

        if args.cfg_scale > 1.0:
            fake_sample, _ = fake_sample.chunk(2, dim=0)  # Remove null class samples

        if args.image_space:
            fake_image = fake_sample
        else:
            fake_image = first_stage_model.decode(fake_sample / args.scale_factor).sample
        return fake_image

    if args.compute_fid:
        print("Compute fid")
        # Figure out how many samples we need to generate on each GPU and how many iterations we need to run:
        n = args.batch_size
        global_batch_size = n * args.world_size
        total_samples = int(math.ceil(args.n_sample / global_batch_size) * global_batch_size)
        if rank == 0:
            print(f"Total number of images that will be sampled: {total_samples}")
        assert total_samples % args.world_size == 0, "total_samples must be divisible by world_size"
        samples_needed_this_gpu = int(total_samples // args.world_size)
        iters_needed = int(samples_needed_this_gpu // n)
        pbar = range(iters_needed)
        pbar = tqdm(pbar) if rank == 0 else pbar
        total = 0

        for i in pbar:
            with torch.no_grad():
                if not os.path.exists("{}/{}.jpg".format(save_dir, rank + total)):
                    fake_image = run_sampling(args.batch_size, generator)
                    fake_image = torch.clamp(to_range_0_1(fake_image), 0, 1)
                    for j, x in enumerate(fake_image):
                        index = j * args.world_size + rank + total
                        torchvision.utils.save_image(x, "{}/{}.jpg".format(save_dir, index))
                if rank == 0:
                    print("generating batch ", i)
                total += global_batch_size

        # make sure all processes have finished
        dist.barrier()
        if rank == 0:
            paths = [save_dir, real_img_dir]
            kwargs = {"batch_size": 200, "device": device, "dims": 2048}
            print("Calculating FID ...")
            fid = calculate_fid_given_paths(paths=paths, **kwargs)
            print("FID = {}".format(fid))
            if args.output_log:
                with open(args.output_log, "a") as f:
                    f.write("Epoch = {}, FID = {}\n".format(args.epoch_id, fid))
        dist.barrier()
        if dist.is_initialized():
            dist.destroy_process_group()
    else:
        print("Inference")
        with torch.no_grad():
            fake_image = run_sampling(args.batch_size, generator)
        fake_image = torch.clamp(to_range_0_1(fake_image), 0, 1)
        if not args.use_karras_samplers:
            save_path = "./samples_{}_{}_{}_{}".format(args.dataset, args.method, args.atol, args.rtol)
        else:
            save_path = "./samples_{}_{}_{}".format(args.dataset, args.method, args.num_steps)
        if args.num_classes is not None and args.num_classes > 1:
            save_path += "_cfg{}".format(args.cfg_scale)
        save_path += ".jpg"

        torchvision.utils.save_image(fake_image, save_path, padding=0, nrow=8)
        print("Samples are save at '{}".format(save_path))
    if dist.is_initialized():
        dist.destroy_process_group()


# def sample_and_test(rank, gpu, args):
#     from diffusers.models import AutoencoderKL

#     # torch.backends.cuda.matmul.allow_tf32 = True
#     torch.set_grad_enabled(False)

#     seed = args.seed + rank
#     torch.manual_seed(seed)
#     torch.cuda.manual_seed(seed)
#     torch.cuda.manual_seed_all(seed)

#     device = torch.device("cuda:{}".format(gpu))

#     if args.dataset == "cifar10":
#         real_img_dir = "pytorch_fid/cifar10_train_stat.npy"
#     elif args.dataset == "celeba_256":
#         real_img_dir = "pytorch_fid/celebahq_stat.npy"
#     elif args.dataset == "lsun_church":
#         real_img_dir = "pytorch_fid/lsun_church_stat.npy"
#     elif args.dataset == "ffhq_256":
#         real_img_dir = "pytorch_fid/ffhq_stat.npy"
#     elif args.dataset == "lsun_bedroom":
#         real_img_dir = "pytorch_fid/lsun_bedroom_stat.npy"
#     elif args.dataset in ["latent_imagenet_256", "imagenet_256"]:
#         real_img_dir = "pytorch_fid/imagenet_stat.npy"
#     else:
#         real_img_dir = args.real_img_dir

#     to_range_0_1 = lambda x: (x + 1.0) / 2.0

#     model = multi_scale_create_network(args).to(device)
#     first_stage_model = AutoencoderKL.from_pretrained(args.pretrained_autoencoder_ckpt).to(device)

#     # load content model
#     if args.epoch_id < 0:
#         print("Loading content model...")
#         ckpt = torch.load(
#             "./saved_info/latent_flow/{}/{}/content.pth".format(args.dataset, args.exp),
#             map_location=device,
#         )['model_dict']
#     else:
#         model_path = "./saved_info/latent_flow/{}/{}/model_{}.pth".format(args.dataset, args.exp, args.epoch_id)
#         print("Loading model from", model_path)
#         ckpt = torch.load(
#             model_path,
#             map_location=device,
#         )   # use this to load pretrained official released ckpt

#     print("Finish loading model")
#     # loading weights from ddp in single gpu             
#     for key in list(ckpt.keys()):
#         if key.startswith("module."):
#             ckpt[key[7:]] = ckpt.pop(key)
#     model.load_state_dict(ckpt, strict=True)
#     model.eval()

#     del ckpt

#     iters_needed = args.n_sample // args.batch_size
#     save_dir = "./generated_samples/{}/exp{}_ep{}_m{}".format(args.dataset, args.exp, args.epoch_id, args.method)
    
#     if args.method in FIXER_SOLVER:
#         save_dir += "_s{}".format(args.num_steps)

#     if rank == 0 and not os.path.exists(save_dir):
#         os.makedirs(save_dir)

#     # seed generator 
#     # seed should be aligned with rank
#     # as the same seed can cause identical generation on other gpus
#     generator = get_generator(args.generator, args.n_sample, seed)

#     def run_sampling(num_samples, generator, cls_index=None):
#         x = generator.randn(num_samples, args.num_in_channels, args.image_size // args.f, args.image_size // args.f).to(device)
#         if args.num_classes in [None, 1]:
#             model_kwargs = {}
#         else:
#             if cls_index is None:
#                 y = generator.randint(0, args.num_classes, (num_samples,), device=device)
#             else:
#                 y = torch.ones(num_samples, device=device, dtype=torch.long) * cls_index
#                 y = y.long()

#             # Setup classifier-free guidance:
#             if args.cfg_scale > 1.0:
#                 x = torch.cat([x, x], 0)
#                 y_null = (
#                     torch.tensor([args.num_classes - 1] * num_samples, device=device)
#                     if "DiT" in args.model_type
#                     else torch.zeros_like(y)
#                 )
#                 y = torch.cat([y, y_null], 0)
#                 model_kwargs = dict(y=y, cfg_scale=args.cfg_scale)
#             else:
#                 model_kwargs = dict(y=y)

#         if not args.use_karras_samplers:
#             fake_sample = edify_image_sample_from_model(model, x, model_kwargs, args, largest_only=True)
#         else:
#             fake_sample = sample_from_model_with_fixed_step_solve(model, x, model_kwargs, generator, args)

#         if args.cfg_scale > 1.0:
#             fake_sample, _ = fake_sample.chunk(2, dim=0)  # Remove null class samples

#         if args.image_space:
#             fake_image = fake_sample
#         else:
#             fake_image = first_stage_model.decode(fake_sample / args.scale_factor).sample
#         return fake_image

#     if args.compute_nfe:
#         print("Compute nfe")
#         average_nfe = 0.0
#         num_trials = 300
#         for i in tqdm(range(num_trials)):
#             x_0 = generator.randn(1, 4, args.image_size // 8, args.image_size // 8).to(device)
#             if args.num_classes in [None, 1]:
#                 model_kwargs = {}
#             else:
#                 y = generator.randint(0, args.num_classes, (1,), device=device)
#                 # Setup classifier-free guidance:
#                 if args.cfg_scale > 1.0:
#                     x_0 = torch.cat([x_0, x_0], 0)
#                     y_null = (
#                         torch.tensor([args.num_classes] * 1, device=device)
#                         if "DiT" in args.model_type
#                         else torch.zeros_like(y)
#                     )
#                     y = torch.cat([y, y_null], 0)
#                     model_kwargs = dict(y=y, cfg_scale=args.cfg_scale)
#                 else:
#                     model_kwargs = dict(y=y)
#             _, nfe = sample_from_model(model, x_0, model_kwargs, args)
#             average_nfe += nfe / num_trials
#         print(f"Average NFE over {num_trials} trials: {int(average_nfe)}")
#         exit(0)

#     if args.measure_time:
#         print("Measure time")
#         x = generator.randn(1, 4, args.image_size // 8, args.image_size // 8).to(device)
#         # INIT LOGGERS
#         starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
#         repetitions = 300
#         timings = np.zeros((repetitions, 1))
#         # GPU-WARM-UP
#         for _ in range(10):
#             _ = model(torch.tensor(1.0, device=device), x)
#         # MEASURE PERFORMANCE
#         with torch.no_grad():
#             for rep in tqdm(range(repetitions)):
#                 starter.record()
#                 _ = run_sampling(1, generator)
#                 ender.record()
#                 # WAIT FOR GPU SYNC
#                 torch.cuda.synchronize()
#                 curr_time = starter.elapsed_time(ender)
#                 timings[rep] = curr_time
#         mean_syn = np.sum(timings) / repetitions
#         std_syn = np.std(timings)
#         print("Inference time: {:.2f}+/-{:.2f}ms".format(mean_syn, std_syn))
#         exit(0)

#     if args.compute_fid:
#         print("Compute fid")
#         # Figure out how many samples we need to generate on each GPU and how many iterations we need to run:
#         n = args.batch_size
#         global_batch_size = n * args.world_size
#         total_samples = int(math.ceil(args.n_sample / global_batch_size) * global_batch_size)
#         if rank == 0:
#             print(f"Total number of images that will be sampled: {total_samples}")
#         assert total_samples % args.world_size == 0, "total_samples must be divisible by world_size"
#         samples_needed_this_gpu = int(total_samples // args.world_size)
#         iters_needed = int(samples_needed_this_gpu // n)
#         pbar = range(iters_needed)
#         pbar = tqdm(pbar) if rank == 0 else pbar
#         total = 0

#         for i in pbar:
#             with torch.no_grad():
#                 fake_image = run_sampling(args.batch_size, generator)
#                 fake_image = torch.clamp(to_range_0_1(fake_image), 0, 1)
#                 for j, x in enumerate(fake_image):
#                     index = j * args.world_size + rank + total
#                     torchvision.utils.save_image(x, "{}/{}.jpg".format(save_dir, index))
#                 if rank == 0:
#                     print("generating batch ", i)
#                 total += global_batch_size

#         # make sure all processes have finished
#         dist.barrier()
#         if rank == 0:
#             paths = [save_dir, real_img_dir]
#             kwargs = {"batch_size": 200, "device": device, "dims": 2048}
#             print("Calculating FID ...")
#             fid = calculate_fid_given_paths(paths=paths, **kwargs)
#             print("FID = {}".format(fid))
#             if args.output_log:
#                 with open(args.output_log, "a") as f:
#                     f.write("Epoch = {}, FID = {}\n".format(args.epoch_id, fid))
#         dist.barrier()
#         if dist.is_initialized():
#             dist.destroy_process_group()
#     else:
#         print("Inference")
#         with torch.no_grad():
#             fake_image = run_sampling(args.batch_size, generator)
#         fake_image = torch.clamp(to_range_0_1(fake_image), 0, 1)
#         if not args.use_karras_samplers:
#             save_path = "./samples_{}_{}_{}_{}".format(args.dataset, args.method, args.atol, args.rtol)
#         else:
#             save_path = "./samples_{}_{}_{}".format(args.dataset, args.method, args.num_steps)
#         if args.num_classes is not None and args.num_classes > 1:
#             save_path += "_cfg{}".format(args.cfg_scale)
#         save_path += ".jpg"

#         torchvision.utils.save_image(fake_image, save_path, padding=0, nrow=8)
#         print("Samples are save at '{}".format(save_path))
#     if dist.is_initialized():
#         dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser("flow-matching parameters")
    parser.add_argument(
        "--generator",
        type=str,
        default="determ",
        help="type of seed generator",
        choices=["dummy", "determ", "determ-indiv"],
    )
    parser.add_argument("--seed", type=int, default=42, help="seed used for initialization")
    parser.add_argument("--compute_fid", action="store_true", default=False, help="whether or not compute FID")
    parser.add_argument("--compute_nfe", action="store_true", default=False, help="whether or not compute NFE")
    parser.add_argument("--measure_time", action="store_true", default=False, help="wheter or not measure time")
    parser.add_argument("--epoch_id", type=int, default=1000)
    parser.add_argument("--n_sample", type=int, default=50000, help="number of sampled images")

    parser.add_argument(
        "--model_type",
        type=str,
        default="adm",
        help="model_type",
        choices=["adm", "ncsn++", "ddpm++", "DiT-B/2", "DiT-L/2", "DiT-XL/2"],
    )
    parser.add_argument("--image_size", type=int, default=32, help="size of image")
    parser.add_argument("--f", type=int, default=8, help="downsample rate of input image by the autoencoder")
    parser.add_argument("--scale_factor", type=float, default=0.18215, help="size of image")
    parser.add_argument("--num_in_channels", type=int, default=3, help="in channel image")
    parser.add_argument("--num_out_channels", type=int, default=3, help="in channel image")
    parser.add_argument("--nf", type=int, default=256, help="channel of image")
    parser.add_argument("--centered", action="store_false", default=True, help="-1,1 scale")
    parser.add_argument("--resamp_with_conv", type=bool, default=True)
    parser.add_argument("--num_res_blocks", type=int, default=2, help="number of resnet blocks per scale")
    parser.add_argument("--num_heads", type=int, default=4, help="number of head")
    parser.add_argument("--num_head_upsample", type=int, default=-1, help="number of head upsample")
    parser.add_argument("--num_head_channels", type=int, default=-1, help="number of head channels")
    parser.add_argument(
        "--attn_resolutions", nargs="+", type=int, default=(16,), help="resolution of applying attention"
    )
    parser.add_argument("--ch_mult", nargs="+", type=int, default=(1, 2, 2, 2), help="channel mult")
    parser.add_argument("--label_dim", type=int, default=0, help="label dimension, 0 if unconditional")
    parser.add_argument("--augment_dim", type=int, default=0, help="dimension of augmented label, 0 if not used")
    parser.add_argument("--dropout", type=float, default=0.0, help="drop-out rate")
    parser.add_argument("--num_classes", type=int, default=None, help="num classes")
    parser.add_argument(
        "--label_dropout",
        type=float,
        default=0.0,
        help="Dropout probability of class labels for classifier-free guidance",
    )
    parser.add_argument("--cfg_scale", type=float, default=1.0, help="Scale for classifier-free guidance")

    # Original ADM
    parser.add_argument("--layout", action="store_true")
    parser.add_argument("--use_origin_adm", action="store_true")
    parser.add_argument("--use_scale_shift_norm", type=bool, default=True)
    parser.add_argument("--resblock_updown", type=bool, default=False)
    parser.add_argument("--use_new_attention_order", type=bool, default=False)

    parser.add_argument("--pretrained_autoencoder_ckpt", type=str, default="stabilityai/sd-vae-ft-mse")
    parser.add_argument("--output_log", type=str, default="")

    #######################################
    parser.add_argument("--exp", default="experiment_cifar_default", help="name of experiment")
    parser.add_argument("--real_img_dir", help="directory to real images for FID computation")
    parser.add_argument("--dataset", help="name of dataset")
    parser.add_argument("--num_steps", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=200, help="sample generating batch size")

    # sampling argument
    parser.add_argument("--use_karras_samplers", action="store_true", default=False)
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
    parser.add_argument("--step_size", type=float, default=0.01, help="step_size")
    parser.add_argument("--perturb", action="store_true", default=False)
    parser.add_argument("--image_space", action="store_true", default=False)

    # ddp
    parser.add_argument("--num_proc_node", type=int, default=1, help="The number of nodes in multi node env.")
    parser.add_argument("--num_process_per_node", type=int, default=1, help="number of gpus")
    parser.add_argument("--node_rank", type=int, default=0, help="The index of node.")
    parser.add_argument("--local_rank", type=int, default=0, help="rank of process in the node")
    parser.add_argument("--master_address", type=str, default="127.0.0.1", help="address for master")
    parser.add_argument("--master_port", type=str, default="6000", help="port for master")
    parser.add_argument("--num_levels", type=int, default=3, help="in channel image")
    parser.add_argument("--time_seg_small", type=float, default=0.9, help="two level segments")

    args = parser.parse_args()
    args.world_size = args.num_proc_node * args.num_process_per_node
    size = args.num_process_per_node

    if size > 1 and args.compute_fid:
        processes = []
        for rank in range(size):
            args.local_rank = rank
            global_rank = rank + args.node_rank * args.num_process_per_node
            global_size = args.num_proc_node * args.num_process_per_node
            args.global_rank = global_rank
            print("Node rank %d, local proc %d, global proc %d" % (args.node_rank, rank, global_rank))
            p = Process(target=init_processes, args=(global_rank, global_size, zelin_test_two_level, args))
            p.start()
            processes.append(p)

        for p in processes:
            p.join()
    else:
        print("starting in debug mode")

        init_processes(0, size, zelin_test_two_level, args)
