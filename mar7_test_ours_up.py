# ---------------------------------------------------------------
# Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
#
# This work is licensed under the NVIDIA Source Code License
# for Denoising Diffusion GAN. To view a copy of this license, see the LICENSE file.
# ---------------------------------------------------------------
#### This script is used for diagnosing only.


import argparse
import math
import os
import random
import numpy as np
import torch
import torch.distributed as dist
import torchvision
from ddp_utils import init_processes
from models import create_network as single_scale_create_network
from models.MultiScaleDiT import create_network as multi_scale_create_network
from pytorch_fid.fid_score import calculate_fid_given_paths
from sampler.karras_sample import karras_sample
from sampler.random_util import get_generator
from torch import nn
from torch.multiprocessing import Process
from tqdm import tqdm
from sampler.ours_sample import ours_sample_diagnose, down
from PIL import Image
import lmdb
import torchvision.transforms as transforms
import io
from datasets_prep.lmdb_datasets import LMDBDataset
from datasets_prep import ImageNet, ImageFolder
from datasets_prep.data_transforms import center_crop_arr
from models import VQ_models
import torch.nn.functional as F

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



def ours_sample_from_model(models, scale_selector, noise_gaussian_scale_0, model_kwargs, args, use_lfm, largest_only=False):
    if args.method in ADAPTIVE_SOLVER:
        options = {"dtype": torch.float64}
    else:
        options = {"step_size": args.step_size, "perturb": args.perturb}
    if args.compute_nfe:  # not implemented error
        # model.count_nfe = True
        models = NFECount(models).to(noise_gaussian_scale_0.device)  # count wrapper

    def get_denoiser_from_model(one_model):
        def denoiser(t, x_0):
            if args.cfg_scale > 1.0:
                return one_model.forward_with_cfg(t, x_0, **model_kwargs)
            else:
                return one_model(t, x_0, **model_kwargs)
        return denoiser, one_model.parameters()
    
    partial_odeint = partial(odeint, method=args.method, options=options, atol=args.atol, rtol=args.rtol,
                            adjoint_method=args.method, adjoint_atol=args.atol, adjoint_rtol=args.rtol, )
    return_images = []
    if args.num_levels == 2:
        if scale_selector == 1:
            model_stage_1, model_stage_1_parameters = get_denoiser_from_model(models[-1])
            # generating the smallest_scale
            current_t = torch.tensor([0.0, 1.0], dtype=noise_gaussian_scale_0.dtype, device="cuda")
            if use_lfm:
                noise_gaussian_scale_1 = torch.randn_like(noise_gaussian_scale_0)
            else:
                noise_gaussian_scale_1 = down(noise_gaussian_scale_0, 2)
            denoised_scale_1 = partial_odeint(model_stage_1, noise_gaussian_scale_1, current_t, adjoint_params=model_stage_1_parameters)
            denoised_scale_0_final = denoised_scale_1[-1]
            return_images.append(denoised_scale_0_final)
        else:
            model_stage_1, model_stage_1_parameters = get_denoiser_from_model(models[1])
            model_stage_0, model_stage_0_parameters = get_denoiser_from_model(models[0])
            noise_laplacians = generate_laplacian_pyramid(noise_gaussian_scale_0, 2)
            # generating the lowest scale
            current_t = torch.tensor([0.0, args.time_seg_small, 1.0], dtype=noise_gaussian_scale_0.dtype, device="cuda")
            denoised_scale_1 = partial_odeint(model_stage_1, noise_laplacians[1], current_t, adjoint_params=model_stage_1_parameters)  # eq 10
            assert len(denoised_scale_1) == 3, "should have 3 outputs"
            return_images.append(up(denoised_scale_1[-1]))
            # generating the largest scale
            # noised_image_scale_0 = up(denoised_scale_1[1]) + (1 - args.time_seg_small)*(noise_gaussian_scale_0 - up(noise_gaussian_scale_1))  # eq 13
            current_t = torch.tensor([args.time_seg_small, 1.0], dtype=noise_gaussian_scale_0.dtype, device="cuda")
            denoised_allscales = partial_odeint(model_stage_0, tuple([noise_laplacians[0]*(1 - args.time_seg_small), denoised_scale_1[1]]), current_t, adjoint_params=model_stage_0_parameters)  # eq 14
            final_scale_0, final_scale_1 = denoised_allscales[0][-1], denoised_allscales[1][-1]
            # recover from laplacian
            denoised_scale_0_final = final_scale_0 + up(final_scale_1)
            return_images.append(denoised_scale_0_final)
    else:
        # prepare models
        model_stage_2, model_stage_2_parameters = get_denoiser_from_model(scale=2)
        model_stage_1, model_stage_1_parameters = get_denoiser_from_model(scale=1)
        model_stage_0, model_stage_0_parameters = get_denoiser_from_model(scale=0)
        # generating the lowest scale
        current_t = torch.tensor([0.0, TIME_SEG_SMALL, 1.0], dtype=noise_gaussian_scale_0.dtype, device="cuda")
        noise_gaussian_scale_2 = down(noise_gaussian_scale_0, 4)
        denoised_scale_2 = partial_odeint(model_stage_2, noise_gaussian_scale_2, current_t, adjoint_params=model_stage_2_parameters)  # eq 10
        assert len(denoised_scale_2) == 3, "should have 3 outputs"
        noise_gaussian_scale_2_t_small, noise_gaussian_scale_2_final = denoised_scale_2[1], denoised_scale_2[-1]
        noise_gaussian_scale_2_final_full_scale = up(up(noise_gaussian_scale_2_final))
        return_images.append(noise_gaussian_scale_2_final_full_scale)  # this should be clean lowest scale images
        # generating the middle scale
        noised_image_scale_1 = up(noise_gaussian_scale_2_t_small) + (1 - TIME_SEG_SMALL)*(down(noise_gaussian_scale_0, 2) - up(down(noise_gaussian_scale_0, 4)))  # eq 11
        current_t = torch.tensor([TIME_SEG_SMALL, TIME_SEG_LARGE, 1.0], dtype=noise_gaussian_scale_0.dtype, device="cuda")
        denoised_scale_1 = partial_odeint(model_stage_1, noised_image_scale_1, current_t, adjoint_params=model_stage_1_parameters)  # eq 12
        assert len(denoised_scale_1) == 3, "should have 3 outputs"
        noise_gaussian_scale_1_t_large, noise_gaussian_scale_1_final = denoised_scale_1[1], denoised_scale_1[-1]
        noise_gaussian_scale_1_final_full_scale = up(noise_gaussian_scale_1_final)
        return_images.append(noise_gaussian_scale_1_final_full_scale)
        noised_image_scale_0 = up(noise_gaussian_scale_1_t_large) + (1 - TIME_SEG_LARGE)*(noise_gaussian_scale_0 - up(down(noise_gaussian_scale_0, 2)))  # eq 13
        current_t = torch.tensor([TIME_SEG_LARGE, 1.0], dtype=noise_gaussian_scale_0.dtype, device="cuda")
        denoised_scale_0_final = partial_odeint(model_stage_0, noised_image_scale_0, current_t, adjoint_params=model_stage_0_parameters)[-1]  # eq 14
        return_images.append(denoised_scale_0_final)
    if args.compute_nfe:
        return torch.cat(return_images), models.nfe
    if largest_only:
        return denoised_scale_0_final
    else:
        return torch.cat(return_images)
        

def ours_test(rank, gpu, args, use_lfm_pretrained=True, test_dataset_fid=False):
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
    dtype = torch.float32
    to_range_0_1 = lambda x: (x + 1.0) / 2.0
    vae_type = 'cosmos'
    if vae_type == 'cosmos':
        from cosmos_tokenizer.image_lib import ImageTokenizer
        model_name = "Cosmos-0.1-Tokenizer-CI8x8"
        vae_encoder = ImageTokenizer(checkpoint_enc=f'saved_info/{model_name}/encoder.jit').to(device)
        vae_decoder = ImageTokenizer(checkpoint_dec=f'saved_info/{model_name}/decoder.jit').to(device)
    else:
        # start play with FlexVAR-VAE
        flex_vae_path = "saved_info/FlexVAE.pth"
        vae_local = VQ_models['VQ-16'](codebook_size=8912, codebook_embed_dim=32)
        vae_local.eval()
        [p.requires_grad_(False) for p in vae_local.parameters()]
        vae_local.load_state_dict(torch.load(flex_vae_path, map_location='cpu')['model'], strict=True)
        vae_local = vae_local.to(device)

    # imagenet start
    imagenet_transform = transforms.Compose(
        [
            transforms.Lambda(lambda pil_image: center_crop_arr(pil_image, 256)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            # transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
    dataset = ImageFolder("./data/imagenet-10/train", transform=imagenet_transform)
    # imagenet end
    # # celeba start
    # train_transform = transforms.Compose(
    #         [
    #             transforms.Resize(args.image_size),
    #             transforms.RandomHorizontalFlip(),
    #             transforms.ToTensor(),
    #             # transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    #         ]
    #     )
    # data_dir = "data/celeba-lmdb"
    # dataset = LMDBDataset(root=data_dir, name="celeba", train=True, transform=train_transform)  # for validation train=False
    # # celeba ends
    indices = random.sample(range(len(dataset)), args.batch_size)
    batch = torch.stack([dataset[i][0].to(device, dtype=dtype) for i in indices])
    torchvision.utils.save_image(batch, "original_image.png")
    if vae_type == 'cosmos':
        (latent, ) = vae_encoder.encode(batch)
        z_1_data = latent.mul_(args.scale_factor).to(device, dtype=dtype)
        decoded_image = vae_decoder.decode(z_1_data.to(torch.bfloat16) / args.scale_factor)
        torchvision.utils.save_image(decoded_image, "full_decode.png")
        decoded_image = vae_decoder.decode(down(z_1_data, 2).to(torch.bfloat16) / args.scale_factor)
        torchvision.utils.save_image(decoded_image, "test_down_decode.png")
    else:
        cont_encode = vae_local.encode_conti(batch)
        quant, _, _ = vae_local.quantize(down(cont_encode, 2))
        decoded_image = vae_local.decode(quant)
        decoded_image = torch.clamp(to_range_0_1(decoded_image), 0, 1)
        torchvision.utils.save_image(decoded_image, "test_down_decode.png")
        quant, _, _ = vae_local.encode(batch)
        decoded_image = vae_local.decode(quant)
        decoded_image = torch.clamp(to_range_0_1(decoded_image), 0, 1)
        torchvision.utils.save_image(decoded_image, "full_decode.png")
        vae_embedding = F.normalize(vae_local.quantize.embedding.weight, p=2, dim=-1)
    if not test_dataset_fid:
        first_stage_model = AutoencoderKL.from_pretrained(args.pretrained_autoencoder_ckpt).to(device)
        parent_dir = "./saved_info/latent_flow/{}".format(args.dataset)

        # load smallest model (content model)
        if not use_lfm_pretrained:
            model_scale_1_exp_path = os.path.join(parent_dir, args.exp + f"_scale_1")
            model_scale_1 = os.path.join(model_scale_1_exp_path, f"model_best.pth")  # zelin debugging
        else:
            model_scale_1 = os.path.join(parent_dir, args.exp + f"_scale_0", f"lfm_celeb_f8_dit_model_475.pth")
        model_scale_1_ckpt = torch.load(model_scale_1, map_location=device)
        for key in list(model_scale_1_ckpt.keys()):
            if key.startswith("module."):
                model_scale_1_ckpt[key[7:]] = model_scale_1_ckpt.pop(key)
        if not use_lfm_pretrained:
            args.image_size = args.image_size // 2
        model_scale_1 = single_scale_create_network(args).to(device)
        model_scale_1.load_state_dict(model_scale_1_ckpt, strict=True)
        model_scale_1.eval()
        for param in model_scale_1.parameters():
            param.requires_grad = False
        if not use_lfm_pretrained:
            args.image_size = args.image_size * 2
        # load model scale 0
        image_res_largest = args.image_size // args.f
        args.input_size = [image_res_largest, image_res_largest // 2]
        model_scale_0 = multi_scale_create_network(args).to(device, dtype=dtype)
        model_scale_0_exp_path = os.path.join(parent_dir, args.exp + f"_scale_0")
        if args.epoch_id != "best" and int(args.epoch_id) < 0:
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
    
    if test_dataset_fid:
        save_dir += "_dataset_fid"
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
        if args.num_classes in [None]:  # TODO: validate this effect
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

        if test_dataset_fid:
            train_transform = transforms.Compose(
                [
                    transforms.Resize(args.image_size),
                    transforms.ToTensor(),
                    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
                ]
            )
        else:
            train_transform = transforms.Compose(
                [
                    transforms.Resize(args.image_size),
                    transforms.RandomHorizontalFlip(),
                    transforms.ToTensor(),
                    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
                ]
            )
        data_dir = "data/celeba-lmdb"
        dataset = LMDBDataset(root=data_dir, name="celeba", train=True, transform=train_transform)  # for validation train=False
        indices = random.sample(range(len(dataset)), args.batch_size)
        batch = torch.stack([dataset[i][0].to(device, dtype=dtype) for i in indices])
        if not test_dataset_fid:
            z_1_data = first_stage_model.encode(batch).latent_dist.sample().mul_(args.scale_factor)
            sample_models = [model_scale_0, model_scale_1]
            if not args.use_karras_samplers:
                fake_sample = ours_sample_diagnose(z_1_data, sample_models, 0, x, model_kwargs, args, use_lfm=use_lfm_pretrained, largest_only=True)
            else:
                raise NotImplementedError("Not implemented")

            if args.cfg_scale > 1.0:
                fake_sample, _ = fake_sample.chunk(2, dim=0)  # Remove null class samples

            if args.image_space:
                fake_image = fake_sample
            else:
                fake_image = first_stage_model.decode(fake_sample / args.scale_factor).sample
        else:
            fake_image = batch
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
    parser.add_argument("--epoch_id", type=str)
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
    parser.add_argument("--use_mot", action="store_true", default=False, help="use MOT or not")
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
            p = Process(target=init_processes, args=(global_rank, global_size, ours_test, args))
            p.start()
            processes.append(p)

        for p in processes:
            p.join()
    else:
        print("starting in debug mode")

        init_processes(0, size, ours_test, args)