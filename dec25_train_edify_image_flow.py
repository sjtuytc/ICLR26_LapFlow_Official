# ---------------------------------------------------------------
# Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
#
# This work is licensed under the NVIDIA Source Code License
# for Denoising Diffusion GAN. To view a copy of this license, see the LICENSE file.
# ---------------------------------------------------------------

import argparse
import os
import shutil
import hashlib
from functools import partial
from time import time
import datetime
import torch
from omegaconf import OmegaConf
import wandb
import torch.nn.functional as F
import torch.optim as optim
import torchvision
from accelerate import Accelerator, DistributedDataParallelKwargs
from accelerate.utils import set_seed
from datasets_prep import get_dataset
from EMA import EMA
from models.PyramidFlowDiT import create_network
from torchdiffeq import odeint_adjoint as odeint
from train_flow_latent import get_weight, generate_run_id
from torch import nn

# faster training
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

TIME_SEG_SMALL = 0.33  # T2
TIME_SEG_LARGE = 0.67  # T1
LAPLACIAN_SCALING_FACTOR = 2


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


def generate_laplacian_pyramid(max_res_data, num_levels, disable_residual=False, ):
    if disable_residual: # not supported
        laplacian_data = [max_res_data, down(max_res_data), down(down(max_res_data))]
        raise RuntimeError("Not supported")
    else:
        if num_levels == 2:
            x1 = down(max_res_data, 2) # smallest scale # 1a
            x0 = max_res_data - up(down(max_res_data, 2)) # 1b
            laplacian_data = [x0, x1]
        else:
            # only support 3 scales for now
            x2 = down(down(max_res_data, 2), 2) # smallest scale # 1a
            x1 = down(max_res_data, 2) - up(x2) # 1b
            x0 = max_res_data - up(down(max_res_data, 2)) # 1c
            laplacian_data = [x0, x1, x2]
    return laplacian_data # List of tensors, ordered min_res to max_res


def down(x, factor):
    x_height, x_width = x.shape[-2], x.shape[-1]
    return F.interpolate(x, size=(x_height // factor, x_width // factor), mode='bilinear')


def up(x):
    x_height, x_width = x.shape[-2], x.shape[-1]
    return F.interpolate(x, size=(x_height * LAPLACIAN_SCALING_FACTOR, x_width * LAPLACIAN_SCALING_FACTOR), mode='nearest')  # following Edify Image eq 11


def sample_from_model(model, x_0):
    t = torch.tensor([1.0, 0.0], dtype=x_0.dtype, device="cuda")
    fake_image = odeint(model, x_0, t, atol=1e-5, rtol=1e-5, adjoint_params=model.func.parameters())
    return fake_image


def edify_image_sample_from_model(model, noise_gaussian_scale_0, model_kwargs, args, largest_only=False):
    if args.method in ADAPTIVE_SOLVER:
        options = {"dtype": torch.float64}
    else:
        options = {"step_size": args.step_size, "perturb": args.perturb}
    if args.compute_nfe:
        # model.count_nfe = True
        model = NFECount(model).to(noise_gaussian_scale_0.device)  # count wrapper

    def get_denoiser_by_scale(scale_selector):
        def denoiser(t, x_0):
            if args.cfg_scale > 1.0:
                return model.forward_with_cfg(t, x_0, **model_kwargs, scale_selector=scale_selector)
            else:
                return model(t, x_0, **model_kwargs, scale_selector=scale_selector)
        return denoiser, model.parameters()
    
    partial_odeint = partial(odeint, method=args.method, options=options, atol=args.atol, rtol=args.rtol,
                            adjoint_method=args.method, adjoint_atol=args.atol, adjoint_rtol=args.rtol)
    return_images = []
    if args.num_levels == 2:
        model_stage_1, model_stage_1_parameters = get_denoiser_by_scale(scale_selector=1)
        model_stage_0, model_stage_0_parameters = get_denoiser_by_scale(scale_selector=0)
        # generating the lowest scale
        current_t = torch.tensor([0.0, TIME_SEG_SMALL, 1.0], dtype=noise_gaussian_scale_0.dtype, device="cuda")
        noise_gaussian_scale_1 = down(noise_gaussian_scale_0, 2)
        denoised_scale_1 = partial_odeint(model_stage_1, noise_gaussian_scale_1, current_t, adjoint_params=model_stage_1_parameters)  # eq 10
        assert len(denoised_scale_1) == 3, "should have 3 outputs"
        return_images.append(up(denoised_scale_1[-1]))
        # generating the largest scale
        noised_image_scale_0 = up(denoised_scale_1[1]) + (1 - TIME_SEG_SMALL)*(noise_gaussian_scale_0 - up(down(noise_gaussian_scale_0, 2)))  # eq 13
        current_t = torch.tensor([TIME_SEG_SMALL, 1.0], dtype=noise_gaussian_scale_0.dtype, device="cuda")
        denoised_scale_0_final = partial_odeint(model_stage_0, noised_image_scale_0, current_t, adjoint_params=model_stage_0_parameters)[-1]  # eq 14
        return_images.append(denoised_scale_0_final)
    else:
        # prepare models
        model_stage_2, model_stage_2_parameters = get_denoiser_by_scale(scale_selector=2)
        model_stage_1, model_stage_1_parameters = get_denoiser_by_scale(scale_selector=1)
        model_stage_0, model_stage_0_parameters = get_denoiser_by_scale(scale_selector=0)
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
        return torch.cat(return_images), model.nfe
    if largest_only:
        return denoised_scale_0_final
    else:
        return torch.cat(return_images)


def generate_xt_and_u(z_1_data, t, scale_selector, num_levels):
    # take in the data and t
    # 0 is real noise, 1 is real data
    assert scale_selector in [0, 1, 2], "scale selector should be 0, 1, or 2"
    z_1_all_scales = generate_laplacian_pyramid(z_1_data, num_levels)
    if num_levels == 2:
        if scale_selector == 1:
            z_0_noise = down(torch.randn_like(z_1_data), 2)
            mu_k_x_1_data = t * z_1_all_scales[1]  # eq 3.1
            d_mu_k_dt = z_1_all_scales[1]
        else:  # scale_selector = 0
            z_0_noise = torch.randn_like(z_1_data)
            mu_k_x_1_data = (t - TIME_SEG_SMALL) / (1 - TIME_SEG_SMALL) * z_1_all_scales[0] + t * up(z_1_all_scales[1])
            d_mu_k_dt = 1 / (1 - TIME_SEG_SMALL) * z_1_all_scales[0] + up(z_1_all_scales[1])
    else:
        if scale_selector == 2:
            z_0_noise = down(torch.randn_like(z_1_data), 4)
            mu_k_x_1_data = t * z_1_all_scales[2]  # eq 3.1
            d_mu_k_dt = z_1_all_scales[2]
        elif scale_selector == 1:
            z_0_noise = down(torch.randn_like(z_1_data), 2)
            mu_k_x_1_data = (t - TIME_SEG_SMALL) / (1 - TIME_SEG_SMALL) * z_1_all_scales[1] + t * up(z_1_all_scales[2])  # eq 3.2
            d_mu_k_dt = 1 / (1 - TIME_SEG_SMALL) * z_1_all_scales[1] + up(z_1_all_scales[2])
        else:  # scale_selector = 0
            z_0_noise = torch.randn_like(z_1_data)
            mu_k_x_1_data = (t - TIME_SEG_SMALL) / (1 - TIME_SEG_SMALL) * z_1_all_scales[1] + t * up(z_1_all_scales[2])
            mu_k_x_1_data =  (t - TIME_SEG_LARGE) / (1 - TIME_SEG_LARGE) * z_1_all_scales[0] + up(mu_k_x_1_data)  # eq 3.3
            d_mu_k_dt = 1 / (1 - TIME_SEG_LARGE) * z_1_all_scales[0] + 1 / (1 - TIME_SEG_SMALL) * up(z_1_all_scales[1]) + up(up(z_1_all_scales[2]))
    x_t = (1 - t) * z_0_noise + mu_k_x_1_data  # eq 7
    u = - z_0_noise + d_mu_k_dt  # eq 8
    return u, x_t

# %%
def train(args):
    from diffusers.models import AutoencoderKL
    assert torch.cuda.is_available(), "Training currently requires at least one GPU."

    # Setup accelerator:
    additional_kwargs = {"kwargs_handlers": [DistributedDataParallelKwargs(find_unused_parameters=True)]}  # temporal workaround
    if not args.close_wandb:
        accelerator = Accelerator(log_with="wandb", **additional_kwargs)
    else:
        accelerator = Accelerator(**additional_kwargs)
    device = accelerator.device
    dtype = torch.float32
    set_seed(args.seed + accelerator.process_index)

    batch_size = args.batch_size

    dataset = get_dataset(args)
    data_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=not args.overfit_exp,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )

    model = create_network(args).to(device, dtype=dtype)
    if args.use_grad_checkpointing and "DiT" in args.model_type:
        model.set_gradient_checkpointing()

    first_stage_model = AutoencoderKL.from_pretrained(args.pretrained_autoencoder_ckpt).to(device, dtype=dtype)
    first_stage_model = first_stage_model.eval()
    first_stage_model.train = False
    for param in first_stage_model.parameters():
        param.requires_grad = False

    accelerator.print("AutoKL size: {:.3f}MB".format(get_weight(first_stage_model)))
    accelerator.print("FM size: {:.3f}MB".format(get_weight(model)))

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)

    if args.use_ema:
        optimizer = EMA(optimizer, ema_decay=args.ema_decay)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.num_epoch, eta_min=1e-5)
    random_generator = torch.Generator(device=device)
    data_loader, model, optimizer, scheduler = accelerator.prepare(data_loader, model, optimizer, scheduler)

    exp = args.exp
    parent_dir = "./saved_info/latent_flow/{}".format(args.dataset)

    exp_path = os.path.join(parent_dir, exp)
    if accelerator.is_main_process:
        if not os.path.exists(exp_path):
            os.makedirs(exp_path)
            config_dict = vars(args)
            OmegaConf.save(config_dict, os.path.join(exp_path, "config.yaml"))
        if not args.close_wandb:
            date_string = datetime.datetime.now().strftime("%m-%d-%H-%M")
            experiment_name = date_string + "_" + args.exp
            wandb_options = {"name": experiment_name}
            wandb_options['id'] = generate_run_id(args.exp)
            wandb_options['resume'] = "allow"
            init_kwargs = {"wandb": wandb_options}
            accelerator.init_trackers(project_name="multidim_diffusion", init_kwargs=init_kwargs)
    accelerator.print("Exp path:", exp_path)

    if args.resume or os.path.exists(os.path.join(exp_path, "content.pth")):
        checkpoint_file = os.path.join(exp_path, "content.pth")
        checkpoint = torch.load(checkpoint_file, map_location=device)
        init_epoch = checkpoint["epoch"]
        epoch = init_epoch
        model.load_state_dict(checkpoint["model_dict"])
        # load G
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        global_step = checkpoint["global_step"]

        accelerator.print("=> resume checkpoint (epoch {})".format(checkpoint["epoch"]))
        del checkpoint

    elif args.model_ckpt and os.path.exists(os.path.join(exp_path, args.model_ckpt)):
        checkpoint_file = os.path.join(exp_path, args.model_ckpt)
        checkpoint = torch.load(checkpoint_file, map_location=device)
        epoch = int(args.model_ckpt.split("_")[-1][:-4])
        init_epoch = epoch
        model.load_state_dict(checkpoint)
        global_step = 0

        accelerator.print("=> loaded checkpoint (epoch {})".format(epoch))
        del checkpoint
    else:
        global_step, epoch, init_epoch = 0, 0, 0

    use_label = True # only support use label for now
    is_latent_data = True if "latent" in args.dataset else False
    log_steps = 0
    report_dict = {}
    start_time = time()
    for epoch in range(init_epoch, args.num_epoch + 1):
        for iteration, (x, y) in enumerate(data_loader):
            x_1_data = x.to(device, dtype=dtype, non_blocking=True)
            y = None if not use_label else y.to(device, non_blocking=True)
            model.zero_grad()
            if args.image_space:
                z_1_data = x_1_data
            elif is_latent_data:
                z_1_data = x_1_data * args.scale_factor
            else:
                z_1_data = first_stage_model.encode(x_1_data).latent_dist.sample().mul_(args.scale_factor)
            
            if accelerator.is_main_process and iteration == 0:
                if epoch % args.plot_every == 0:
                    with torch.no_grad():
                        torch.manual_seed(0)
                        sample_num = 4
                        rand = torch.randn_like(z_1_data)[:sample_num]
                        if y is not None:
                            if sample_num > args.num_classes: # used in Celeb
                                class_sample = torch.randint(0, args.num_classes, size=(sample_num,), device=device)
                            else:
                                class_sample = torch.arange(0, sample_num).to(device)
                        else:
                            class_sample = None
                        args.compute_nfe, args.cfg_scale = False, 0.0
                        fake_sample_w_o_cfg = edify_image_sample_from_model(model, rand, {"y": class_sample}, args)
                        if args.num_classes > 1:  # only open CFG when there are more than one class
                            if isinstance(model, torch.nn.DataParallel) or isinstance(model, torch.nn.parallel.DistributedDataParallel):
                                model_module = model.module
                            else:
                                model_module = model
                            # TODO: set label_dropout here?
                            args.cfg_scale = 1.5  # open cfg
                            rand = torch.cat([rand, rand], 0)
                            y_null = torch.tensor([args.num_classes] * sample_num, device=device)
                            class_sample = torch.cat([class_sample, y_null], 0)
                            model_kwargs = dict(y=class_sample, cfg_scale=args.cfg_scale)
                            fake_sample_cfg = edify_image_sample_from_model(model_module, rand, model_kwargs, args)
                            fake_sample_cfg, _ = fake_sample_cfg.chunk(2, dim=0)  # Remove null class samples
                            fake_sample = torch.cat([fake_sample_w_o_cfg, fake_sample_cfg], dim=0)
                        else:
                            fake_sample = fake_sample_w_o_cfg
                        if args.image_space:
                            fake_image = fake_sample
                        else:
                            fake_image = first_stage_model.decode(fake_sample / args.scale_factor).sample
                    wandb_tracker = accelerator.get_tracker("wandb")  # this would raise error if closed_wandb
                    wandb_tracker.log({"samples": wandb.Image(fake_image)}, step=global_step)
                    image_save_path = os.path.join(exp_path, "image_epoch_{}.png".format(epoch))
                    torchvision.utils.save_image(fake_image, image_save_path, normalize=True, value_range=(-1, 1))
                    accelerator.print(f"Saved image at path {image_save_path}.")

                if args.save_content:
                    if epoch % args.save_content_every == 0:
                        accelerator.print("Saving content.")
                        content = {
                            "epoch": epoch + 1,
                            "global_step": global_step,
                            "args": args,
                            "model_dict": model.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "scheduler": scheduler.state_dict(),
                        }

                        torch.save(content, os.path.join(exp_path, "content.pth"))

                if epoch % args.save_ckpt_every == 0:
                    if args.use_ema:
                        optimizer.swap_parameters_with_ema(store_params_in_ema=True)

                    torch.save(
                        model.state_dict(),
                        os.path.join(exp_path, "model_{}.pth".format(epoch)),
                    )
                    if args.use_ema:
                        optimizer.swap_parameters_with_ema(store_params_in_ema=True)

            # sample t
            t = torch.rand((z_1_data.size(0),), dtype=dtype, device=device)  # in [0, 1]
            if args.num_levels == 2:
                scale_selector = torch.randint(0, 2, size=(1,), generator=random_generator, device=device).item()
                if scale_selector == 0:
                    t = TIME_SEG_SMALL + t * (1 - TIME_SEG_SMALL)
                else:
                    t = t
            else:
                scale_selector = torch.randint(0, 3, size=(1,), generator=random_generator, device=device).item()
                if scale_selector == 0:  # largest scale
                    t = TIME_SEG_LARGE + t * (1 - TIME_SEG_LARGE)  # [0.67, 1] 
                elif scale_selector == 1:
                    t = TIME_SEG_SMALL + t * (1 - TIME_SEG_SMALL) # [0.33, 1]
                else:
                    t = t  # [0, 1]
            t = t.view(-1, 1, 1, 1)
            u, x_t = generate_xt_and_u(z_1_data, t, scale_selector, num_levels=args.num_levels)
            # estimate velocity
            v = model(t.squeeze(), x_t, y, scale_selector)
            loss = F.mse_loss(v, u)
            accelerator.backward(loss)
            report_dict = {"loss": loss.item(), "epoch": epoch}
            report_dict[f"loss_scale_{scale_selector}"] = loss.item()
            accelerator.log(report_dict, step=global_step)
            optimizer.step()
            global_step += 1
            log_steps += 1
            if iteration % 100 == 0:
                if accelerator.is_main_process:
                    # Measure training speed:
                    end_time = time()
                    steps_per_sec = log_steps / (end_time - start_time)
                    accelerator.print(
                        "epoch {} iteration{}, Loss: {}, Train Steps/Sec: {:.2f}".format(
                            epoch, iteration, loss.item(), steps_per_sec
                        )
                    )
                    # Reset monitoring variables:
                    log_steps = 0
                    start_time = time()
            if args.overfit_exp:
                break
        if not args.no_lr_decay:
            scheduler.step()

# %%
if __name__ == "__main__":
    parser = argparse.ArgumentParser("ddgan parameters")
    parser.add_argument("--seed", type=int, default=1024, help="seed used for initialization")

    parser.add_argument("--resume", action="store_true", default=False)
    parser.add_argument("--model_ckpt", type=str, default=None, help="Model ckpt to init from")

    parser.add_argument(
        "--model_type",
        type=str,
        default="adm",
        help="model_type",
        choices=[
            "adm",
            "ncsn++",
            "ddpm++",
            "DiT-B/2",
            "DiT-L/2",
            "DiT-L/4",
            "DiT-XL/2",
        ],
    )
    parser.add_argument("--image_size", type=int, default=32, help="size of image")
    parser.add_argument(
        "--f",
        type=int,
        default=8,
        help="downsample rate of input image by the autoencoder",
    )
    parser.add_argument("--scale_factor", type=float, default=0.18215, help="size of image")
    parser.add_argument("--num_levels", type=int, default=3, help="in channel image")
    parser.add_argument("--num_in_channels", type=int, default=3, help="in channel image")
    parser.add_argument("--num_out_channels", type=int, default=3, help="in channel image")
    parser.add_argument("--nf", type=int, default=256, help="channel of model")
    parser.add_argument(
        "--num_res_blocks",
        type=int,
        default=2,
        help="number of resnet blocks per scale",
    )
    parser.add_argument(
        "--attn_resolutions",
        nargs="+",
        type=int,
        default=(16,),
        help="resolution of applying attention",
    )
    parser.add_argument(
        "--ch_mult",
        nargs="+",
        type=int,
        default=(1, 1, 2, 2, 4, 4),
        help="channel mult",
    )
    parser.add_argument("--dropout", type=float, default=0.0, help="drop-out rate")
    parser.add_argument("--label_dim", type=int, default=0, help="label dimension, 0 if unconditional")
    parser.add_argument(
        "--augment_dim",
        type=int,
        default=0,
        help="dimension of augmented label, 0 if not used",
    )
    parser.add_argument("--num_classes", type=int, default=None, help="num classes")
    parser.add_argument(
        "--label_dropout",
        type=float,
        default=0.0,
        help="Dropout probability of class labels for classifier-free guidance",
    )

    # Original ADM
    parser.add_argument("--layout", action="store_true")
    parser.add_argument("--use_origin_adm", action="store_true")
    parser.add_argument("--use_scale_shift_norm", type=bool, default=True)
    parser.add_argument("--resblock_updown", type=bool, default=False)
    parser.add_argument("--use_new_attention_order", type=bool, default=False)
    parser.add_argument("--centered", action="store_false", default=True, help="-1,1 scale")
    parser.add_argument("--resamp_with_conv", type=bool, default=True)
    parser.add_argument("--num_heads", type=int, default=4, help="number of head")
    parser.add_argument("--num_head_upsample", type=int, default=-1, help="number of head upsample")
    parser.add_argument("--num_head_channels", type=int, default=-1, help="number of head channels")

    parser.add_argument("--pretrained_autoencoder_ckpt", type=str, default="stabilityai/sd-vae-ft-mse")

    # debugging
    parser.add_argument("--overfit_exp", action="store_true", default=False)

    # training
    parser.add_argument("--run_id", type=str, default="")
    parser.add_argument("--exp", default="experiment_cifar_default", help="name of experiment")
    parser.add_argument("--dataset", default="cifar10", help="name of dataset")
    parser.add_argument("--datadir", default="./data")
    parser.add_argument("--num_timesteps", type=int, default=200)
    parser.add_argument(
        "--use_grad_checkpointing",
        action="store_true",
        default=False,
        help="Enable gradient checkpointing for mem saving",
    )

    parser.add_argument("--batch_size", type=int, default=128, help="input batch size")
    parser.add_argument("--num_epoch", type=int, default=1200)

    parser.add_argument("--lr", type=float, default=5e-4, help="learning rate g")

    parser.add_argument("--beta1", type=float, default=0.5, help="beta1 for adam")
    parser.add_argument("--beta2", type=float, default=0.9, help="beta2 for adam")
    parser.add_argument("--no_lr_decay", action="store_true", default=False)

    parser.add_argument("--use_ema", action="store_true", default=False, help="use EMA or not")
    parser.add_argument("--ema_decay", type=float, default=0.9999, help="decay rate for EMA")
    parser.add_argument("--save_content", action="store_true", default=False)
    parser.add_argument("--close_wandb", action="store_true", default=False)
    parser.add_argument("--image_space", action="store_true", default=False)
    parser.add_argument(
        "--save_content_every",
        type=int,
        default=10,
        help="save content for resuming every x epochs",
    )
    parser.add_argument("--save_ckpt_every", type=int, default=25, help="save ckpt every x epochs")
    parser.add_argument("--plot_every", type=int, default=5, help="plot every x epochs")

    # sampling arguments
    parser.add_argument("--use_karras_samplers", action="store_true", default=False)
    parser.add_argument("--atol", type=float, default=1e-5, help="absolute tolerance error")
    parser.add_argument("--rtol", type=float, default=1e-5, help="absolute tolerance error")
    parser.add_argument("--method", type=str, default="dopri5", help="solver_method", choices=["dopri5", "dopri8", "adaptive_heun", "bosh3", "euler", "midpoint", "rk4", "heun", "multistep", "stochastic", "dpm"])
    parser.add_argument("--step_size", type=float, default=0.01, help="step_size")
    parser.add_argument("--perturb", action="store_true", default=False)
    args = parser.parse_args()
    train(args)
