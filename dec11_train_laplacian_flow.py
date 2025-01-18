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
import torch
from omegaconf import OmegaConf
from random import randint
import torch.nn.functional as F
import torch.optim as optim
import torchvision
from accelerate import Accelerator, DistributedDataParallelKwargs
from accelerate.utils import set_seed
from datasets_prep import get_dataset
from EMA import EMA
from models import create_network
from torchdiffeq import odeint_adjoint as odeint
from train_flow_latent import copy_source, get_weight, sample_from_model, get_running_mean
from diffusers.models import AutoencoderKL

# faster training
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
LAPLACIAN_SCALING_FACTOR = 2 # won't change the scaling factor
TIME_SEG_T1 = 0.67
TIME_SEG_T2 = 0.33
SEPARATED_TARGETS = False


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


def sample_from_laplacian_model(model, noise_laplacian, separated_targets=True):
    dtype = noise_laplacian[0].dtype
    if separated_targets:
        t = torch.tensor([0.0, TIME_SEG_T2], dtype=dtype, device="cuda")
        noise_stage_0 = tuple([noise_laplacian[0]])
        denoised_stage_0 = odeint(model, noise_stage_0, t, atol=1e-5, rtol=1e-5, adjoint_params=model.func.parameters())
        denoised_stage_0 = [x[-1] for x in denoised_stage_0]
        assert len(denoised_stage_0) == 1, "stage 0 only takes 1 scale"
        t = torch.tensor([TIME_SEG_T2, TIME_SEG_T1], dtype=dtype, device="cuda")
        noise_stage_1 = tuple([denoised_stage_0[0], noise_laplacian[1] * (1 - TIME_SEG_T2)])  # use the denoised result from stage 0
        denoised_stage_1 = odeint(model, noise_stage_1, t, atol=1e-5, rtol=1e-5, adjoint_params=model.func.parameters())
        denoised_stage_1 = [x[-1] for x in denoised_stage_1]
        assert len(denoised_stage_1) == 2, "stage 1 only takes 2 scales"
        t = torch.tensor([TIME_SEG_T1, 1.0], dtype=dtype, device="cuda")
        noise_stage_2 = tuple([denoised_stage_1[0], denoised_stage_1[1], noise_laplacian[2] * (1 - TIME_SEG_T1)])  # use the denoised result from stage 1
        denoised_stage_2 = odeint(model, noise_stage_2, t, atol=1e-5, rtol=1e-5, adjoint_params=model.func.parameters())
        denoised_stage_2 = [x[-1] for x in denoised_stage_2]
        assert len(denoised_stage_2) == 3, "stage 2 takes 3 scales"
        image = recover_from_laplacian_pyramid(denoised_stage_2)
    else:
        t = torch.tensor([0.0, 1.0], dtype=dtype, device="cuda")
        pred_laplacian_data = odeint(model, tuple(noise_laplacian), t, atol=1e-5, rtol=1e-5, adjoint_params=model.func.parameters())
        pred_laplacian_data = [x[-1] for x in pred_laplacian_data] # get the last timestep
        image = recover_from_laplacian_pyramid(pred_laplacian_data)
    return image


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


# %%
def train(args):
    procedually_training = not args.no_procedually_training
    assert torch.cuda.is_available(), "Training currently requires at least one GPU."
    additional_kwargs = {}
    if procedually_training:
        additional_kwargs = {"kwargs_handlers": [DistributedDataParallelKwargs(find_unused_parameters=True)]}  # temporal workaround
    # Setup accelerator:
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
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )

    model = create_network(args).to(device, dtype=dtype)
    if args.use_grad_checkpointing and "DiT" in args.model_type:  # closed for now
        model.set_gradient_checkpointing()

    first_stage_model = AutoencoderKL.from_pretrained(args.pretrained_autoencoder_ckpt).to(device, dtype=dtype)
    first_stage_model = first_stage_model.eval()
    first_stage_model.train = False
    for param in first_stage_model.parameters():
        param.requires_grad = False

    accelerator.print("AutoKL size: {:.3f}MB".format(get_weight(first_stage_model)))
    accelerator.print("FM size: {:.3f}MB".format(get_weight(model)))
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.num_epoch, eta_min=1e-5)
    random_generator = torch.Generator(device=device)
    data_loader, model, optimizer, scheduler = accelerator.prepare(data_loader, model, optimizer, scheduler)
    if args.use_ema:
        optimizer = EMA(optimizer, ema_decay=args.ema_decay)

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
            init_kwargs = {"wandb": {"name": experiment_name}}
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

    use_label = True  # only support use label for now
    is_latent_data = True if "latent" in args.dataset else False
    log_steps = 0
    steps_per_sec = -1
    report_dict = {}
    start_time = time()
    for epoch in range(init_epoch, args.num_epoch + 1):
        for iteration, (x_from_loader, y) in enumerate(data_loader):
            x_1 = x_from_loader.to(device, dtype=dtype, non_blocking=True)
            y = None if not use_label else y.to(device, non_blocking=True)
            model.zero_grad()
            if args.image_space:
                x_1 = x_1  # don't call encoder
            elif is_latent_data:
                x_1 = x_1 * args.scale_factor
            else:
                x_1 = first_stage_model.encode(x_1).latent_dist.sample().mul_(args.scale_factor)

            if accelerator.is_main_process and iteration == 0:  # save image and checkpoint at the beginning of each epoch
                if epoch % args.plot_every == 0:
                    with torch.no_grad():
                        torch.manual_seed(0)
                        sample_num = 8
                        rand = torch.randn_like(x_1)[:sample_num]
                        if y is not None:
                            class_sample = y[:sample_num]  # check this line
                        else:
                            class_sample = None
                        rand_pyramid = generate_laplacian_pyramid(rand)
                        sample_model = partial(model, y=class_sample)
                        generated_latent = sample_from_laplacian_model(sample_model, rand_pyramid, separated_targets=SEPARATED_TARGETS)
                        if args.image_space:
                            generated_image = generated_latent
                        else:
                            generated_image = first_stage_model.decode(generated_latent / args.scale_factor).sample
                    wandb_tracker = accelerator.get_tracker("wandb")  # this would raise error if closed_wandb
                    wandb_tracker.log({"samples": wandb.Image(generated_image)}, step=global_step)
                    image_save_path = os.path.join(exp_path, "image_epoch_{}.png".format(epoch))
                    torchvision.utils.save_image(
                        generated_image,
                        image_save_path,
                        normalize=True,
                        value_range=(-1, 1),
                    )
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

                if epoch % args.save_ckpt_every == 1:
                    if args.use_ema: # todo: check this might be wrong
                        optimizer.swap_parameters_with_ema(store_params_in_ema=True)
                    torch.save(
                        model.state_dict(),
                        os.path.join(exp_path, "model_{}.pth".format(epoch)),
                    )
                    if args.use_ema:
                        optimizer.swap_parameters_with_ema(store_params_in_ema=True)

            # sample t
            t = torch.rand((x_1.size(0),), dtype=dtype, device=device)
            if procedually_training:
                phase_selector = torch.randint(0, 3, size=(1,), generator=random_generator, device=device).item()
                if phase_selector == 0:  # smallest scale, scale 3 in our paper
                    t = t * TIME_SEG_T2
                elif phase_selector == 1:
                    t = TIME_SEG_T2 + t * (TIME_SEG_T1 - TIME_SEG_T2)
                else:
                    t = TIME_SEG_T1 + t * (1 - TIME_SEG_T1)
            else:
                phase_selector = 2
            
            t = t.view(-1, 1, 1, 1)
            x_0 = torch.randn_like(x_1)
            x_0_all_scales = generate_laplacian_pyramid(max_res_data=x_0)
            x_1_all_scales = generate_laplacian_pyramid(max_res_data=x_1)
            # 0 is real noise, 1 is real data
            z_t_all_scales, u_all_scales = add_pyramid_noise(x_0_all_scales, x_1_all_scales, t, 
                                                             procedually_training=procedually_training,
                                                             separated_targets=SEPARATED_TARGETS, phase_selector=phase_selector)
            # estimate velocity
            v_list = model(t.squeeze(), z_t_all_scales, y)
            loss_all_scales, loss = [], 0
            for idx, v, u in zip([0, 1, 2], v_list, u_all_scales):
                cur_loss = F.mse_loss(v, u)
                loss_all_scales.append(cur_loss)
                cur_balance_factor = getattr(args, f"loss_{idx}_balance_factor")
                loss += cur_loss * cur_balance_factor
            accelerator.backward(loss)
            report_dict = {"loss": get_running_mean(report_dict, "loss", loss.item()), "epoch": epoch}
            report_dict[f"loss_phase_{phase_selector}"] = get_running_mean(report_dict, f"loss_phase_{phase_selector}", loss.item())
            for i, loss in enumerate(loss_all_scales):
                cur_loss = loss.item() * getattr(args, f"loss_{i}_balance_factor")
                report_dict[f"loss_scale_{i}"] = get_running_mean(report_dict, f"loss_{i}", cur_loss)
            accelerator.log(report_dict, step=global_step)
            optimizer.step()
            global_step += 1
            log_steps += 1
            if iteration % 100 == 0:
                if accelerator.is_main_process:
                    # Measure training speed:
                    end_time = time()
                    steps_per_sec_cur = log_steps / (end_time - start_time)
                    if steps_per_sec < 0:
                        steps_per_sec = steps_per_sec_cur
                    else:  # compute running mean
                        steps_per_sec = steps_per_sec_cur * 0.01 + steps_per_sec * 0.99
                    accelerator.print(
                        "epoch {} iteration{}, Loss: {}, Train Steps/Sec: {:.2f}".format(
                            epoch, iteration, loss.item(), steps_per_sec
                        )
                    )
                    # Reset monitoring variables:
                    log_steps = 0
                    start_time = time()

        if not args.no_lr_decay:
            scheduler.step()
    accelerator.wait_for_everyone()
    accelerator.end_training()
    accelerator.print("Training finished.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser("flow matching parameters")
    parser.add_argument("--seed", type=int, default=1024, help="seed used for initialization")
    parser.add_argument("--resume", action="store_true", default=False)
    parser.add_argument("--model_ckpt", type=str, default=None, help="Model ckpt to init from")
    parser.add_argument("--model_type", type=str, default="adm", help="model_type", 
                        choices=["adm", "ncsn++", "ddpm++", "DiT-B/2", "DiT-L/2", "DiT-L/4",
                                 "DiT-XL/2", "MultiScaleDiT-B/2", "MultiScaleDiT-L/2",
                                 "MultiScaleDiT-L/4", "MultiScaleDiT-XL/2"])
    parser.add_argument("--image_size", type=int, default=32, help="size of image")
    parser.add_argument("--f", type=int, default=8, help="downsample rate of input image by the autoencoder")
    parser.add_argument("--scale_factor", type=float, default=0.18215, help="size of image")
    parser.add_argument("--num_in_channels", type=int, default=3, help="in channel image")
    parser.add_argument("--num_out_channels", type=int, default=3, help="in channel image")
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

    # training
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
    parser.add_argument("--loss_0_balance_factor", type=float, default=0.2, help="balance factor for loss 0")
    parser.add_argument("--loss_1_balance_factor", type=float, default=0.3, help="balance factor for loss 1")
    parser.add_argument("--loss_2_balance_factor", type=float, default=0.5, help="balance factor for loss 2")
    parser.add_argument("--no_lr_decay", action="store_true", default=False)
    parser.add_argument("--no_procedually_training", action="store_true", default=False)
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
    args = parser.parse_args()
    train(args)
