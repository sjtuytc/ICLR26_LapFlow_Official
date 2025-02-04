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
from models.PyramidFlowDiT import multi_scale_create_network
from models import create_network as single_scale_create_network
from torchdiffeq import odeint_adjoint as odeint
from train_flow_latent import get_weight, generate_run_id
from torch import nn
from dec28_test_edify_image_flow import sample_and_test
from sampler.upsampler_sample import generate_xt_and_u, upsampler_sample_from_model, TIME_SEG_SMALL
from sampler.lfm_sample import lfm_run_sampling
from sampler.random_util import DeterministicGenerator
from ddp_utils import init_processes
import torch.distributed as dist


# faster training
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


ADAPTIVE_SOLVER = ["dopri5", "dopri8", "adaptive_heun", "bosh3"]
FIXER_SOLVER = ["euler", "rk4", "midpoint", "stochastic"]



# %%
def train(args):
    global accelerator
    from diffusers.models import AutoencoderKL
    assert torch.cuda.is_available(), "Training currently requires at least one GPU."

    # Setup accelerator:
    additional_kwargs = {}  # temporal workaround
    # additional_kwargs = {"kwargs_handlers": [DistributedDataParallelKwargs(find_unused_parameters=True)]}  # temporal workaround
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

    smallest_scale_exp_id, smallest_scale_epoch_id = "C6f_DiT_64_res_wo_down", 500
    model_path = "./saved_info/latent_flow/{}/{}/model_{}.pth".format(args.dataset, smallest_scale_exp_id, smallest_scale_epoch_id)
    print("Loading model from", model_path)
    smallest_scale_ckpt = torch.load(model_path, map_location=device)
    for key in list(smallest_scale_ckpt.keys()):
        if key.startswith("module."):
            smallest_scale_ckpt[key[7:]] = smallest_scale_ckpt.pop(key)
    args.image_size = args.image_size // 2
    smallest_model = single_scale_create_network(args).to(device)
    smallest_model.load_state_dict(smallest_scale_ckpt, strict=True)
    smallest_model.eval()
    for param in smallest_model.parameters():
        param.requires_grad = False

    # # test smallest model begin
    # generator = DeterministicGenerator(4, 0)
    # args.cfg_scale, args.compute_nfe = 0.0, False
    # fake_image = lfm_run_sampling(smallest_model, None, num_samples=4, generator=generator, args=args, device=device)
    # torchvision.utils.save_image(fake_image, "testttt.jpg", normalize=True, value_range=(-1, 1))
    # # test end
    args.image_size = args.image_size * 2
    upsample_model = single_scale_create_network(args).to(device, dtype=dtype)
    if args.use_grad_checkpointing and "DiT" in args.model_type:
        upsample_model.set_gradient_checkpointing()

    first_stage_model = AutoencoderKL.from_pretrained(args.pretrained_autoencoder_ckpt).to(device, dtype=dtype)
    first_stage_model = first_stage_model.eval()
    first_stage_model.train = False
    for param in first_stage_model.parameters():
        param.requires_grad = False

    accelerator.print("AutoKL size: {:.3f}MB".format(get_weight(first_stage_model)))
    total_weights = sum([get_weight(model) for model in [smallest_model, upsample_model]])
    accelerator.print("FM size: {:.3f}MB".format(total_weights))

    optimizer = optim.AdamW(upsample_model.parameters(), lr=args.lr, weight_decay=0.0)

    if args.use_ema: # todo: not implemented yet
        optimizer = EMA(optimizer, ema_decay=args.ema_decay)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.num_epoch, eta_min=1e-5)
    data_loader, upsample_model, optimizer, scheduler = accelerator.prepare(data_loader, upsample_model, optimizer, scheduler)

    exp = args.exp
    parent_dir = "./saved_info/latent_flow/{}".format(args.dataset)
    exp_path = os.path.join(parent_dir, exp)
    if accelerator.is_main_process:
        if not os.path.exists(exp_path):
            os.makedirs(exp_path)
            config_dict = vars(args)
            OmegaConf.save(config_dict, os.path.join(exp_path, "config.yaml"))
        if not args.close_wandb:
            wandb_options = {"name": args.exp}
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
        upsample_model.load_state_dict(checkpoint[f"upsample_model_dict"])  
        optimizer.load_state_dict(checkpoint[f"optimizer_dict"])
        scheduler.load_state_dict(checkpoint[f"scheduler_dict"])
        # load G
        global_step = checkpoint["global_step"]
        accelerator.print("=> resume checkpoint (epoch {})".format(checkpoint["epoch"]))
        del checkpoint

    elif args.model_ckpt and os.path.exists(os.path.join(exp_path, args.model_ckpt)):
        raise NotImplementedError("Load from ckpt is not supported now")
    else:
        global_step, epoch, init_epoch = 0, 0, 0

    use_label = True # only support use label for now
    is_latent_data = True if "latent" in args.dataset else False
    log_steps = 0
    report_dict = {}
    start_time = time()
    
    if args.overfit_exp:
        x_overfit, y_overfit = next(iter(data_loader))
        x_overfit = x_overfit[0].repeat(batch_size, 1, 1, 1)
        y_overfit = y_overfit[0].repeat(batch_size)

    for epoch in range(init_epoch, args.num_epoch + 1):
        for iteration, (x, y) in enumerate(data_loader):
            if args.overfit_exp:
                x, y = x_overfit, y_overfit
            x_1_data = x.to(device, dtype=dtype, non_blocking=True)
            y = None if not use_label else y.to(device, non_blocking=True)
            upsample_model.zero_grad()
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
                        fake_sample_w_o_cfg = upsampler_sample_from_model([upsample_model, smallest_model], rand, {"y": class_sample}, args)
                        if args.num_classes > 1:  # only open CFG when there are more than one class
                            raise NotImplementedError("multi classes are not implemented yet")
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
                    wandb_tracker.log({"samples": wandb.Image(fake_image[sample_num:]), "smallest_scale": wandb.Image(fake_image[:sample_num])}, step=global_step)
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
                            "upsample_model_dict": upsample_model.state_dict(), 
                            "optimizer_dict": optimizer.state_dict(),
                            "scheduler_dict": scheduler.state_dict()
                        }
                        torch.save(content, os.path.join(exp_path, "content.pth"))

                if epoch % args.save_ckpt_every == 0:
                    if args.use_ema:
                        optimizer.swap_parameters_with_ema(store_params_in_ema=True)
                    torch.save(
                        upsample_model.state_dict(),
                        os.path.join(exp_path, "model_{}.pth".format(epoch)),
                    )
                    if args.use_ema:
                        optimizer.swap_parameters_with_ema(store_params_in_ema=True)
            scale_selector = 0
            # sample t
            t_schedule = 'linear' # ['linear', 'log']
            t = torch.rand((z_1_data.size(0),), dtype=dtype, device=device)  # in [0, 1]
            if args.num_levels == 2:                    
                if args.first_only:
                    scale_selector = 1
                if scale_selector == 0: # large res trained through [TIME_SEG_SMALL, 1]
                    if t_schedule == "linear":
                        t = TIME_SEG_SMALL + t * (1 - TIME_SEG_SMALL)
                    elif t_schedule == "log":
                        t =  TIME_SEG_SMALL * ((1 / TIME_SEG_SMALL) ** t)
                    else:
                        assert NotImplementedError("Not supported schedulers")
                else: # small res trained throughout the [0, 1]
                    t = t
            else:
                raise NotImplementedError()
            t = t.view(-1, 1, 1, 1)
            u, x_t = generate_xt_and_u(z_1_data, t, scale_selector, num_levels=args.num_levels)
            # estimate velocity
            v = upsample_model(t.squeeze(), x_t, y)
            loss = F.mse_loss(v, u)
            loss.backward()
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
        if not args.no_lr_decay:
            for scheduler in scheduler:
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
    parser.add_argument("--first_only", action="store_true", default=False)
    parser.add_argument("--test_after_train", action="store_true", default=False)
    parser.add_argument("--use_karras_samplers", action="store_true", default=False)
    parser.add_argument("--atol", type=float, default=1e-5, help="absolute tolerance error")
    parser.add_argument("--rtol", type=float, default=1e-5, help="absolute tolerance error")
    parser.add_argument("--method", type=str, default="dopri5", help="solver_method", choices=["dopri5", "dopri8", "adaptive_heun", "bosh3", "euler", "midpoint", "rk4", "heun", "multistep", "stochastic", "dpm"])
    parser.add_argument("--step_size", type=float, default=0.01, help="step_size")
    parser.add_argument("--perturb", action="store_true", default=False)
    parser.add_argument("--num_process_per_node", type=int, default=1, help="number of gpus")
    parser.add_argument("--epoch_id", type=int, default=1000)
    parser.add_argument("--master_address", type=str, default="127.0.0.1", help="address for master")
    parser.add_argument("--master_port", type=str, default="6000", help="port for master")
    parser.add_argument("--local_rank", type=int, default=0, help="rank of process in the node")
    args = parser.parse_args()
    accelerator = None
    train(args)
    if dist.is_initialized():
        dist.destroy_process_group()  # Destroy existing process group
    if args.test_after_train:
        init_processes(0, args.num_process_per_node, sample_and_test, args)
