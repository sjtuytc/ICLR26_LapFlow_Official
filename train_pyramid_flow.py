# ---------------------------------------------------------------
# Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
#
# This work is licensed under the NVIDIA Source Code License
# for Denoising Diffusion GAN. To view a copy of this license, see the LICENSE file.
# ---------------------------------------------------------------

import argparse
import os
import hashlib
from time import time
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
from copy import deepcopy
from models.DiT import create_network
import torch.distributed as dist
from test_flow_latent import sample_from_model
from diffusers.models import AutoencoderKL
from collections import OrderedDict
from multiscale_utils.sampling_utils import DataSampler

# faster training
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def generate_run_id(exp_name):
    # https://stackoverflow.com/questions/16008670/how-to-hash-a-string-into-8-digits
    return str(int(hashlib.sha256(exp_name.encode('utf-8')).hexdigest(), 16) % 10 ** 8)
 
def requires_grad(model, flag=True):
    """
    Set requires_grad flag for all parameters in a model.
    """
    for p in model.parameters():
        p.requires_grad = flag
 

@torch.no_grad()
def update_ema(ema_model, model, decay=0.9999):
    """
    Step the EMA model towards the current model.
    """
    ema_params = OrderedDict(ema_model.named_parameters())
    model_params = OrderedDict(model.named_parameters())
 
    for name, param in model_params.items():
        # TODO: Consider applying only to params that require_grad to avoid small numerical changes of pos_embed
        ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)

# %%
def train(args):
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
    print('Device:', device)

    batch_size = args.batch_size
    start_times = args.start_times
    num_stages = len(start_times)

    dataset = get_dataset(args)
    data_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=not args.overfit_exp,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )
    
    args.num_levels = num_stages
    models = create_network(args)
    for i in range(num_stages):
        models[i].to(device, dtype=dtype)
    if not args.image_space:
        vae = AutoencoderKL.from_pretrained(args.pretrained_autoencoder_ckpt).to(device, dtype=dtype)
        vae = vae.eval()
        vae.train = False
        for param in vae.parameters():
            param.requires_grad = False

    optimizers = [optim.AdamW(models[i].parameters(), lr=args.lr, weight_decay=0.0) for i in range(num_stages)]
    lr_schedulers = [torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.num_epoch, eta_min=1e-5) for optimizer in optimizers]

    prepared_items = accelerator.prepare(data_loader, *models, *lr_schedulers, *optimizers)
    data_loader = prepared_items[0]
    models = prepared_items[1:1+num_stages]
    lr_schedulers = prepared_items[1+num_stages:1+num_stages+num_stages]
    optimizers = prepared_items[1+num_stages+num_stages:]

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
            accelerator.init_trackers(project_name="pmolodyk_debug", init_kwargs=init_kwargs)
    accelerator.print("Exp path:", exp_path)
    accelerator.print("Args:", args)

    if args.resume or os.path.exists(os.path.join(exp_path, "content_0.pth")):
        # Load both rotating checkpoints, load latest.
        checkpoint_file_0 = os.path.join(exp_path, "content_0.pth")
        checkpoint_0 = torch.load(checkpoint_file_0, map_location=device)
        try:
            checkpoint_file_1 = os.path.join(exp_path, "content_1.pth")
            checkpoint_1 = torch.load(checkpoint_file_1, map_location=device)
        except:
            checkpoint_1 = None

        if checkpoint_1 is None or checkpoint_0["epoch"] > checkpoint_1["epoch"]:
            checkpoint = checkpoint_0
        else:
            checkpoint = checkpoint_1
        init_epoch = checkpoint["epoch"]
        epoch = init_epoch
        # load G
        for stage_number in range(num_stages):
            models[stage_number].load_state_dict(checkpoint[f"model_dict_{stage_number}"])
            optimizers[stage_number].load_state_dict(checkpoint[f"optimizer_{stage_number}"])
            lr_schedulers[stage_number].load_state_dict(checkpoint[f"scheduler_{stage_number}"])
        global_step = checkpoint["global_step"]
        print('Global step:', global_step)

        accelerator.print("=> resume checkpoint (epoch {})".format(checkpoint["epoch"]))
        del checkpoint
        del checkpoint_0
        del checkpoint_1

    elif args.model_ckpt and os.path.exists(os.path.join(exp_path, args.model_ckpt)):
        raise ValueError("Temporarily not supported")
    else:
        global_step, epoch, init_epoch = 0, 0, 0

    log_steps = 0
    report_dict = {}
    start_time = time()

    if args.overfit_exp:
        x_overfit, y_overfit = next(iter(data_loader))
        x_overfit = x_overfit[0].repeat(batch_size, 1, 1, 1)
        y_overfit = y_overfit[0].repeat(batch_size)

    start_times = args.start_times
    num_stages = len(start_times)
    data_sampler = DataSampler(num_stages=num_stages,
                              scale_factor=2,
                              start_times=start_times,
                              image_size=args.image_size//args.f,
                              num_channels=args.num_in_channels)

    for epoch in range(init_epoch, args.num_epoch + 1):
        for iteration, (x, y) in enumerate(data_loader):
            x_0 = x.to(device, dtype=dtype, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if args.overfit_exp:
                x_0, y = x_overfit, y_overfit
            if args.image_space:
                z_0 = x_0
            else:
                z_0 = vae.encode(x_0).latent_dist.sample().mul_(args.scale_factor)
            
            if accelerator.is_main_process and iteration == 0:
                if epoch % args.plot_every == 0:
                    with torch.no_grad():
                        torch.manual_seed(0)
                        sample_num = min([4, len(y)])
                        args.compute_nfe, args.cfg_scale = False, 0.0
                        fake_sample_w_o_cfg = data_sampler.generate(models, batch_size=sample_num) # sample_from_model(model, rand, {"y": class_sample}, args)[-1]
                        if args.image_space:
                            fake_image = fake_sample_w_o_cfg
                        else:
                            fake_image = vae.decode(fake_sample_w_o_cfg / args.scale_factor).sample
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
                        }

                        for stage_number in range(num_stages):
                            content[f'model_dict_{stage_number}'] = models[stage_number].state_dict()
                            content[f'optimizer_{stage_number}'] = optimizers[stage_number].state_dict()
                            content[f'scheduler_{stage_number}'] = lr_schedulers[stage_number].state_dict()

                        torch.save(content, os.path.join(exp_path, f"content_{epoch%2}.pth"))

                if epoch % args.save_ckpt_every == 0:
                    content = {
                            "epoch": epoch + 1,
                            "global_step": global_step,
                            "args": args,
                        }

                    for stage_number in range(num_stages):
                        content[f'model_dict_{stage_number}'] = models[stage_number].state_dict()
                        content[f'optimizer_{stage_number}'] = optimizers[stage_number].state_dict()
                        content[f'scheduler_{stage_number}'] = lr_schedulers[stage_number].state_dict()

                    torch.save(
                        content,
                        os.path.join(exp_path, "model_{}.pth".format(epoch)),
                    )

            # sample stage
            stage = torch.randint(0, num_stages, (1,)).item()
            optimizer = optimizers[stage]
            optimizer.zero_grad()
            z_t, u_t, t = data_sampler.add_pyramid_noise(z_0, stage)
            # estimate velocity
            v_t = models[stage](t.squeeze(), z_t, y)
            loss = F.mse_loss(v_t, u_t)
            accelerator.backward(loss)
            report_dict = {f"loss_{stage}": loss.item(), "epoch": epoch}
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
        if not args.no_lr_decay:
            for lr_scheduler in lr_schedulers:
                lr_scheduler.step()

    if dist.is_initialized():
        dist.destroy_process_group()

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
    # multiscale arguments
    parser.add_argument("--start_times", nargs='+', type=float, default=[0, 0.5], help='start times')

    # sampling arguments
    parser.add_argument("--use_karras_samplers", action="store_true", default=False)
    parser.add_argument("--atol", type=float, default=1e-5, help="absolute tolerance error")
    parser.add_argument("--rtol", type=float, default=1e-5, help="absolute tolerance error")
    parser.add_argument("--method", type=str, default="dopri5", help="solver_method", choices=["dopri5", "dopri8", "adaptive_heun", "bosh3", "euler", "midpoint", "rk4", "heun", "multistep", "stochastic", "dpm"])
    parser.add_argument("--step_size", type=float, default=0.01, help="step_size")
    parser.add_argument("--perturb", action="store_true", default=False)
    args = parser.parse_args()
    train(args)
