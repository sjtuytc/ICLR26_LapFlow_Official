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
import random
import torch.nn.functional as F
import torch.optim as optim
import torchvision
from copy import deepcopy
from accelerate import Accelerator, DistributedDataParallelKwargs
from accelerate.utils import set_seed
from datasets_prep import get_dataset
from models import VQ_models
from models import create_network as single_scale_create_network
from models.MultiScaleDiT import create_network as multi_scale_create_network
from torchdiffeq import odeint_adjoint as odeint
from train_flow_latent import get_weight, generate_run_id
from torch import nn
from sampler.ours_sample import ours_sample_from_model, generate_xt_and_u, down, up, sample_logit_normal, safe_load_model
from sampler.lfm_sample import lfm_run_sampling
from sampler.random_util import DeterministicGenerator
from ddp_utils import init_processes
import torch.distributed as dist
from collections import OrderedDict
import torchvision.transforms as transforms
import os

# faster training
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
os.environ['WANDB_INIT_TIMEOUT'] = '600'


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
        
        
def train(args):
    global accelerator
    from diffusers.models import AutoencoderKL
    assert torch.cuda.is_available(), "Training currently requires at least one GPU."

    # Setup accelerator:
    if not args.use_mot:
        additional_kwargs = {}
    else:
        additional_kwargs = {"kwargs_handlers": [DistributedDataParallelKwargs(find_unused_parameters=True)]}  # temporal workaround
    if not args.close_wandb:
        accelerator = Accelerator(log_with="wandb", **additional_kwargs)
    else:
        accelerator = Accelerator(**additional_kwargs)
    device = accelerator.device
    dtype = torch.float32
    set_seed(args.seed + accelerator.process_index)
    resizer = transforms.Resize((256, 256))
    batch_size = args.batch_size

    dataset = get_dataset(args)
    if args.overfit_exp:
        use_shuffle = False
    else:
        use_shuffle = True
    data_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=use_shuffle,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )
    exp = args.exp if args.use_mot else args.exp + f"_scale_{args.scale_selector}"
    parent_dir = "./saved_info/latent_flow/{}".format(args.dataset)
    exp_path = os.path.join(parent_dir, exp)
    prev_models = []
    if args.use_mot:            
        image_res_largest = args.image_size // args.f
        if args.num_levels == 3:
            args.input_size = [image_res_largest, image_res_largest // 2, image_res_largest // 4]
        else:
            args.input_size = [image_res_largest, image_res_largest // 2]
        training_model = multi_scale_create_network(args).to(device, dtype=dtype)
        scale_selector = 0
    else:
        scale_selector = args.scale_selector
        if args.num_levels == 2:
            if scale_selector == args.num_levels - 1:  # training smallest scale
                if not args.use_lfm:
                    args.image_size = args.image_size // 2**(args.num_levels - 1)
                training_model = single_scale_create_network(args).to(device, dtype=dtype)
            else:
                if args.model_1_path is not None:
                    smallest_model_path = os.path.join(parent_dir, args.model_1_path)
                else:
                    smallest_model_exp_path = os.path.join(parent_dir, args.exp + f"_scale_{scale_selector + 1}")
                    smallest_model_path = os.path.join(smallest_model_exp_path, f"model_best.pth")
                if not os.path.exists(smallest_model_path) and args.model_1_path is None:
                    smallest_model_path = os.path.join(smallest_model_exp_path, f"content.pth")
                smallest_scale_ckpt = torch.load(smallest_model_path, map_location=device)[f'model_dict']
                for key in list(smallest_scale_ckpt.keys()):
                    if key.startswith("module."):
                        smallest_scale_ckpt[key[7:]] = smallest_scale_ckpt.pop(key)
                args.image_size = args.image_size // 2
                smallest_model = single_scale_create_network(args).to(device)
                smallest_model.load_state_dict(smallest_scale_ckpt, strict=True)
                smallest_model.eval()
                for param in smallest_model.parameters():
                    param.requires_grad = False
                args.image_size = args.image_size * 2
                image_res_largest = args.image_size // args.f
                args.input_size = [image_res_largest, image_res_largest // 2]
                training_model = multi_scale_create_network(args).to(device, dtype=dtype)
                prev_models = [smallest_model]
        else:
            assert args.num_levels == 3, "Only support 2 or 3 levels for now"
            assert not args.use_lfm, "LFM is not supported for 3 levels"
            assert args.model_1_path is None, "model_1_path is not supported for 3 levels"
            if scale_selector == 2:  # training smallest scale
                args.image_size = args.image_size // 4
                training_model = single_scale_create_network(args).to(device, dtype=dtype)
            elif scale_selector == 1:
                args.image_size = args.image_size // 4
                model_scale_2 = single_scale_create_network(args).to(device, dtype=dtype)
                model_2_path = os.path.join(parent_dir, args.exp + f"_scale_2", f"content.pth")
                model_scale_2_ckpt = torch.load(model_2_path, map_location=device)['model_dict'] 
                model_scale_2 = safe_load_model(model_scale_2, model_scale_2_ckpt)
                args.image_size = args.image_size * 4
                image_res_largest = args.image_size // args.f
                args.input_size = [image_res_largest // 2, image_res_largest // 4]
                training_model = multi_scale_create_network(args).to(device, dtype=dtype)
                prev_models = [model_scale_2]
            else:
                args.image_size = args.image_size // 4
                model_scale_2 = single_scale_create_network(args).to(device, dtype=dtype)
                model_2_path = os.path.join(parent_dir, args.exp + f"_scale_2", f"content.pth")
                model_scale_2_ckpt = torch.load(model_2_path, map_location=device)['model_dict'] 
                model_scale_2 = safe_load_model(model_scale_2, model_scale_2_ckpt)
                args.image_size = args.image_size * 4
                image_res_largest = args.image_size // args.f
                args.input_size = [image_res_largest // 2, image_res_largest // 4]
                model_scale_1 = multi_scale_create_network(args).to(device, dtype=dtype)
                model_1_path = os.path.join(parent_dir, args.exp + f"_scale_1", f"content.pth")
                model_scale_1_ckpt = torch.load(model_1_path, map_location=device)['model_dict']
                model_scale_1 = safe_load_model(model_scale_1, model_scale_1_ckpt)
                args.input_size = [image_res_largest, image_res_largest // 2, image_res_largest // 4]
                training_model = multi_scale_create_network(args).to(device, dtype=dtype)
                prev_models = [model_scale_1, model_scale_2]
    
    if args.use_grad_checkpointing and "DiT" in args.model_type:
        training_model.set_gradient_checkpointing()

    if args.use_flexvar_vae:
        flex_vae_path = "saved_info/FlexVAE.pth"
        vae_local = VQ_models['VQ-16'](codebook_size=8912, codebook_embed_dim=32)
        vae_local.eval()
        [p.requires_grad_(False) for p in vae_local.parameters()]
        vae_local.load_state_dict(torch.load(flex_vae_path, map_location='cpu')['model'], strict=True)
        vae_local = vae_local.to(device)
    elif args.cosmos:
        from cosmos_tokenizer.image_lib import ImageTokenizer
        model_name = "Cosmos-0.1-Tokenizer-CI8x8"
        vae_encoder = ImageTokenizer(checkpoint_enc=f'saved_info/{model_name}/encoder.jit').to(device)
        vae_decoder = ImageTokenizer(checkpoint_dec=f'saved_info/{model_name}/decoder.jit').to(device)
    else:
        first_stage_model = AutoencoderKL.from_pretrained(args.pretrained_autoencoder_ckpt).to(device, dtype=dtype)
        first_stage_model = first_stage_model.eval()
        first_stage_model.train = False
        for param in first_stage_model.parameters():
            param.requires_grad = False
        accelerator.print("AutoKL size: {:.3f}MB".format(get_weight(first_stage_model)))
    total_weights = sum([get_weight(model) for model in [training_model]])
    accelerator.print("Training model size: {:.3f}MB".format(total_weights))
    if args.use_origin_adm:
        optimizer = optim.Adam(training_model.parameters(), lr=args.lr, weight_decay=0.0)
    else:
        optimizer = optim.AdamW(training_model.parameters(), lr=args.lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.num_epoch, eta_min=args.lr_scheduler_min)

    if accelerator.is_main_process:
        if not os.path.exists(exp_path):
            os.makedirs(exp_path)
            config_dict = vars(args)
            OmegaConf.save(config_dict, os.path.join(exp_path, "config.yaml"))
        if not args.close_wandb:
            wandb_options = {"name": exp}
            wandb_options['id'] = generate_run_id(exp)
            wandb_options['resume'] = "allow"
            init_kwargs = {"wandb": wandb_options}
            accelerator.init_trackers(project_name="multidim_diffusion", init_kwargs=init_kwargs)
    accelerator.print("Exp path:", exp_path)

    checkpoint_file = os.path.join(exp_path, f"content.pth")
    if args.resume or os.path.exists(checkpoint_file):
        checkpoint = torch.load(checkpoint_file, map_location=device)
        init_epoch = checkpoint["epoch"]
        epoch = init_epoch
        training_model.load_state_dict(checkpoint[f"model_dict"])  
        optimizer.load_state_dict(checkpoint[f"optimizer_dict"])
        scheduler.load_state_dict(checkpoint[f"scheduler_dict"])
        global_step = checkpoint["global_step"]
        accelerator.print("=> resume checkpoint (epoch {})".format(checkpoint["epoch"]))
        del checkpoint

    elif args.model_ckpt and os.path.exists(os.path.join(exp_path, args.model_ckpt)):
        raise NotImplementedError("Load from ckpt is not supported now")
    else:
        global_step, epoch, init_epoch = 0, 0, 0

    if args.fix_lr_scheduler_bug:
        data_loader, training_model, optimizer = accelerator.prepare(data_loader, training_model, optimizer)
    else:
        data_loader, training_model, optimizer, scheduler = accelerator.prepare(data_loader, training_model, optimizer, scheduler)

    if args.use_ema:
        if isinstance(training_model, torch.nn.DataParallel) or isinstance(training_model, torch.nn.parallel.DistributedDataParallel):
            training_model_module = training_model.module
        else:
            training_model_module = training_model
        ema = deepcopy(training_model_module).to(device, dtype=dtype)
        for param in ema.parameters():
            param.requires_grad = False
        update_ema(ema, training_model_module, decay=0)
        training_model.train()
        ema.eval()

    use_label = True # only support use label for now
    is_latent_data = True if "latent" in args.dataset else False
    log_steps = 0
    report_dict = {}
    start_time = time()
    
    if args.overfit_exp:
        x_overfit, y_overfit = dataset[0]
        x_overfit = x_overfit.repeat(batch_size, 1, 1, 1)
        if type(y_overfit) == int:
            y_overfit = torch.tensor(y_overfit)
        y_overfit = y_overfit.repeat(batch_size)

    best_epoch_loss, train_epoch_loss, fixed_rand = 10000000.0, 10000000.0, None
    for epoch in range(init_epoch, args.num_epoch + 1):
        for iteration, (x, y) in enumerate(data_loader):
            if args.overfit_exp:
                x, y = x_overfit, y_overfit
            x_1_data = x.to(device, dtype=dtype, non_blocking=True)
            y = None if not use_label else y.to(device, non_blocking=True)
            training_model.zero_grad()
            if args.image_space:
                z_1_data = x_1_data
            elif is_latent_data:
                z_1_data = x_1_data * args.scale_factor
            elif args.use_flexvar_vae:
                z_1_data = vae_local.encode_conti(x_1_data).mul_(args.scale_factor)
            elif args.cosmos:
                (latent, ) = vae_encoder.encode(x_1_data)
                z_1_data = latent.mul_(args.scale_factor).to(device, dtype=dtype)
            else:
                z_1_data = first_stage_model.encode(x_1_data).latent_dist.sample().mul_(args.scale_factor)
            
            if accelerator.is_main_process and iteration == 0:
                if epoch % args.plot_every == 0:
                    with torch.no_grad():
                        sample_num = min([z_1_data.shape[0], 8])
                        if 'imagenet' in args.dataset:
                            rand = torch.randn_like(z_1_data)[:sample_num]
                        elif not args.deterministic:
                            torch.manual_seed(0)
                            rand = torch.randn_like(z_1_data)[:sample_num]
                        elif fixed_rand is None:
                            rand = fixed_rand = torch.randn_like(z_1_data)[:sample_num]
                        else:
                            rand = fixed_rand
                        if y is not None:
                            if sample_num > args.num_classes: # used in Celeb
                                class_sample = torch.randint(0, args.num_classes, size=(sample_num,), device=device)
                            else:
                                class_sample = torch.arange(0, sample_num).to(device)
                        else:
                            class_sample = None
                        args.compute_nfe, args.cfg_scale = False, 0.0
                        if isinstance(training_model, torch.nn.DataParallel) or isinstance(training_model, torch.nn.parallel.DistributedDataParallel):
                            training_model_module = training_model.module
                        else:
                            training_model_module = training_model
                        sample_model = ema if args.use_ema else training_model_module
                        sample_models_allscale = [sample_model] + prev_models
                        if args.use_mot:
                            scale_selector = 0
                        fake_sample_w_o_cfg = ours_sample_from_model(sample_models_allscale, scale_selector, rand, {"y": class_sample}, args, use_lfm=args.use_lfm)
                        if args.num_classes > 1:  # only open CFG when there are more than one class
                            # TODO: set label_dropout here to be more rigorous
                            args.cfg_scale = 1.5  # open cfg
                            rand = torch.cat([rand, rand], 0)
                            y_null = torch.tensor([args.num_classes] * sample_num, device=device)
                            class_sample = torch.cat([class_sample, y_null], 0)
                            model_kwargs = dict(y=class_sample, cfg_scale=args.cfg_scale)
                            fake_sample_cfg = ours_sample_from_model(sample_models_allscale, scale_selector, rand, model_kwargs, args, use_lfm=args.use_lfm)[-1]
                            fake_sample_cfg, _ = fake_sample_cfg.chunk(2, dim=0)  # Remove null class samples
                            fake_sample = [torch.cat([fake_sample_w_o_cfg[-1], fake_sample_cfg], dim=0)]
                        else:
                            fake_sample = fake_sample_w_o_cfg
                        if args.image_space:
                            fake_image = fake_sample
                        elif args.use_flexvar_vae:
                            fake_image = []
                            for one_fake_s in fake_sample:
                                quant, _, _ = vae_local.quantize(one_fake_s / args.scale_factor)  # not using scale factor in imagenet?
                                one_fake_image = vae_local.decode(quant)
                                fake_image.append(one_fake_image)
                        else:
                            fake_image = []
                            for one_fake_s in fake_sample:
                                if args.cosmos:
                                    one_fake_image = vae_decoder.decode(one_fake_s.to(torch.bfloat16) / args.scale_factor)
                                else:
                                    one_fake_image = first_stage_model.decode(one_fake_s / args.scale_factor).sample
                                fake_image.append(one_fake_image)
                    if not args.close_wandb:
                        wandb_tracker = accelerator.get_tracker("wandb")  # this would raise error if closed_wandb
                        wandb_tracker.log({"samples": wandb.Image(resizer(fake_image[-1]))}, step=global_step)
                        if len(fake_image) > 1:
                            wandb_tracker.log({"first_stage_samples": wandb.Image(resizer(fake_image[0]))}, step=global_step)
                    # image_save_path = os.path.join(exp_path, "image_epoch_{}.png".format(epoch))
                    # torchvision.utils.save_image(fake_image, image_save_path, normalize=True, value_range=(-1, 1))
                    # accelerator.print(f"Saved image at path {image_save_path}.")
                if isinstance(training_model, torch.nn.DataParallel) or isinstance(training_model, torch.nn.parallel.DistributedDataParallel):
                    training_model_module = training_model.module
                else:
                    training_model_module = training_model
                save_model_state_dict = training_model_module.state_dict() if not args.use_ema else ema.state_dict()
                content = {
                        "epoch": epoch + 1,
                        "global_step": global_step,
                        "args": args,
                        f"model_dict": save_model_state_dict, 
                        "optimizer_dict": optimizer.state_dict(),
                        "scheduler_dict": scheduler.state_dict()
                        }
                if args.save_content and epoch % args.save_content_every == 0:
                    accelerator.print("Saving content.")
                    tmp_path = os.path.join(exp_path, f"content_tmp.pth")
                    content_save_path = os.path.join(exp_path, f"content.pth")
                    torch.save(content, tmp_path)
                    os.replace(tmp_path, content_save_path)

                if train_epoch_loss < best_epoch_loss:
                    best_epoch_loss = train_epoch_loss
                    torch.save(content, os.path.join(exp_path, "model_best.pth"))
                
                if epoch % args.save_ckpt_every == 0:
                    torch.save(content, os.path.join(exp_path, "model_{}.pth".format(epoch)))
                train_epoch_loss = 0.0
            # render and save ckpt ends here    
            if accelerator.is_main_process and iteration == 0 and epoch <= 3 and args.num_levels == 2 and not args.use_mot:  # visualize noise processes
                t = torch.arange(0, 1.2, 0.2).view(-1, 1, 1, 1).to(device)
                duplicated_z1_data = z_1_data[0].repeat(len(t), 1, 1, 1)
                u, x_t, loss_scales, var_scale = generate_xt_and_u(args.time_segments, args.time_seg_small, duplicated_z1_data, t, 0, 
                                                num_levels=args.num_levels, use_lfm=args.use_lfm, args=args, use_bilinear_up=args.bilinear_up)
                if args.path_type == "second_more":
                    x_t = x_t[0]
                else:
                    x_t = x_t[0] + up(x_t[1])
                vis_image = first_stage_model.decode(x_t / args.scale_factor).sample
                noise_prefix = f"path_type_{args.path_type}_noise_use_gvp_{args.use_gvp}_var_{args.noise_var_factor}"
                torchvision.utils.save_image(vis_image, os.path.join(exp_path, noise_prefix + "_scale_0.png"), normalize=True, value_range=(-1, 1))
                u, x_t, loss_scales, var_scale = generate_xt_and_u(args.time_segments, args.time_seg_small, duplicated_z1_data, t, 1, 
                                num_levels=args.num_levels, use_lfm=args.use_lfm, args=args, use_bilinear_up=args.bilinear_up)
                vis_image = first_stage_model.decode(x_t / args.scale_factor).sample
                torchvision.utils.save_image(vis_image, os.path.join(exp_path, noise_prefix + "_scale_1.png"), normalize=True, value_range=(-1, 1))
                print(f"Noise visualization saved at {os.path.join(exp_path, noise_prefix + "_scale_0.png")}")
            # sample t
            t_schedule = 'linear' if not args.use_lognorm_sample else "lognorm"
            t = torch.rand((z_1_data.size(0),), dtype=dtype, device=device)  # in [0, 1]
            if args.use_mot:
                scale_selector = random.randint(0, args.num_levels - 1)
            if args.num_levels == 2:                    
                if scale_selector == 0: # large res trained through [TIME_SEG_SMALL, 1]
                    if t_schedule == "linear":
                        t = args.time_seg_small + t * (1 - args.time_seg_small)
                    else:
                        assert NotImplementedError("Not supported schedulers")
                else: # small res trained throughout the [0, 1]
                    if t_schedule == "lognorm":
                        t = sample_logit_normal(args.lognorm_m, args.lognorm_s, t.shape).to(device)
                    else:
                        t = t
            else:
                assert t_schedule == "linear", "Only linear schedule is supported for now"
                time_segments = [0.0] + args.time_segments[::-1] + [1.0]
                t = time_segments[scale_selector + 1] + t * (1 - time_segments[scale_selector + 1])
            t = t.view(-1, 1, 1, 1)
            u, x_t, loss_scales, var_scale = generate_xt_and_u(args.time_segments, args.time_seg_small, z_1_data, t, scale_selector, 
                                                    num_levels=args.num_levels, use_lfm=args.use_lfm, args=args, use_bilinear_up=args.bilinear_up)
            # estimate velocity
            v = training_model(t.squeeze(), x_t, var_scale=var_scale, y=y)
            report_dict, loss = {}, 0
            if scale_selector < args.num_levels - 1 or args.use_mot:
                for i in range(len(v)):
                    cur_loss = F.mse_loss(v[i], u[i]) * loss_scales[i]
                    report_dict[f"loss_scale_{i}"] = cur_loss.item()
                    loss += cur_loss
                report_dict["epoch"] = epoch
                report_dict["loss"] = loss.item()
            else:
                loss = (u - v).pow(2).mean(dim=(1, 2, 3)).mean() * loss_scales[-1]
                loss = loss.mean()
                report_dict = {"loss": loss.item(), "epoch": epoch}
            train_epoch_loss += loss.item() * len(x)
            loss.backward()
            if not args.no_grad_norm:
                grad_norm_tensor = torch.nn.utils.clip_grad_norm_(training_model.parameters(), max_norm=args.grad_clip_norm)
                report_dict["grad_norm"] = grad_norm_tensor.item()
            report_dict['lr'] = scheduler.get_lr()[0]
            accelerator.log(report_dict, step=global_step)
            optimizer.step()
            if args.use_ema:
                if isinstance(training_model, torch.nn.DataParallel) or isinstance(training_model, torch.nn.parallel.DistributedDataParallel):
                    training_model_module = training_model.module
                else:
                    training_model_module = training_model
                update_ema(ema, training_model_module, decay=args.ema_decay)
            global_step += 1
            log_steps += 1
            if iteration % 100 == 5 or iteration == len(data_loader) - 1:
                if accelerator.is_main_process:
                    # Measure training speed:
                    end_time = time()
                    steps_per_sec = log_steps / (end_time - start_time)
                    accelerator.print(
                        "epoch {} iteration{}, Loss: {}, train epoch loss: {:.4f}, best epoch loss:{:.4f}, Train Steps/Sec: {:.2f}".format(
                            epoch, iteration, loss.item(), train_epoch_loss, best_epoch_loss, steps_per_sec
                        )
                    )
                    # Reset monitoring variables:
                    log_steps = 0
            if iteration >= 50 and args.overfit_exp:  # quick overfit
                break
        # one epoch ends here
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
    parser.add_argument("--scale_factor", type=float, default=0.18215, help="magical number for scaling latents")
    parser.add_argument("--grad_clip_norm", type=float, default=1.0, help="grad clip max norm")
    parser.add_argument("--time_seg_small", type=float, default=0.9, help="two level segments, deprecating")
    parser.add_argument("--time_segments", type=float, nargs='+', default=[0.33, 0.67], help="List of time segments for different levels")
    parser.add_argument("--num_levels", type=int, default=3, help="num levels (scales)")
    parser.add_argument("--scale_selector", type=int, default=0, help="select one scale here")
    parser.add_argument("--num_in_channels", type=int, default=3, help="in channel image")
    parser.add_argument("--num_out_channels", type=int, default=3, help="out channel image")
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
    parser.add_argument("--bilinear_up", action="store_true", default=False)
    parser.add_argument("--cosmos", action="store_true", default=False)

    # training
    parser.add_argument("--run_id", type=str, default="")
    parser.add_argument("--path_type", type=str, default="")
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
    parser.add_argument("--epsilon", type=float, help="to stable training and sampling")

    parser.add_argument("--beta1", type=float, default=0.5, help="beta1 for adam")
    parser.add_argument("--beta2", type=float, default=0.9, help="beta2 for adam")
    parser.add_argument("--no_lr_decay", action="store_true", default=False)

    parser.add_argument("--use_flexvar_vae", action="store_true", default=False, help="use flexVAR vae")
    parser.add_argument("--use_ema", action="store_true", default=False, help="use EMA or not")
    parser.add_argument("--variance_aware", action="store_true", default=False, help="use variance aware training")
    parser.add_argument("--use_mot", action="store_true", default=False, help="use MOT or not")
    parser.add_argument("--ema_decay", type=float, default=0.9, help="decay rate for EMA")
    parser.add_argument("--noise_var_factor", type=float, help="noise var factor")
    parser.add_argument("--save_content", action="store_true", default=False)
    parser.add_argument("--close_wandb", action="store_true", default=False)
    parser.add_argument("--no_grad_norm", action="store_true", default=False)
    parser.add_argument("--image_space", action="store_true", default=False)
    parser.add_argument("--use_lfm", action="store_true", default=False)
    parser.add_argument("--use_mask", action="store_true", default=False)
    parser.add_argument("--use_gvp", action="store_true", default=False)
    parser.add_argument("--deterministic", action="store_true", default=False)
    parser.add_argument("--fix_lr_scheduler_bug", action="store_true", default=False)
    parser.add_argument(
        "--save_content_every",
        type=int,
        default=10,
        help="save content for resuming every x epochs",
    )
    parser.add_argument("--save_ckpt_every", type=int, default=50, help="save ckpt every x epochs")
    parser.add_argument("--plot_every", type=int, default=5, help="plot every x epochs")
    parser.add_argument("--model_1_path", type=str)

    parser.add_argument("--loss_weight_scale_0", type=float, default=1.0, help="step_size")
    parser.add_argument("--loss_weight_scale_1", type=float, default=1.0, help="step_size")
    parser.add_argument("--lognorm_m", type=float, default=0.0, help="step_size")
    parser.add_argument("--lognorm_s", type=float, default=1.0, help="step_size")
    parser.add_argument("--use_lognorm_sample", action="store_true", default=False)
    parser.add_argument('--use_rope', action='store_true')
    # sampling arguments
    parser.add_argument("--lr_scheduler_min", type=float, default=1e-5, help="step_size")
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
