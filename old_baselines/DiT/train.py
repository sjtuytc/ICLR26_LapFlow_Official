# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
 
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
 
"""
A minimal training script for DiT using PyTorch DDP.
"""
import torch
# the first flag below was False when we tested this script but True makes A100 training a lot faster:
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torchvision.datasets import ImageFolder
from torchvision.utils import make_grid
from torchvision import transforms
import numpy as np
from collections import OrderedDict
from PIL import Image
from copy import deepcopy
from glob import glob
from time import time
import argparse
import logging
import os
import wandb
from models import DiT_models
from multi_scale_dit_model import MultiScaleDiT_models
from diffusion import create_diffusion
from diffusers.models import AutoencoderKL
from download import find_model
 
 
#################################################################################
#                             Training Helper Functions                         #
#################################################################################
 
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
 
 
def requires_grad(model, flag=True):
    """
    Set requires_grad flag for all parameters in a model.
    """
    for p in model.parameters():
        p.requires_grad = flag
 
 
def cleanup():
    """
    End DDP training.
    """
    dist.destroy_process_group()
 
 
def create_logger(logging_dir):
    """
    Create a logger that writes to a log file and stdout.
    """
    if dist.get_rank() == 0:  # real logger
        logging.basicConfig(
            level=logging.INFO,
            format='[\033[34m%(asctime)s\033[0m] %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S',
            handlers=[logging.StreamHandler(), logging.FileHandler(f"{logging_dir}/log.txt")]
        )
        logger = logging.getLogger(__name__)
    else:  # dummy logger (does nothing)
        logger = logging.getLogger(__name__)
        logger.addHandler(logging.NullHandler())
    return logger
 
 
def initialize_wandb(output_dir, project_name, run_name):
    # Initialize wandb for metrics logging
    wandb_run = wandb.init(
        dir=str(output_dir),
        mode='online',
        project=project_name,
        resume=True,
        name=run_name
    )
    wandb.config.update(
        {
            "output_dir": output_dir,
        }
    )
    return wandb_run
 
 
def center_crop_arr(pil_image, image_size):
    """
    Center cropping implementation from ADM.
    https://github.com/openai/guided-diffusion/blob/8fb3ad9197f16bbc40620447b2742e13458d2831/guided_diffusion/image_datasets.py#L126
    """
    while min(*pil_image.size) >= 2 * image_size:
        pil_image = pil_image.resize(
            tuple(x // 2 for x in pil_image.size), resample=Image.BOX
        )
 
    scale = image_size / min(*pil_image.size)
    pil_image = pil_image.resize(
        tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC
    )
 
    arr = np.array(pil_image)
    crop_y = (arr.shape[0] - image_size) // 2
    crop_x = (arr.shape[1] - image_size) // 2
    return Image.fromarray(arr[crop_y: crop_y + image_size, crop_x: crop_x + image_size])
 
 
#################################################################################
#                                  Training Loop                                #
#################################################################################
 
def main(args):
    """
    Trains a new DiT model.
    """
    # Sanity check and argument preparations
    assert torch.cuda.is_available(), "Training currently requires at least one GPU."
    if args.use_multi_scale:
        assert args.model in MultiScaleDiT_models, "Should chooce a multi-scale DiT when opening use_multi_scale."
    args.patch_nums = [8, 16, 32] if args.use_multi_scale else None
 
    # Setup DDP:
    if not args.single_card:
        dist.init_process_group("nccl")
        assert args.global_batch_size % dist.get_world_size() == 0, f"Batch size must be divisible by world size."
        rank = dist.get_rank()
        device = rank % torch.cuda.device_count()
        seed = args.global_seed * dist.get_world_size() + rank
        torch.manual_seed(seed)
        torch.cuda.set_device(device)
        print(f"Starting rank={rank}, seed={seed}, world_size={dist.get_world_size()}.")
    else:
        device = "cuda"
 
    wandb_run = None
    # Setup an experiment folder:
    if not args.single_card:
        if rank == 0:
            os.makedirs(args.results_dir, exist_ok=True)  # Make results folder (holds all experiment subfolders)
            experiment_index = len(glob(f"{args.results_dir}/*"))
            model_string_name = args.model.replace("/", "-")  # e.g., DiT-XL/2 --> DiT-XL-2 (for naming folders)
            experiment_dir = f"{args.results_dir}/{experiment_index:03d}-{model_string_name}"  # Create an experiment folder
            checkpoint_dir = f"{experiment_dir}/checkpoints"  # Stores saved model checkpoints
            os.makedirs(checkpoint_dir, exist_ok=True)
            logger = create_logger(experiment_dir)
            logger.info(f"Experiment directory created at {experiment_dir}")
 
            # Setup wandb
            if args.use_wandb:
                wandb_dir = os.path.join(experiment_dir, 'wandb')
                os.makedirs(wandb_dir, exist_ok=True)
                wandb_run = initialize_wandb(wandb_dir, project_name="multidim_diffusion", run_name=f"{experiment_index:03d}-{model_string_name}")
        else:
            logger = create_logger(None)
    else:
        logger = logging.getLogger("dummy_logger")
        logger.info = print
        os.makedirs(args.results_dir, exist_ok=True)  # Make results folder (holds all experiment subfolders)
        experiment_index = len(glob(f"{args.results_dir}/*"))
        model_string_name = args.model.replace("/", "-")  # e.g., DiT-XL/2 --> DiT-XL-2 (for naming folders)
        experiment_dir = f"{args.results_dir}/{experiment_index:03d}-{model_string_name}"  # Create an experiment folder
        checkpoint_dir = f"{experiment_dir}/checkpoints"  # Stores saved model checkpoints
        os.makedirs(checkpoint_dir, exist_ok=True)
        if args.use_wandb:
            wandb_dir = os.path.join(experiment_dir, 'wandb')
            os.makedirs(wandb_dir, exist_ok=True)
            wandb_run = initialize_wandb(wandb_dir, project_name="multidim_diffusion", run_name=f"{experiment_index:03d}-{model_string_name}")
 
    # Create model:
    assert args.image_size % 8 == 0, "Image size must be divisible by 8 (for the VAE encoder)."
    latent_size = args.image_size // 8
    additional_model_kwargs = dict(patch_nums=args.patch_nums) if args.use_multi_scale else dict()
    model = model_factories[args.model](
        input_size=latent_size,
        num_classes=args.num_classes,
        in_channels=16 if args.use_cosmos else 4,  # hard coded in channels
        **additional_model_kwargs
    )
    
    # load model
    if len(args.load_pretrained) > 0:
        state_dict = find_model(args.load_pretrained)
        model.load_state_dict(state_dict)
        logger.info(f"Loaded model from {args.load_pretrained}")
 
    # Note that parameter initialization is done within the DiT constructor
    ema = deepcopy(model).to(device)  # Create an EMA of the model for use after training
    requires_grad(ema, False)
    if not args.single_card:
        model = DDP(model.to(device), device_ids=[rank])
    else:
        model = model.to(device)
    diffusion = create_diffusion(timestep_respacing="", use_multi_scale=args.use_multi_scale,
                                 patch_nums=args.patch_nums)  # default: 1000 steps, linear noise schedule
    if args.use_cosmos:
        from cosmos_tokenizer.image_lib import ImageTokenizer
        model_name = "Cosmos-Tokenizer-CI8x8"
        vae_encoder = ImageTokenizer(checkpoint_enc=f'pretrained_ckpts/{model_name}/encoder.jit').to(device)
        vae_decoder = ImageTokenizer(checkpoint_dec=f'pretrained_ckpts/{model_name}/decoder.jit').to(device)
    else:
        vae = AutoencoderKL.from_pretrained(f"stabilityai/sd-vae-ft-{args.vae}").to(device)
        logger.info(f"VAE Parameters: {sum(p.numel() for p in vae.parameters()):,}")    
    logger.info(f"DiT Parameters: {sum(p.numel() for p in model.parameters()):,}")
 
    if args.single_card or rank == 0:
        # Choose parameters for logging image samples
        torch.manual_seed(5)
        if args.num_classes == 100:
            sample_class_labels = [0, 4, 5, 59, 71, 24, 88, 28]
        elif args.num_classes == 10:
            sample_class_labels = [0, 1, 2, 3, 4, 5, 6, 7]
        else:
            raise RuntimeError("Unsupported number of classes.")
        sample_n = len(sample_class_labels)
        in_channel = 16 if args.use_cosmos else 4
        sample_z = torch.randn(sample_n, in_channel, latent_size, latent_size, device=device)
        sample_y = torch.tensor(sample_class_labels, device=device)
        # Setup classifier-free guidance:
        sample_z = torch.cat([sample_z, sample_z], 0)
        y_null = torch.tensor([args.num_classes] * sample_n, device=device)
        sample_y = torch.cat([sample_y, y_null], 0)
        sample_model_kwargs = dict(y=sample_y, cfg_scale=4.0)
    if not args.single_card:
        dist.barrier()
 
    # Setup optimizer (we used default Adam betas=(0.9, 0.999) and a constant learning rate of 1e-4 in our paper):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0)
 
    # Setup data:
    transform = transforms.Compose([
        transforms.Lambda(lambda pil_image: center_crop_arr(pil_image, args.image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True)
    ])
    dataset = ImageFolder(args.data_path, transform=transform)
    sampler = DistributedSampler(
        dataset,
        num_replicas=dist.get_world_size() if not args.single_card else 1,
        rank=rank if not args.single_card else 0,
        shuffle=True,
        seed=args.global_seed
    )
    loader = DataLoader(
        dataset,
        batch_size=int(args.global_batch_size // dist.get_world_size()) if not args.single_card else args.global_batch_size,
        shuffle=False,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True
    )
    logger.info(f"Dataset contains {len(dataset):,} images ({args.data_path})")
 
    # Prepare models for training:
    model_module = model.module if not args.single_card else model
    update_ema(ema, model_module, decay=0)  # Ensure EMA is initialized with synced weights
    model.train()  # important! This enables embedding dropout for classifier-free guidance
    ema.eval()  # EMA model should always be in eval mode
 
    # Variables for monitoring/logging purposes:
    train_steps = 0
    log_steps = 0
    running_losses = dict()
    start_time = time()
 
    logger.info(f"Training for {args.epochs} epochs...")
    for epoch in range(args.epochs):
        step_log = dict()
        sampler.set_epoch(epoch)
        logger.info(f"Beginning epoch {epoch}...")
        for counter, (x, y) in enumerate(loader):
            x = x.to(device)
            y = y.to(device)
            with torch.no_grad():
                # Map input images to latent space + normalize latents:
                if args.use_cosmos:
                    (latent, ) = vae_encoder.encode(x)
                    x = latent.mul_(0.18215)
                else:
                    x = vae.encode(x).latent_dist.sample().mul_(0.18215)
            t = torch.randint(0, diffusion.num_timesteps, (x.shape[0],), device=device)
            model_kwargs = dict(y=y)
            loss_dict = diffusion.training_losses(model, x, t, model_kwargs)
            loss = loss_dict["loss"].mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            update_ema(ema, model_module)
 
            # Log loss values:
            for loss_name, loss_vector in loss_dict.items():
                if loss_name not in running_losses:
                    running_losses[loss_name] = 0
                running_losses[loss_name] += loss_vector.mean().item()
 
            log_steps += 1
            train_steps += 1
            if train_steps % args.log_every == 1:
                # Measure training speed:
                torch.cuda.synchronize()
                end_time = time()
                steps_per_sec = log_steps / (end_time - start_time)
                average_losses = dict()
                for loss_name, loss_value in running_losses.items():
                    if not args.single_card:
                        avg_val = torch.tensor(loss_value / log_steps, device=device)
                        dist.all_reduce(avg_val, op=dist.ReduceOp.SUM)
                        avg_val = avg_val.item() / dist.get_world_size()
                    else:
                        avg_val = torch.tensor(loss_value / log_steps, device=device).item()
                    
                    average_losses[loss_name] = avg_val
 
                logger.info(f"(step={train_steps:07d}) Train Loss: {average_losses.get('loss', 0):.4f}, MSE Loss: {average_losses.get('mse_loss', 0):.4f}, VB Loss: {average_losses.get('vb_loss', 0):.4f}, Train Steps/Sec: {steps_per_sec:.2f}")
                # Reset monitoring variables:
                running_losses = dict()
                log_steps = 0
                start_time = time()
                if not args.single_card and rank == 0:
                    step_log = {
                        'steps_per_sec': steps_per_sec,
                        'epoch': epoch
                    }
                    # Patch for compatibility with baseline
                    step_log.update(average_losses)
                else:
                    step_log = {
                        'steps_per_sec': steps_per_sec,
                        'epoch': epoch
                    }
                    # Patch for compatibility with baseline
                    step_log.update(average_losses)
                    
            
            # Log Image samples
            if wandb_run is not None and train_steps % args.sample_every == 1:
                if not args.single_card:
                    if rank == 0:
                        logger.info("Generating samples...")
                        # Sample images:
                        samples = diffusion.p_sample_loop(ema.forward_with_cfg, sample_z.shape, sample_z, clip_denoised=False, model_kwargs=sample_model_kwargs, progress=False, device=device)
                        samples, _ = samples.chunk(2, dim=0)  # Remove null class samples
                        if args.use_cosmos:
                            samples = vae_decoder.decode(samples.to(torch.bfloat16) / 0.18215)
                        else:
                            samples = vae.decode(samples / 0.18215).sample
 
                        # Borrowed from torchvision.utils.save_image
                        grid = make_grid(samples, nrow=4, normalize=True, value_range=(-1, 1))
                        ndarr = grid.mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).to("cpu", torch.uint8).numpy()
                        step_log.update({'samples' : [wandb.Image(Image.fromarray(ndarr), caption="Generated Samples")]})
                        logger.info("Samples generated.")
                    dist.barrier()
                else:  # debug mode
                    # Sample images:
                    samples = diffusion.p_sample_loop(
                        ema.forward_with_cfg, sample_z.shape, sample_z, clip_denoised=False, model_kwargs=sample_model_kwargs, progress=False, device=device)
                    samples, _ = samples.chunk(2, dim=0)  # Remove null class samples
                    if args.use_cosmos:
                        samples = vae_decoder.decode(samples.to(torch.bfloat16) / 0.18215)
                    else:
                        samples = vae.decode(samples / 0.18215).sample
 
                    # Borrowed from torchvision.utils.save_image
                    grid = make_grid(samples, nrow=4, normalize=True, value_range=(-1, 1))
                    ndarr = grid.mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).to("cpu", torch.uint8).numpy()
                    step_log.update({'samples' : [wandb.Image(Image.fromarray(ndarr), caption="Generated Samples")]})
                    print('Samples generated.')
            # Log to wandb
            if wandb_run is not None and len(step_log) > 0:
                if not args.single_card:
                    if rank == 0:
                        wandb_run.log(step_log, step=train_steps)
                        logger.info("Samples logged into wandb.")
                    dist.barrier()
                else:
                    wandb.log(step_log, step=train_steps)
                    print('logged')
                step_log = dict()
 
            # Save DiT checkpoint:
            if train_steps % args.ckpt_every == 0:
                if not args.single_card and rank == 0:
                    checkpoint = {
                        "model": model_module.state_dict(),
                        "ema": ema.state_dict(),
                        "opt": opt.state_dict(),
                        "args": args
                    }
                    checkpoint_path = f"{checkpoint_dir}/{train_steps:07d}.pt"
                    torch.save(checkpoint, checkpoint_path)
                    logger.info(f"Saved checkpoint to {checkpoint_path}")
                if not args.single_card:
                    dist.barrier()
 
    model.eval()  # important! This disables randomized embedding dropout
    # do any sampling/FID calculation/etc. with ema (or model) in eval mode ...
 
    logger.info("Done!")
    cleanup()
 
 
if __name__ == "__main__":
    # Default args here will train DiT-XL/2 with the hyperparameters we used in our paper (except training iters).
    model_factories = {**DiT_models, **MultiScaleDiT_models}
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=str, required=True)
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--load_pretrained", type=str, default="")
    parser.add_argument("--model", type=str, choices=list(model_factories.keys()), required=True)
    parser.add_argument("--image-size", type=int, choices=[256, 512], default=256)
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=1400)
    parser.add_argument("--global-batch-size", type=int, default=256)
    parser.add_argument("--global-seed", type=int, default=0)
    parser.add_argument("--vae", type=str, choices=["ema", "mse"], default="ema")  # Choice doesn't affect training
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--ckpt-every", type=int, default=50_000)
    parser.add_argument("--sample-every", type=int, default=1000)
    parser.add_argument("--single-card", action="store_true", help="Run on a single GPU")
    parser.add_argument("--use-multi-scale", action="store_true", help="Use a multi-scale DiT")
    parser.add_argument("--use-wandb", action="store_true", help="Log run to wandb")
    parser.add_argument("--use-cosmos", action="store_true", help="Use COsmos tokenizer")
    args = parser.parse_args()
    main(args)
 