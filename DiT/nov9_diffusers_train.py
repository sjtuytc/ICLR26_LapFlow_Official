import torch
import torch.nn.functional as F
from huggingface_hub import login
login(token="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")
from dataclasses import dataclass
from datasets import load_dataset, load_from_disk
import matplotlib.pyplot as plt
from torchvision import transforms
from PIL import Image
import os
from diffusers import DPMSolverMultistepScheduler
from diffusers_local.dit_transformer2d import DiTTransformer2DModel
from diffusers_local.dit_pipeline import DiTPipeline
from multi_scale_dit_model import MultiScaleDiT
from diffusers.optimization import get_cosine_schedule_with_warmup
from accelerate import Accelerator
from huggingface_hub import HfFolder, Repository, whoami
from tqdm.auto import tqdm
from pathlib import Path
from train import center_crop_arr  # todo: make this into another helper file
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from accelerate.utils import find_executable_batch_size
from diffusers.models import AutoencoderKL
from wandb.integration.diffusers import autolog
from datetime import datetime
import wandb

# CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 accelerate launch --multi_gpu --num_processes=6 nov9_diffusers_train.py


def make_grid(images, rows, cols):
    w, h = images[0].size
    grid = Image.new('RGB', size=(cols*w, rows*h))
    for i, image in enumerate(images):
        grid.paste(image, box=(i%cols*w, i//cols*h))
    return grid


def evaluate(config, epoch, pipeline, global_step):
    # Sample some images from random noise (this is the backward diffusion process).
    # The default pipeline output type is `List[PIL.Image]`
    class_labels = [36,57,80,13,66,34,1,19,14,16,19,11,69,89,40,28]
    assert len(class_labels) == config.eval_batch_size, "The number of class labels should match the batch size"
    # pipeline.transformer.config.out_channels = pipeline.transformer.out_channels
    images = pipeline(generator=torch.manual_seed(config.seed), class_labels=class_labels).images

    # Make a grid out of the images
    image_grid = make_grid(images, rows=4, cols=4)

    # Save the images
    test_dir = os.path.join(config.output_dir, "samples")
    os.makedirs(test_dir, exist_ok=True)
    image_grid.save(f"{test_dir}/{epoch:04d}.png")
    wandb_tracker = accelerator.get_tracker("wandb")
    wandb_tracker.log({"samples": wandb.Image(image_grid)}, step=global_step)


def get_full_repo_name(model_id: str, organization: str = None, token: str = None):
    if token is None:
        token = HfFolder.get_token()
    if organization is None:
        username = whoami(token)["name"]
        return f"{username}/{model_id}"
    else:
        return f"{organization}/{model_id}"

# @find_executable_batch_size(starting_batch_size=128)
def train_loop(batch_size, config):
    # Initialize accelerator and tensorboard logging
    config.train_batch_size = batch_size
    if accelerator.is_main_process:
        if config.push_to_hub:
            repo_name = get_full_repo_name(Path(config.output_dir).name)
            repo = Repository(config.output_dir, clone_from=repo_name)
        elif config.output_dir is not None:
            os.makedirs(config.output_dir, exist_ok=True)
        init_kwargs = {"wandb": {"dir": config.output_dir, "mode": "offline",
                                 "name": config.experiment_name, "resume": True}}
        accelerator.init_trackers(project_name=config.project_name, init_kwargs=init_kwargs)
    
    # Setup data:
    transform = transforms.Compose([
        transforms.Lambda(lambda pil_image: center_crop_arr(pil_image, config.image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True)
    ])
    dataset = ImageFolder(config.data_path, transform=transform)
    # sampler = DistributedSampler(
    #     dataset,
    #     num_replicas=dist.get_world_size() if not args.single_card else 1,
    #     rank=rank if not args.single_card else 0,
    #     shuffle=True,
    #     seed=args.global_seed
    # )
    train_dataloader = DataLoader(
        dataset,
        batch_size=config.train_batch_size,
        shuffle=False,
        # sampler=sampler,
        num_workers=4,
        pin_memory=True,
        drop_last=True
    )

    vae = AutoencoderKL.from_pretrained(f"stabilityai/sd-vae-ft-ema").to(device)
    if config.use_multi_scale:
        model = MultiScaleDiT(
            depth=12,
            patch_size=4,
            hidden_size=32*12,
            num_heads=6,
            in_channels=4,
            ).to(device)
    else:
        model = DiTTransformer2DModel(
            num_layers=12,
            patch_size=4,
            num_attention_heads=6,
            attention_head_dim=32,
            in_channels=4,
            out_channels=8,
        ).to(device)
    print(f"Model has {sum(p.numel() for p in model.parameters() if p.requires_grad)} parameters")
    noise_scheduler = DPMSolverMultistepScheduler(num_train_timesteps=1000)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=0)
    # lr_scheduler = get_cosine_schedule_with_warmup(
    #     optimizer=optimizer,
    #     num_warmup_steps=config.lr_warmup_steps,
    #     num_training_steps=(len(train_dataloader) * config.num_epochs),
    # )

    # Prepare everything
    # There is no specific order to remember, you just need to unpack the 
    # objects in the same order you gave them to the prepare method.
    model, optimizer, train_dataloader = accelerator.prepare(model, optimizer, train_dataloader)
    scaling_factor = vae.config.scaling_factor
    global_step = 0

    # Now you train the model
    for epoch in range(config.num_epochs):
        progress_bar = tqdm(total=len(train_dataloader), disable=not accelerator.is_local_main_process)
        progress_bar.set_description(f"Epoch {epoch}")

        # After each epoch you optionally sample some demo images with evaluate() and save the model
        if accelerator.is_main_process:
            autolog(init=dict(project=config.project_name))
            pipeline = DiTPipeline(transformer=accelerator.unwrap_model(model), vae=vae, scheduler=noise_scheduler).to(device)

            if epoch % config.save_image_epochs == 0 or epoch == config.num_epochs - 1:
                evaluate(config, epoch, pipeline, global_step)

            if epoch % config.save_model_epochs == 0 or epoch == config.num_epochs - 1:
                if config.push_to_hub:
                    repo.push_to_hub(commit_message=f"Epoch {epoch}", blocking=True)
                else:
                    pipeline.save_pretrained(config.output_dir) 

        for step, batch in enumerate(train_dataloader):
            clean_images, class_labels = batch
            image_latent = vae.encode(clean_images)['latent_dist'].sample().mul_(scaling_factor)

            # Sample noise to add to the images
            noise = torch.randn(image_latent.shape).to(device)
            bs = clean_images.shape[0]

            # Sample a random timestep for each image
            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (bs,), device=device).long()

            # Add noise to the clean images according to the noise magnitude at each timestep
            # (this is the forward diffusion process)
            noisy_images = noise_scheduler.add_noise(image_latent, noise, timesteps)
            
            with accelerator.accumulate(model):
                drop_ids = torch.rand(class_labels.shape[0], device=device) < config.class_dropout_prob
                class_labels[drop_ids] = 1000  # set to a random class, 1000 is hard-coded anywhere

                # Predict the noise residual
                noise_pred = model(noisy_images, timesteps, class_labels, return_dict=False)[0]
                noise_pred_mean, _ = torch.split(noise_pred, noisy_images.shape[1], dim=1)
                with accelerator.autocast():
                    loss = F.mse_loss(noise_pred_mean, noise)
                accelerator.backward(loss)

                accelerator.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                # lr_scheduler.step()
                optimizer.zero_grad()
            
            progress_bar.update(1)
            logs = {"loss": loss.detach().item(), "step": global_step}
            progress_bar.set_postfix(**logs)
            accelerator.log(logs, step=global_step)
            global_step += 1



if __name__ == "__main__":
    @dataclass
    class TrainingConfig:
        image_size = 256  # the generated image resolution
        eval_batch_size = 16  # how many images to sample during evaluation
        num_epochs = 1400
        gradient_accumulation_steps = 1
        learning_rate = 1e-4
        lr_warmup_steps = 500
        save_image_epochs = 10
        save_model_epochs = 30
        mixed_precision = 'fp16'  # `no` for float32, `fp16` for automatic mixed precision
        results_dir = 'results'  # root folder of results
        experiment_name = 'debug'  # the model namy locally and on the HF Hub
        data_path = "../data/imagenet-100/train"
        project_name = "multidim_diffusion"
        push_to_hub = False  # whether to upload the saved model to the HF Hub
        hub_private_repo = False  
        overwrite_output_dir = True  # overwrite the old model when re-running the notebook
        class_dropout_prob = 0.1
        seed = 0
        use_multi_scale = True

    config = TrainingConfig()
    date_string = datetime.now().strftime("%m-%d-%H-%M")
    config.experiment_name = date_string + "_" + config.experiment_name
    config.output_dir = os.path.join(config.results_dir, config.experiment_name)

    accelerator = Accelerator(
        mixed_precision=config.mixed_precision,
        gradient_accumulation_steps=config.gradient_accumulation_steps, 
        log_with="wandb",
        project_dir=os.path.join(config.output_dir, "logs")
    )

    device = accelerator.device
    # dataset = load_from_disk("/ssdscratch/scml-shared/imagenet-100-arrow/train")

    # # butterfly dataset
    # config.dataset_name = "huggan/smithsonian_butterflies_subset"
    # dataset = load_dataset(config.dataset_name, split="train")
    train_loop(batch_size=50, config=config)
    # train_loop(config)
