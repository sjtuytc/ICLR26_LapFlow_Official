from diffusers import DiTPipeline, DPMSolverMultistepScheduler, EDMEulerScheduler, DDPMScheduler, UNet2DModel, UNet2DConditionModel, UniPCMultistepScheduler
from transformers import CLIPTextModel, CLIPTokenizer
import torch
import os
from PIL import Image
import numpy as np
from tqdm.auto import tqdm
from diffusers import AutoencoderKL

# DiT pipeline
# image_size = 256 #@param [256, 512]
# vae_model = "stabilityai/sd-vae-ft-ema" #@param ["stabilityai/sd-vae-ft-mse", "stabilityai/sd-vae-ft-ema"]
# latent_size = int(image_size) // 8

# result_folder_root = "results/003-DiT-B-4/"
# epoch = '0225000'
# model_path = os.path.join(result_folder_root, f"checkpoints/{epoch}.pt")

# pipe = DiTPipeline.from_pretrained("results/DiT-XL-2-256", torch_dtype=torch.float16)
# pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
# pipe = pipe.to("cuda")

# words = ["white shark", "umbrella"]

# class_ids = pipe.get_label_ids(words)
# generator = torch.manual_seed(33)
# output = pipe(class_labels=class_ids, num_inference_steps=25, generator=generator)
# image = output.images[0]  # label 'white shark'
# image.save('results/diffuser_test.png')

# EDM or UniPC scheduler on Stable Diffusion
vae = AutoencoderKL.from_pretrained("CompVis/stable-diffusion-v1-4", subfolder="vae", use_safetensors=True).to("cuda")
tokenizer = CLIPTokenizer.from_pretrained("CompVis/stable-diffusion-v1-4", subfolder="tokenizer")
text_encoder = CLIPTextModel.from_pretrained(
    "CompVis/stable-diffusion-v1-4", subfolder="text_encoder", use_safetensors=True
).to("cuda")
unet = UNet2DConditionModel.from_pretrained(
    "CompVis/stable-diffusion-v1-4", subfolder="unet", use_safetensors=True
).to("cuda")

use_edm = True
if not use_edm:
    scheduler = UniPCMultistepScheduler.from_pretrained("CompVis/stable-diffusion-v1-4", subfolder="scheduler")
else:   
    scheduler = EDMEulerScheduler(sigma_min=0.002, sigma_max=80.0, sigma_data=0.5)

torch_device = "cuda"
vae.to(torch_device)
text_encoder.to(torch_device)
unet.to(torch_device)

prompt = ["a photograph of an astronaut riding a horse"]
height = 512  # default height of Stable Diffusion
width = 512  # default width of Stable Diffusion
num_inference_steps = 25  # Number of denoising steps
guidance_scale = 7.5  # Scale for classifier-free guidance
generator = torch.Generator(torch_device)  # Seed generator to create the initial latent noise
batch_size = len(prompt)
text_input = tokenizer(
    prompt, padding="max_length", max_length=tokenizer.model_max_length, truncation=True, return_tensors="pt"
)
with torch.no_grad():
    text_embeddings = text_encoder(text_input.input_ids.to("cuda"))[0]

max_length = text_input.input_ids.shape[-1]
uncond_input = tokenizer([""] * batch_size, padding="max_length", max_length=max_length, return_tensors="pt")
uncond_embeddings = text_encoder(uncond_input.input_ids.to("cuda"))[0]
text_embeddings = torch.cat([uncond_embeddings, text_embeddings])

latents = torch.randn(
    (batch_size, unet.config.in_channels, height // 8, width // 8),
    generator=generator,
    device=torch_device,
)
latents = latents * scheduler.init_noise_sigma
scheduler.set_timesteps(20)
for t in tqdm(scheduler.timesteps):
    # expand the latents if we are doing classifier-free guidance to avoid doing two forward passes.
    latent_model_input = torch.cat([latents] * 2)

    latent_model_input = scheduler.scale_model_input(latent_model_input, timestep=t)

    # predict the noise residual
    with torch.no_grad():
        noise_pred = unet(latent_model_input, t, encoder_hidden_states=text_embeddings).sample

    # perform guidance
    noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
    noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)

    # compute the previous noisy sample x_t -> x_t-1
    latents = scheduler.step(noise_pred, t, latents).prev_sample

# scale and decode the image latents with vae
latents = 1 / 0.18215 * latents
with torch.no_grad():
    image = vae.decode(latents).sample

image = (image / 2 + 0.5).clamp(0, 1).squeeze()
image = (image.permute(1, 2, 0) * 255).round().to(torch.uint8).cpu().numpy()
image = Image.fromarray(image)
image.save('results/ddpm_pipeline_edm_scheduler.png')

print("End here")
# model = UNet2DModel.from_pretrained("google/ddpm-cat-256", use_safetensors=True).to("cuda")
# scheduler.set_timesteps(100)
# sample_size = model.config.sample_size
# noise = torch.randn((1, 3, sample_size, sample_size), device="cuda")
# input = noise

# batch_size = len(prompt)

# guidance_scale = 4

# # scale and decode the image latents with vae
# latents = 1 / 0.18215 * latents
# with torch.no_grad():
#     image = vae.decode(latents).sample

# # for t in scheduler.timesteps:
# #     with torch.no_grad():
# #         noisy_residual = model(input, t).sample
# #     previous_noisy_sample = scheduler.step(noisy_residual, t, input).prev_sample
# #     input = previous_noisy_sample


# scheduler.sigmas # computed directly as per the karras paper 
# scheduler.timesteps # this is the `c_noise` which is fed to the model instead of discrete timestep

# # to precondition input
# sample = scheduler.precondition_inputs(sample, sigma)

# # to get the c_noise
# c_noise = scheduler.precondition_noise(sigma) 

# # precondition output
# output = scheduler.precondition_outputs(sample, model_output, sigma)