from diffusers import DiTPipeline, DPMSolverMultistepScheduler
import torch
import os
from PIL import Image

image_size = 256 #@param [256, 512]
vae_model = "stabilityai/sd-vae-ft-ema" #@param ["stabilityai/sd-vae-ft-mse", "stabilityai/sd-vae-ft-ema"]
latent_size = int(image_size) // 8

result_folder_root = "results/003-DiT-B-4/"
epoch = '0225000'
model_path = os.path.join(result_folder_root, f"checkpoints/{epoch}.pt")


pipe = DiTPipeline.from_pretrained("results/DiT-XL-2-256", torch_dtype=torch.float16)
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
pipe = pipe.to("cuda")


words = ["white shark", "umbrella"]

class_ids = pipe.get_label_ids(words)
generator = torch.manual_seed(33)
output = pipe(class_labels=class_ids, num_inference_steps=25, generator=generator)
image = output.images[0]  # label 'white shark'
image.save('results/diffuser_test.png')
