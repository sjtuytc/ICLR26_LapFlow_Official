# from huggingface_hub import login, snapshot_download
# import os
# # You could get your Hugging Face token from https://huggingface.co/settings/tokens
# login(token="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", add_to_git_credential=True)
# # You could specify the tokenizers you want to download.
# model_names = [
#         "Cosmos-Tokenizer-CI8x8",
#         "Cosmos-Tokenizer-CI16x16",
#         "Cosmos-Tokenizer-CV4x8x8",
#         "Cosmos-Tokenizer-CV8x8x8",
#         "Cosmos-Tokenizer-CV8x16x16",
#         "Cosmos-Tokenizer-DI8x8",
#         "Cosmos-Tokenizer-DI16x16",
#         "Cosmos-Tokenizer-DV4x8x8",
#         "Cosmos-Tokenizer-DV8x8x8",
#         "Cosmos-Tokenizer-DV8x16x16",
# ]
# for model_name in model_names:
#     hf_repo = "nvidia/" + model_name
#     local_dir = "pretrained_ckpts/" + model_name
#     os.makedirs(local_dir, exist_ok=True)
#     print(f"downloading {model_name} to {local_dir}...")
#     snapshot_download(repo_id=hf_repo, local_dir=local_dir)
from diffusers.models import AutoencoderKL
import cv2
import torch

device='cuda'

from PIL import Image
import numpy as np
import torch
from cosmos_tokenizer.image_lib import ImageTokenizer

# load image
image_name = "results/ILSVRC2012_val_00035131.JPEG"
im = cv2.imread("results/ILSVRC2012_val_00035131.JPEG")
original_image = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
# Resize image to 256 x 256
im = cv2.resize(im, (256, 256))
im = torch.tensor(im).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0 # 3 * 512 * 512


# input_tensor = Image.open(image_name)
# input_tensor = torch.tensor(np.array(input_tensor)).permute(2, 0, 1).unsqueeze(0).float().to('cuda')  # [B, C, H, W]
# input_tensor = input_tensor / 255.0

# input_tensor = torch.randn(1, 3, 256, 256).to('cuda').to(torch.bfloat16)  # [B, C, H, W]
model_name = "Cosmos-Tokenizer-CI8x8"
encoder = ImageTokenizer(checkpoint_enc=f'pretrained_ckpts/{model_name}/encoder.jit')
(latent,) = encoder.encode(im)
latent = latent / latent.max()
print(latent.shape)  # [B, C, H, W]   H = 32
latent_vis = latent[0][:3].to(torch.float32)
latent_vis = latent_vis.permute(1, 2, 0)
latent_vis = latent_vis.cpu().numpy()
latent_vis = (latent_vis * 255).round().astype('uint8')
latent_vis_2 = Image.fromarray(latent_vis)
# latent_vis.save('results/latent_vis2.png')


# im = cv2.imread("results/ILSVRC2012_val_00035131.JPEG")
# transfrorm to torch
# im = torch.tensor(im).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0 # 3 * 512 * 512
vae = AutoencoderKL.from_pretrained(f"stabilityai/sd-vae-ft-mse").to(device)
vae.eval()
 
with torch.no_grad():
    latents = vae.encode(im).latent_dist.sample() # 1 * 4 * 64 * 64
# normalize to 0-1
latents = latents / latents.max()
 
latents_vis = latents[0, :3]
# save as image
latents_vis_3 = latents_vis.permute(1, 2, 0).cpu().numpy() * 255
# cv2.imwrite('results/latents_vis_v3.png', latents_vis)

print(latents_vis_3.shape)

import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# Original image
axes[0].imshow(original_image)
axes[0].set_title("Original Image")
axes[0].axis("off")

# Latent visualization 2
axes[1].imshow(latent_vis_2)
axes[1].set_title("Cosmos")
axes[1].axis("off")

# Latent visualization 3
axes[2].imshow(latents_vis_3.astype('uint8'))
axes[2].set_title("SD-VAE-FT")
axes[2].axis("off")

plt.savefig('results/comparison.png')