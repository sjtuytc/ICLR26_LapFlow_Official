import os
import torch
from torchvision.utils import save_image
from diffusion import create_diffusion
from diffusers.models import AutoencoderKL
from download import find_model
from models import DiT_XL_2, DiT_B_4
from PIL import Image
from cosmos_tokenizer.image_lib import ImageTokenizer

use_cosmos = True
num_classes = 100
torch.set_grad_enabled(False)
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cpu":
    print("GPU not found. Using CPU instead.")

image_size = 256 #@param [256, 512]
vae_model = "stabilityai/sd-vae-ft-ema" #@param ["stabilityai/sd-vae-ft-mse", "stabilityai/sd-vae-ft-ema"]
latent_size = int(image_size) // 8

# model_path = os.path.join("pretrained_ckpts/DiT-XL-2-256x256.pt")
# model_name = DiT_XL_2 # DiT_XL_2
result_folder_root = "results/042-DiT-B-4/"
epoch = '0225000'
model_path = os.path.join(result_folder_root, f"checkpoints/{epoch}.pt") # old one  "DiT-XL-2-{image_size}x{image_size}.pt"
model_name = DiT_B_4 # DiT_XL_2
image_save_folder = os.path.join(result_folder_root, "samples")
os.makedirs(image_save_folder, exist_ok=True)

model = model_name(input_size=latent_size, 
                   in_channels=16 if use_cosmos else 4,
                   num_classes=num_classes).to(device)
state_dict = find_model(model_path)
model.load_state_dict(state_dict)
model.eval() # important!
if use_cosmos:
    model_name = "Cosmos-Tokenizer-CI8x8"
    vae_encoder = ImageTokenizer(checkpoint_enc=f'pretrained_ckpts/{model_name}/encoder.jit').to(device)
    vae_decoder = ImageTokenizer(checkpoint_dec=f'pretrained_ckpts/{model_name}/decoder.jit').to(device)
else:
    vae = AutoencoderKL.from_pretrained(vae_model).to(device)

# Set user inputs:
seed = 5 #@param {type:"number"}
torch.manual_seed(seed)
num_sampling_steps = 250 #@param {type:"slider", min:0, max:1000, step:1}
cfg_scale = 4 # @param {type:"slider", min:1, max:10, step:0.1}
class_labels = 0, 4, 5, 59, 71, 24, 88, 28 #207, 360, 387, 974, 88, 979, 417, 279 #@param {type:"raw"}
samples_per_row = 4 # @param {type:"number"}

# Create diffusion object:
diffusion = create_diffusion(str(num_sampling_steps))

# Create sampling noise:
n = len(class_labels)
feature_channels = 16 if use_cosmos else 4
z = torch.randn(n, feature_channels, latent_size, latent_size, device=device)
y = torch.tensor(class_labels, device=device)

# Setup classifier-free guidance:
z = torch.cat([z, z], 0)
y_null = torch.tensor([num_classes] * n, device=device)
y = torch.cat([y, y_null], 0)
model_kwargs = dict(y=y, cfg_scale=cfg_scale)

# Sample images:
samples = diffusion.p_sample_loop(
    model.forward_with_cfg, z.shape, z, clip_denoised=False, 
    model_kwargs=model_kwargs, progress=True, device=device
)
samples, _ = samples.chunk(2, dim=0)  # Remove null class samples
if use_cosmos:
    samples = vae_decoder.decode(samples.to(torch.bfloat16) / 0.18215)
    # samples = vae_decoder.decode(samples.to(torch.bfloat16) / 0.18215)
else:
    samples = vae.decode(samples / 0.18215).sample

# Save and display images:
save_image(samples, os.path.join(image_save_folder, f"epoch_{epoch}.png"), nrow=int(samples_per_row), 
           normalize=True, value_range=(-1, 1))
# samples = Image.open("sample.png")
# display(samples)
