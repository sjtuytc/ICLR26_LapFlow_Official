import os
import json
import torch
import numpy as np
import PIL
from PIL import Image
from IPython.display import HTML
from pyramid_dit import PyramidDiTForVideoGeneration
from IPython.display import Image as ipython_image
from diffusers.utils import load_image, export_to_video, export_to_gif

imagenet_root = "data/imagenet-100/"
synword_path = os.path.join(imagenet_root, "synset_words.txt")

# Function to load the synset_words.txt file and create a mapping of synset_id to label
def load_synset_mapping(synset_file):
    synset_mapping = {}
    with open(synset_file, "r") as file:
        for line in file:
            # Split by tab
            parts = line.strip().split(" ")
            synset_id = parts[0]  # The synset ID
            label = parts[1].replace(",", "") # The human-readable label
            synset_mapping[synset_id] = label
    return synset_mapping

synset_mapping = load_synset_mapping(synword_path)
test_local = True
variant='diffusion_transformer_image'       # For low resolution
model_path = "pretrained_models/pyramid_flow_flux_model"   # The downloaded checkpoint dir
model_name = "pyramid_flux"
assert os.path.exists(model_path), f"Checkpoint directory {model_path} does not exist"
model_dtype = 'bf16'
from_scratch = True

model = PyramidDiTForVideoGeneration(
    model_path,
    model_dtype,
    model_name=model_name,
    model_variant=variant,
    from_scratch=from_scratch
)

if test_local:
    save_path = "results/dec3_pf_from_scratch/checkpoint-10000"
    model_path = os.path.join(save_path, "pytorch_model.bin")
    model.load_checkpoint(model_path)
else:
    save_path = os.path.join(model_path, "dec3_baseline_weight")
    os.makedirs(save_path, exist_ok=True)

model.vae.to("cuda")
model.dit.to("cuda")
model.text_encoder.to("cuda")

model.vae.enable_tiling()

if model_dtype == "bf16":
    torch_dtype = torch.bfloat16 
elif model_dtype == "fp16":
    torch_dtype = torch.float16
else:
    torch_dtype = torch.float32

if test_local:
    test_num = 100
    prompt_list = list(synset_mapping.values())[:100]
else:
    prompt_list = "shoulder and full head portrait of a beautiful 19 year old girl, brunette, smiling, stunning, highly detailed, glamour lighting, HDR, photorealistic, hyperrealism, octane render, unreal engine"

if not test_local:
    # now support 3 aspect ratios
    resolution_dict = {
        '1:1' : (1024, 1024),
        '5:3' : (1280, 768),
        '3:5' : (768, 1280),
    }

    ratio = '1:1'   # 1:1, 5:3, 3:5

    width, height = resolution_dict[ratio]
else:
    width, height = 256, 256

save_path = os.path.join(save_path, "samples")
os.makedirs(save_path, exist_ok=True)
for prompt in prompt_list:
    with torch.no_grad(), torch.cuda.amp.autocast(enabled=True if model_dtype != 'fp32' else False, dtype=torch_dtype):
        images = model.generate(
            prompt=prompt,
            num_inference_steps=[20, 20, 20],
            height=height,
            width=width,
            temp=1,
            guidance_scale=9.0,        
            output_type="pil",
            save_memory=False, 
        )

    # Save the generated image
    images[0].save(os.path.join(save_path, f"sample_p_{prompt}.png"))
