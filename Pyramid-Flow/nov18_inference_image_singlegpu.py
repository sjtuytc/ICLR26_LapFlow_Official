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
from train.train_pyramid_flow import make_grid
from tqdm import tqdm

imagenet_root = "data/imagenet-100/"
# synword_path = os.path.join(imagenet_root, "synset_words.txt")

# # Function to load the synset_words.txt file and create a mapping of synset_id to label
# def load_synset_mapping(synset_file):
#     synset_mapping = {}
#     with open(synset_file, "r") as file:
#         for line in file:
#             # Split by tab
#             parts = line.strip().split(" ")
#             synset_id = parts[0]  # The synset ID
#             label = parts[1].replace(",", "") # The human-readable label
#             synset_mapping[synset_id] = label
#     return synset_mapping

# synset_mapping = load_synset_mapping(synword_path)
test_our_model = True
variant=''       # For low resolution
save_path = "results/dec8_pf_from_scratch/checkpoint-50200"   # The downloaded checkpoint dir
os.makedirs(save_path, exist_ok=True)
model_path = os.path.join(save_path, "pytorch_model.bin")
model_name = "dit"
model_dtype = 'bf16'
from_scratch = False
device = "cuda"

model = PyramidDiTForVideoGeneration(
    model_path,
    model_dtype,
    model_name=model_name,
    model_variant=variant,
    from_scratch=from_scratch,
    load_text_encoder=False
)

# if test_local:
#     save_path = "results/dec3_pf_from_scratch/checkpoint-10000"
#     model_path = os.path.join(save_path, "pytorch_model.bin")
#     model.load_checkpoint(model_path)
# else:
#     save_path = os.path.join(model_path, "dec3_baseline_weight")
#     os.makedirs(save_path, exist_ok=True)

model.vae.to(device)
model.dit.to(device)
model.dit.eval()
if model.text_encoder is not None:
    model.text_encoder.to(device)

model.vae.enable_tiling()

if model_dtype == "bf16":
    torch_dtype = torch.bfloat16 
elif model_dtype == "fp16":
    torch_dtype = torch.float16
else:
    torch_dtype = torch.float32

# if test_our_model:
#     test_num = 100
#     prompt_list = torch.range(0, test_num).to("cuda")
# else:
#     prompt_list = "shoulder and full head portrait of a beautiful 19 year old girl, brunette, smiling, stunning, highly detailed, glamour lighting, HDR, photorealistic, hyperrealism, octane render, unreal engine"

if not test_our_model:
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
guidance_scale = 9
sample_class_labels = torch.tensor([0, 4, 5, 59, 71, 24, 88, 28], device=device)
images = []
with torch.no_grad(), torch.amp.autocast('cuda', enabled=True, dtype=torch.bfloat16):
    for cls_id in tqdm(sample_class_labels):
        one_image = model.generate_dit(
            cls_id = cls_id,
            num_inference_steps=[200, 200, 200],
            # num_inference_steps=[20, 20,  20],
            height=256,
            width=256,
            temp=1,
            guidance_scale=guidance_scale, 
            output_type="pil",
            save_memory=False, 
            generator=torch.cuda.manual_seed(0),
        )
        images.append(one_image[0])
# make grid
image_grid = make_grid(images, 2, 4)
grid_save_path = os.path.join(save_path, f"sample_grid_{guidance_scale}.png")
image_grid.save(grid_save_path)
print("Saved sample grid to", grid_save_path)
print("  ")
# for prompt in prompt_list:
#     with torch.no_grad(), torch.cuda.amp.autocast(enabled=True if model_dtype != 'fp32' else False, dtype=torch_dtype):
#         images = model.generate(
#             prompt=prompt,
#             num_inference_steps=[20, 20, 20],
#             height=height,
#             width=width,
#             temp=1,
#             guidance_scale=9.0,        
#             output_type="pil",
#             save_memory=False, 
#         )

#     # Save the generated image
#     images[0].save(os.path.join(save_path, f"sample_p_{prompt}.png"))
