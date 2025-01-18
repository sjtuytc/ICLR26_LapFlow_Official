################## 1. Download checkpoints and build models
import os
import os.path as osp
import torch, torchvision
import random
import numpy as np
from tqdm import tqdm
from PIL import Image
from utils.misc import create_npz_from_sample_folder


setattr(torch.nn.Linear, 'reset_parameters', lambda self: None)     # disable default parameter init for faster speed
setattr(torch.nn.LayerNorm, 'reset_parameters', lambda self: None)  # disable default parameter init for faster speed
from models import VQVAE, build_vae_var

MODEL_DEPTH = 16    
# TODO: =====> please specify MODEL_DEPTH <=====
assert MODEL_DEPTH in {16, 20, 24, 30}


# # download checkpoint
# hf_home = 'https://huggingface.co/FoundationVision/var/resolve/main'
# vae_ckpt, var_ckpt = 'vae_ch160v4096z32.pth', f'var_d{MODEL_DEPTH}.pth'
# if not osp.exists(vae_ckpt): 
#     os.system(f'wget {hf_home}/{vae_ckpt}')
# if not osp.exists(var_ckpt): 
#     os.system(f'wget {hf_home}/{var_ckpt}')
var_exp_folder = "exp/baseline_sep_18"
image_save_folder = os.path.join(var_exp_folder, "test_images")
vae_ckpt = "exp/vae_ch160v4096z32.pth"
var_ckpt = os.path.join(var_exp_folder, "ar-ckpt-best.pth")

# build vae, var
patch_nums = (1, 2, 3, 4, 5, 6, 8, 10, 13, 16)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
if 'vae' not in globals() or 'var' not in globals():
    vae, var = build_vae_var(
        V=4096, Cvae=32, ch=160, share_quant_resi=4,    # hard-coded VQVAE hyperparameters
        device=device, patch_nums=patch_nums,
        num_classes=1000, depth=MODEL_DEPTH, shared_aln=False,
    )

# load checkpoints
vae.load_state_dict(torch.load(vae_ckpt, map_location='cpu'), strict=True)
var_state_dict = torch.load(var_ckpt, map_location='cpu')
var.load_state_dict(var_state_dict['trainer']['var_wo_ddp'])
vae.eval(), var.eval()
for p in vae.parameters(): p.requires_grad_(False)
for p in var.parameters(): p.requires_grad_(False)
print(f'prepare finished.')

############################# 2. Sample with classifier-free guidance

# set args
seed = 0 #@param {type:"number"}
torch.manual_seed(seed)
num_sampling_steps = 250 #@param {type:"slider", min:0, max:1000, step:1}
cfg = 1.5 #@param {type:"slider", min:1, max:10, step:0.1} recommended 1.5 in test
class_labels = list(range(1000))  #@param {type:"raw"}
more_smooth = False # True for more smooth output

# seed
torch.manual_seed(seed)
random.seed(seed)
np.random.seed(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# run faster
tf32 = True
torch.backends.cudnn.allow_tf32 = bool(tf32)
torch.backends.cuda.matmul.allow_tf32 = bool(tf32)
torch.set_float32_matmul_precision('high' if tf32 else 'highest')

# save_path
if not os.path.exists(image_save_folder):
    os.mkdir(image_save_folder)

evaluate = False

if evaluate:
    # Loop through each class and sample 50 images
    B = 50
    with torch.inference_mode():
        with torch.autocast('cuda', enabled=True, dtype=torch.float16, cache_enabled=True):
            for label in tqdm(class_labels, desc="Generating classes ..."):
                label_B = torch.tensor([label] * B, device=device)  # Create label tensor with B labels
                recon_B3HW = var.autoregressive_infer_cfg(B=B, label_B=label_B, cfg=cfg, top_k=900, top_p=0.96, g_seed=seed, more_smooth=more_smooth)
                np_recon_B3HW = recon_B3HW.cpu().numpy() * 255
                file_path = ""
                for b_id in range(B):
                    image = Image.fromarray(np.transpose(np_recon_B3HW[b_id], (1, 2, 0)).astype('uint8'))
                    file_path = os.path.join(image_save_folder, str(label) + "_" + str(b_id) + ".png")
                    image.save(file_path)
    print("Inference finished.")

print("Create NPZ from the sample folder.")
npz_path = create_npz_from_sample_folder(image_save_folder)
print("NPZ file saved at,", npz_path)

chw = torchvision.utils.make_grid(recon_B3HW, nrow=8, padding=0, pad_value=1.0)
chw = chw.permute(1, 2, 0).mul_(255).cpu().numpy()

import pdb; pdb.set_trace()