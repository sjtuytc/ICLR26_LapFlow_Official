################## 1. Download checkpoints and build models
import os
import os.path as osp
import torch, torchvision
import random
import numpy as np
from tqdm import tqdm
from PIL import Image
from utils.misc import create_npz_from_sample_folder
from utils.data import normalize_01_into_pm1
from torchvision.transforms import InterpolationMode, transforms


def load_images(folder_path, B, final_reso=256, mid_reso=1.125):
    image_paths = sorted(os.listdir(folder_path))
    original_images, images, labels = [], [], []
    mid_reso = round(mid_reso * final_reso)
    one_transform = [
        transforms.ToTensor(),
        transforms.Resize(mid_reso),
        transforms.CenterCrop((final_reso, final_reso)),
        normalize_01_into_pm1,
    ]
    val_aug = transforms.Compose(one_transform)
    for index in range(B):
        image_path = image_paths[index]
        image = Image.open(os.path.join(folder_path, image_path))
        image = np.array(image)
        original_images.append(image)
        image = val_aug(image)
        images.append(image)
        parts = image_path.split('_')
        label_id = int(parts[0].replace('label', ''))
        labels.append(label_id)
    images = torch.stack(images)
    labels = torch.tensor(labels)
    return original_images, images, labels


setattr(torch.nn.Linear, 'reset_parameters', lambda self: None)     # disable default parameter init for faster speed
setattr(torch.nn.LayerNorm, 'reset_parameters', lambda self: None)  # disable default parameter init for faster speed
from models import VQVAE, build_vae_var

MODEL_DEPTH = 16    
# TODO: =====> please specify MODEL_DEPTH <=====
assert MODEL_DEPTH in {16, 20, 24, 30}

# download checkpoint
hf_home = 'https://huggingface.co/FoundationVision/var/resolve/main'
vae_ckpt, var_ckpt = 'exp/vae_ch160v4096z32.pth', f'exp/var_d{MODEL_DEPTH}.pth'
if not osp.exists(vae_ckpt): 
    os.system(f'wget {hf_home}/{vae_ckpt}')
if not osp.exists(var_ckpt): 
    os.system(f'wget {hf_home}/{var_ckpt}')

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
var.load_state_dict(torch.load(var_ckpt, map_location='cpu'), strict=True)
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

# # run faster
# tf32 = True
# torch.backends.cudnn.allow_tf32 = bool(tf32)
# torch.backends.cuda.matmul.allow_tf32 = bool(tf32)
# torch.set_float32_matmul_precision('high' if tf32 else 'highest')

inference = True
gt_feed_step = 100
# save_path
save_folder = f"exp/test_gt_guidance_step_{gt_feed_step}"
if not os.path.exists(save_folder):
    os.mkdir(save_folder)

if inference:
    # Loop through each class and sample 50 images
    B = 50
    with torch.inference_mode():
        with torch.autocast('cuda', enabled=True, dtype=torch.float16, cache_enabled=True):
            original_images, gt_images, label_B = load_images("exp/sample_gt_imagenet", B)
            gt_images, label_B = gt_images.float().to(device), label_B.to(device)
            recon_B3HW = var.autoregressive_infer_cfg(B=B, label_B=label_B, cfg=cfg, top_k=900, top_p=0.96, 
                                                      g_seed=seed, more_smooth=more_smooth, gt_images=gt_images, 
                                                      gt_feed_step=gt_feed_step, save_folder=save_folder)
            np_recon_B3HW = recon_B3HW.cpu().numpy() * 255
            file_path = ""
            for b_id in range(B):
                image = Image.fromarray(original_images[b_id])
                # image = Image.fromarray(np.transpose(np_recon_B3HW[b_id], (1, 2, 0)).astype('uint8'))
                file_path = os.path.join(save_folder, "label_" + str(label_B[b_id].item()) + "_" + str(b_id) + "_gt.png")
                image.save(file_path)
    print("Inference finished.")

# print("Create NPZ from the sample folder.")
# npz_path = create_npz_from_sample_folder(save_folder)
# print("NPZ file saved at,", npz_path)

chw = torchvision.utils.make_grid(recon_B3HW, nrow=8, padding=0, pad_value=1.0)
chw = chw.permute(1, 2, 0).mul_(255).cpu().numpy()
