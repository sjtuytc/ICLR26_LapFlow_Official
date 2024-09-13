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
from models.helpers import gumbel_softmax_with_rng, sample_with_top_k_top_p_


selected_images = ["label_100_index_0", "label_107_index_13", "label_101_index_10"]
selected_labels = [100, 107, 101]

def load_images(folder_path, B, final_reso=256, mid_reso=1.125):
    image_paths = sorted(os.listdir(folder_path))
    original_images, original_labels, images, labels = [], [], [], []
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
        parts = image_path.split('_')
        label_id = int(parts[0].replace('label', ''))
        if label_id not in selected_labels:
            continue
        original_labels.append(label_id)
        image = Image.open(os.path.join(folder_path, image_path))
        image = np.array(image)
        original_images.append(image)
        image = val_aug(image)
        images.append(image)
        labels.append(label_id)
    images = torch.stack(images)
    labels = torch.tensor(labels)
    return original_images, original_labels, images, labels


setattr(torch.nn.Linear, 'reset_parameters', lambda self: None)     # disable default parameter init for faster speed
setattr(torch.nn.LayerNorm, 'reset_parameters', lambda self: None)  # disable default parameter init for faster speed
from models import VQVAE, build_vae_var

MODEL_DEPTH = 30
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
cfg = 4 #@param {type:"slider", min:1, max:10, step:0.1} recommended 1.5 in test, default = 4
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
gt_feed_step = -1
# save_path
save_folder = f"exp/v6_remove_cfg_gt_guidance_step_{gt_feed_step}"
if not os.path.exists(save_folder):
    os.mkdir(save_folder)

if inference:
    # Loop through each class and sample 50 images
    load_B = 50
    top_k = 900
    top_p = 0.96
    rng = torch.Generator(device=device)
    with torch.inference_mode():
        with torch.autocast('cuda', enabled=True, dtype=torch.float16, cache_enabled=True):
            original_images, original_labels, gt_images, label_B = load_images("exp/sample_gt_imagenet", load_B)
            gt_images, label_B = gt_images.float().to(device), label_B.to(device)
            
            # new testing code (following exactly what training does)
            vqvae = var.vae_proxy[0]
            
            # # Embed image and decode
            # gt_f = vqvae.quant_conv(vqvae.encoder(gt_images))  # this is correct
            # gt_f_hat = vqvae.quantize.f_to_idxBl_or_fhat(gt_f, to_fhat=True)  # this is correct
            # gt_f_hat = var.vae_quant_proxy[0].f_to_idxBl_or_fhat(gt_f, to_fhat=True)  # this is correct
            
            # # fetch last layer to test
            # gt_idx_Bl = vqvae.img_to_idxBl(gt_images)
            # x_BLCv_wo_first_l = var.vae_quant_proxy[0].idxBl_to_var_input(gt_idx_Bl)
            # embed = x_BLCv_wo_first_l[:, -16*16:, :].reshape(-1, 16 * 16, var.Cvae)
            # embed = embed.transpose(1, 2).reshape(-1, var.Cvae, 16, 16)
            # test_images = var.vae_proxy[0].fhat_to_img(embed).add_(1).mul_(0.5)
            # for idx, test_image in enumerate(test_images):
            #     result_image = np.transpose(test_image.cpu().numpy() * 255, (1, 2, 0))
            #     image = Image.fromarray(result_image.astype('uint8'))
            #     image.save(os.path.join(save_folder, "label_" + str(label_B[idx].item()) + "_index_" +str(idx) + "_gt_last.png"))
            
            # gt_idx_Bl = vqvae.img_to_idxBl(gt_images)
            # x_BLCv_wo_first_l = var.vae_quant_proxy[0].idxBl_to_var_input(gt_idx_Bl)
            # logits_BLV = var(label_B, x_BLCv_wo_first_l)
            # idx_Bl = sample_with_top_k_top_p_(logits_BLV, rng=rng, top_k=top_k, top_p=top_p, num_samples=1)[:, :, 0]
            # # split it
            # sizes = [tensor.shape[1] for tensor in gt_idx_Bl]
            # idx_list = torch.split(idx_Bl, sizes, dim=1)
            # x_BLCv_wo_first_l = var.vae_quant_proxy[0].idxBl_to_var_input(idx_list)
            # embed = x_BLCv_wo_first_l[:, -16*16:, :].reshape(-1, 16 * 16, var.Cvae)
            # embed = embed.transpose(1, 2).reshape(-1, var.Cvae, 16, 16)
            # test_images = var.vae_proxy[0].fhat_to_img(embed).add_(1).mul_(0.5)
            # for idx, test_image in enumerate(test_images):
            #     result_image = np.transpose(test_image.cpu().numpy() * 255, (1, 2, 0))
            #     image = Image.fromarray(result_image.astype('uint8'))
            #     image.save(os.path.join(save_folder, "label_" + str(label_B[idx].item()) + "_index_" +str(idx) + "_gt_last.png"))
          
            # official test code
            recon_B3HW = var.autoregressive_infer_cfg(B=len(label_B), label_B=label_B, cfg=cfg, top_k=top_k, top_p=top_p, 
                                                      g_seed=seed, more_smooth=more_smooth, gt_images=gt_images, 
                                                      gt_feed_step=gt_feed_step, save_folder=save_folder)
            np_recon_B3HW = recon_B3HW.cpu().numpy() * 255
            
            # save gt
            file_path = ""
            for b_id in range(len(label_B)):
                image = Image.fromarray(original_images[b_id])
                file_path = os.path.join(save_folder, "label_" + str(label_B[b_id].item()) + "_index_" + str(b_id) + "_step_gt.png")
                image.save(file_path)
    print("Inference finished.")

# print("Create NPZ from the sample folder.")
# npz_path = create_npz_from_sample_folder(save_folder)
# print("NPZ file saved at,", npz_path)

# chw = torchvision.utils.make_grid(recon_B3HW, nrow=8, padding=0, pad_value=1.0)
# chw = chw.permute(1, 2, 0).mul_(255).cpu().numpy()

# Combine images horizontally


def merge_images_sequences(image_sequences, output_path, vertical_space=10):
    """
    Merge multiple sequences of images. Each sequence is arranged horizontally, and
    sequences are stacked vertically with a specified vertical space between rows.
    
    :param image_sequences: A list of image sequences. Each sequence is a list of image file paths.
    :param output_path: The file path to save the output image.
    :param vertical_space: The amount of space (in pixels) between rows.
    """
    rows = []
    
    # Process each sequence
    for image_paths in image_sequences:
        images = [Image.open(img_path) for img_path in image_paths]
        widths, heights = zip(*(img.size for img in images))
        
        # Calculate total width and max height for the row
        total_width = sum(widths)
        max_height = max(heights)
        
        # Create an empty image for the row
        row_image = Image.new('RGB', (total_width, max_height), (255, 255, 255))
        
        # Paste each image in the row
        x_offset = 0
        for img in images:
            row_image.paste(img, (x_offset, 0))
            x_offset += img.width
        
        # Add the row to the list of rows
        rows.append(row_image)
    
    # Get the total width and height of the final image
    max_row_width = max(row.size[0] for row in rows)
    total_height = sum(row.size[1] for row in rows) + vertical_space * (len(rows) - 1)
    
    # Create a new blank image with total width and height, including vertical space
    final_image = Image.new('RGB', (max_row_width, total_height), (255, 255, 255))
    
    # Paste each row into the final image with vertical space
    y_offset = 0
    for row in rows:
        final_image.paste(row, (0, y_offset))
        y_offset += row.size[1] + vertical_space
    
    # Save the final combined image
    final_image.save(output_path)
    print(f"Image saved to {output_path}")

# combine images
image_paths = sorted(os.listdir(save_folder))
all_img_sequences = []
for filter_name in selected_images:
    one_seq_image_paths = [os.path.join(save_folder, x) for x in image_paths if filter_name in x]
    output_image_path = os.path.join(save_folder, "z_combined_output.png")
    all_img_sequences.append(one_seq_image_paths)
merge_images_sequences(all_img_sequences, output_image_path)
import pdb; pdb.set_trace()