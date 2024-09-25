################## 1. Download checkpoints and build models
import os
import os.path as osp
import torch, torchvision
import random
import numpy as np
from tqdm import tqdm
from PIL import Image, ImageDraw, ImageFont
import torch.nn as nn
from utils.misc import create_npz_from_sample_folder
from utils.data import normalize_01_into_pm1
from torchvision.transforms import InterpolationMode, transforms
from models.helpers import gumbel_softmax_with_rng, sample_with_top_k_top_p_
from models.vqvae import VQVAE
from tqdm import tqdm


# Combine images horizontally with labels under each image
def merge_images_sequences_with_labels(image_sequences, labels_sequences, output_path, vertical_space=10, font_path=None, font_size=20):
    """
    Merge multiple sequences of images with labels under each image. Each sequence is arranged horizontally,
    and sequences are stacked vertically with a specified vertical space between rows.

    :param image_sequences: A list of image sequences. Each sequence is a list of image file paths.
    :param labels_sequences: A list of labels sequences. Each sequence corresponds to the labels for the images.
    :param output_path: The file path to save the output image.
    :param vertical_space: The amount of space (in pixels) between rows.
    :param font_path: The file path to the font file to use for labels (optional).
    :param font_size: The font size for labels.
    """
    if font_path:
        font = ImageFont.truetype(font_path, font_size)
    else:
        font = ImageFont.load_default(size=font_size)

    rows = []
    
    # Process each sequence
    for image_paths, labels in zip(image_sequences, labels_sequences):
        images = [Image.open(img_path) for img_path in image_paths]
        widths, heights = zip(*(img.size for img in images))
        
        # Create labels and measure their sizes
        label_heights = []
        labeled_images = []
        for img, label in zip(images, labels):
            label_img = Image.new('RGB', (img.width, font_size + 10), (255, 255, 255))  # Create an image for the label
            draw = ImageDraw.Draw(label_img)
            bbox = draw.textbbox((0, 0), label, font=font)
            text_width = bbox[2] - bbox[0]
            text_x = (img.width - text_width) // 2
            draw.text((text_x, 5), label, font=font, fill="black")  # Draw label
            labeled_img = Image.new('RGB', (img.width, img.height + label_img.height), (255, 255, 255))
            labeled_img.paste(img, (0, 0))
            labeled_img.paste(label_img, (0, img.height))  # Paste label under the image
            labeled_images.append(labeled_img)
            label_heights.append(label_img.height)
        
        # Calculate total width and max height (image + label) for the row
        total_width = sum(img.width for img in labeled_images)
        max_height = max(img.height for img in labeled_images)
        
        # Create an empty image for the row (image + label height)
        row_image = Image.new('RGB', (total_width, max_height), (255, 255, 255))
        
        # Paste each labeled image in the row
        x_offset = 0
        for labeled_img in labeled_images:
            row_image.paste(labeled_img, (x_offset, 0))
            x_offset += labeled_img.width
        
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

# if 'vae' not in globals() or 'var' not in globals():
#     vae, var = build_vae_var(
#         V=4096, Cvae=32, ch=160, share_quant_resi=4,    # hard-coded VQVAE hyperparameters
#         device=device, patch_nums=patch_nums,
#         num_classes=1000, depth=MODEL_DEPTH, shared_aln=False,
#     )

# vae = VQVAE(vocab_size=4096, z_channels=32, ch=160, test_mode=True, share_quant_resi=4, v_patch_nums=patch_nums).to(device)

# # load checkpoints
# vae.load_state_dict(torch.load(vae_ckpt, map_location='cpu'), strict=True)
# var.load_state_dict(torch.load(var_ckpt, map_location='cpu'), strict=True)
# vae.eval(), var.eval()
# for p in vae.parameters(): p.requires_grad_(False)
# for p in var.parameters(): p.requires_grad_(False)
# print(f'prepare finished.')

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

inference = True
# gt_feed_step = 3
# save_path
exp_name = f'sep23_vqvae_vis'
save_folder = os.path.join('exp', exp_name)
if not os.path.exists(save_folder):
    os.mkdir(save_folder)

def multi_scale_vqvae_reconstruction(gt_images, label_B, save_folder, patch_nums, showname=None):
    vqvae = VQVAE(vocab_size=4096, z_channels=32, ch=160, test_mode=True, share_quant_resi=4, v_patch_nums=patch_nums).to(device)
    vqvae.load_state_dict(torch.load(vae_ckpt, map_location='cpu'), strict=True)
    vqvae.eval()
    for p in vqvae.parameters(): p.requires_grad_(False)
    gt_idx_Bl = vqvae.img_to_idxBl(gt_images, patch_nums)
    gt_BL = torch.cat(gt_idx_Bl, dim=1)
    x_BLCv_wo_first_l = vqvae.quantize.idxBl_to_var_input_given_patch_num(gt_idx_Bl, v_patch_nums=patch_nums) # this is GT
    pn = 16
    embed = x_BLCv_wo_first_l[:, -pn*pn:, :].reshape(-1, pn * pn, vqvae.Cvae)
    embed = embed.transpose(1, 2).reshape(-1, vqvae.Cvae, pn, pn)
    test_images = vqvae.fhat_to_img(embed).add_(1).mul_(0.5)
    for idx, test_image in enumerate(test_images):
        result_image = np.transpose(test_image.cpu().numpy() * 255, (1, 2, 0))
        image = Image.fromarray(result_image.astype('uint8'))
        image.save(os.path.join(save_folder, f"label_{label_B[idx].item()}_index_{idx}_stage_num_{len(patch_nums)}_showname_{showname}.png"))
    return


if inference:
    # Loop through each class and sample 50 images
    load_B = 50
    top_k = 900  # default 900
    top_p = 0.95  # default 0.95
    rng = torch.Generator(device=device)
    with torch.inference_mode():
        with torch.autocast('cuda', enabled=True, dtype=torch.float16, cache_enabled=True):
            original_images, original_labels, gt_images, label_B = load_images("exp/sample_gt_imagenet", load_B)
            gt_images, label_B = gt_images.float().to(device), label_B.to(device)
            multi_scale_vqvae_reconstruction(gt_images, label_B, save_folder, patch_nums=(1, 2, 3, 4, 5, 6, 8, 10, 13, 16), showname="Full Multi-scale")
            # multi_scale_vqvae_reconstruction(vqvae, gt_images, label_B, save_folder, stage_id=10, showname="Multi Scale")
            print("Inference finished.")
                # logits_BlV = var(label_B, x_BLCv_wo_first_l)
                # idx_Bl = sample_with_top_k_top_p_(logits_BlV, rng=rng, top_k=top_k, top_p=top_p, num_samples=1)[:, :, 0]
                # sizes = [tensor.shape[1] for tensor in gt_idx_Bl]
                # idx_list = torch.split(idx_Bl, sizes, dim=1)
                # # combine GT and pred
                # fused_idx_list = gt_idx_Bl[:-1] + [idx_list[-1]]
                # x_BLCv_wo_first_l = var.vae_quant_proxy[0].idxBl_to_var_input(fused_idx_list)
                # embed = x_BLCv_wo_first_l[:, -16*16:, :].reshape(-1, 16 * 16, var.Cvae)
                # embed = embed.transpose(1, 2).reshape(-1, var.Cvae, 16, 16)
                # test_images = var.vae_proxy[0].fhat_to_img(embed).add_(1).mul_(0.5)
                # for idx, test_image in enumerate(test_images):
                #     result_image = np.transpose(test_image.cpu().numpy() * 255, (1, 2, 0))
                #     image = Image.fromarray(result_image.astype('uint8'))
                #     image.save(os.path.join(save_folder, "label_" + str(label_B[idx].item()) + "_index_" +str(idx) + "_gt_last.png"))
                # one-step test
    # save gt
    file_path = ""
    for b_id in range(len(label_B)):
        image = Image.fromarray(original_images[b_id])
        file_path = os.path.join(save_folder, f"label_{label_B[b_id].item()}_index_{b_id}_showname_gt.png")
        image.save(file_path)
    print("Inference finished.")

# combine images
image_paths = sorted(os.listdir(save_folder))
all_img_sequences = []
all_label_sequences = []
for filter_name in selected_images:
    one_seq_image_paths = sorted([os.path.join(save_folder, x) for x in image_paths if filter_name in x])
    all_img_sequences.append(one_seq_image_paths)
    all_label_sequences.append([one_p.split('_showname_')[1].split('.')[0] for one_p in one_seq_image_paths])
output_image_path = os.path.join(save_folder, exp_name + "_combined_output.png")
merge_images_sequences_with_labels(all_img_sequences, all_label_sequences, output_image_path, font_size=30)
import pdb; pdb.set_trace()