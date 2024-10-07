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
from utils.inference_helps import *
from torchvision.transforms import InterpolationMode, transforms
from models.basic_var import AdaLNBeforeHead, AdaLNSelfAttn
from models.helpers import gumbel_softmax_with_rng, sample_with_top_k_top_p_
from models import build_vae_ar
from models import VQVAE, build_vae_var
from tqdm import tqdm


seed = 0 #@param {type:"number"}# seed
torch.manual_seed(seed)
random.seed(seed)
np.random.seed(seed)

load_epoch = "30"
exp_name = f'compare_oct_7_epoch_{load_epoch}_repro'
selected_images = ["label_100", "label_107", "label_101", "label_999", "label_873", "label_888", \
    "label_801", "label_783", "label_767", "label_766"]
selected_labels = []
for image_name in selected_images:
    label = int(image_name.split('_')[1])
    selected_labels.append(label)

setattr(torch.nn.Linear, 'reset_parameters', lambda var: None)     # disable default parameter init for faster speed
setattr(torch.nn.LayerNorm, 'reset_parameters', lambda var: None)  # disable default parameter init for faster speed

# pretrained model depth
MODEL_DEPTH = 30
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
    var.rng.manual_seed(seed)


def load_ar_model(load_epoch="10", original_VAR=True):
    if not original_VAR:
        if load_epoch == "best":
            ar_ckpt = f'exp/ar_sep_30_fix_eval_bugs_v2/ar-ckpt-best.pth'
        else:
            ar_ckpt = f'exp/ar_sep_30_fix_eval_bugs_v2/ar-ckpt-ep-{load_epoch}.pth'
    else:
        ar_ckpt = f"exp/oct_5_var_baseline/ar-ckpt-ep-{load_epoch}.pth"
        
    vae_local, ar = build_vae_ar(
        V=4096, Cvae=32, ch=160, share_quant_resi=4,
        device=device, patch_nums=patch_nums, select_step=4,
        num_classes=1000, depth=16, shared_aln=False, attn_l2_norm=True,
        flash_if_available=True, fused_if_available=True,
        init_adaln=0.5, init_adaln_gamma=0.001, init_head=0.02, init_std=-1, original_VAR=original_VAR,
    )
    vae_local.load_state_dict(torch.load(vae_ckpt, map_location='cpu', weights_only=True), strict=True)
    ar.rng.manual_seed(seed)
    ar.load_state_dict(torch.load(ar_ckpt, map_location='cpu', weights_only=True)['trainer']['ar_wo_ddp'], strict=True)
    ar.eval()
    for p in ar.parameters(): p.requires_grad_(False)
    return ar


# load checkpoints
# for p in ar.parameters(): p.requires_grad_(False)
# original_VAR = True
# vae_local, ar = build_vae_ar(
#     V=4096, Cvae=32, ch=160, share_quant_resi=4,
#     device=device, patch_nums=patch_nums, select_step=4,
#     num_classes=1000, depth=16, shared_aln=False, attn_l2_norm=True,
#     flash_if_available=True, fused_if_available=True,
#     init_adaln=0.5, init_adaln_gamma=0.001, init_head=0.02, init_std=-1, original_VAR=original_VAR,
# )
# vae_local.load_state_dict(torch.load(vae_ckpt, map_location='cpu', weights_only=True), strict=True)
vae.load_state_dict(torch.load(vae_ckpt, map_location='cpu', weights_only=True), strict=True)
var.load_state_dict(torch.load(var_ckpt, map_location='cpu', weights_only=True), strict=True)
# ar = load_ar_model(load_epoch=load_epoch, original_VAR=True)
# ar.rng.manual_seed(seed)
# ar.load_state_dict(torch.load(ar_ckpt, map_location='cpu', weights_only=True)['trainer']['ar_wo_ddp'], strict=True)
# ar.load_state_dict(torch.load(ar_ckpt, map_location='cpu', weights_only=False)['trainer']['ar_wo_ddp'], strict=True)
vae.eval()
var.eval()
# ar.eval()
for p in vae.parameters(): p.requires_grad_(False)
for p in var.parameters(): p.requires_grad_(False)
# for p in ar.parameters(): p.requires_grad_(False)
print(f'prepare finished.')



############################# 2. Sample with classifier-free guidance

# set args

num_sampling_steps = 250 #@param {type:"slider", min:0, max:1000, step:1}
cfg = 4 #@param {type:"slider", min:1, max:10, step:0.1} recommended 1.5 in test, default = 4
class_labels = list(range(1000))  #@param {type:"raw"}
more_smooth = False # True for more smooth output

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

inference = True
# gt_feed_step = 3
# save_path
save_folder = os.path.join('exp/test_results', exp_name)
if not os.path.exists(save_folder):
    os.mkdir(save_folder)


def multi_scale_vqvae_reconstruction(vqvae, gt_images, label_B, save_folder, patch_nums, showname=None):
    gt_idx_Bl = vqvae.img_to_idxBl(gt_images, patch_nums)
    x_BLCv_wo_first_l = vqvae.quantize.idxBl_to_var_input(gt_idx_Bl) # this is GT
    pn = 16
    embed = x_BLCv_wo_first_l[:, -pn*pn:, :].reshape(-1, pn * pn, vqvae.Cvae)
    embed = embed.transpose(1, 2).reshape(-1, vqvae.Cvae, pn, pn)
    test_images = vqvae.fhat_to_img(embed).add_(1).mul_(0.5)
    for idx, test_image in enumerate(test_images):
        result_image = np.transpose(test_image.cpu().numpy() * 255, (1, 2, 0))
        image = Image.fromarray(result_image.astype('uint8'))
        image.save(os.path.join(save_folder, f"label_{label_B[idx].item()}_bid_{idx}_stage_num_{len(patch_nums)}_showname_{showname}.png"))
    return


def single_scale_vqvae_force_recon(vqvae, gt_images, label_B, save_folder, patch_nums, showname=None):
    gt_idx_Bl = vqvae.img_to_idxBl(gt_images, patch_nums)
    test_images = vqvae.idxBl_to_img(gt_idx_Bl, same_shape=True, last_one=True)
    # f_BChw = vqvae.quant_conv(vqvae.encoder(gt_images)).float()
    # B, C, H, W = f_BChw.shape
    # f_rest = f_BChw.detach().clone()
    # rest_NC = f_rest.permute(0, 2, 3, 1).reshape(-1, C)
    # d_no_grad = torch.sum(rest_NC.square(), dim=1, keepdim=True) + torch.sum(vqvae.quantize.embedding.weight.data.square(), dim=1, keepdim=False)
    # d_no_grad.addmm_(rest_NC, vqvae.quantize.embedding.weight.data.T, alpha=-2, beta=1)  # (B*h*w, vocab_size)
    # idx_N = torch.argmin(d_no_grad, dim=1)
    # idx_Bhw = idx_N.reshape(B, H, W)
    # h_BChw = vqvae.quantize.embedding(idx_Bhw).permute(0, 3, 1, 2).contiguous()
    # f_hat = vqvae.quantize.quant_resi[-1](h_BChw)
    # # f_hat = h_BChw
    # test_images = vqvae.fhat_to_img(f_hat).add_(1).mul_(0.5)
    for idx, test_image in enumerate(test_images):
        result_image = np.transpose(test_image.cpu().numpy() * 255, (1, 2, 0))
        image = Image.fromarray(result_image.astype('uint8'))
        image.save(os.path.join(save_folder, f"label_{label_B[idx].item()}_bid_{idx}_showname_{showname}.png"))
    return


def var_original_reconstruction(label_B, cfg, top_k, top_p, more_smooth, save_folder, showname):
    B = len(label_B)

    if label_B is None:
        label_B = torch.multinomial(var.uniform_prob, num_samples=B, replacement=True, generator=rng).reshape(B)
    elif isinstance(label_B, int):
        label_B = torch.full((B,), fill_value=var.num_classes if label_B < 0 else label_B, device=var.lvl_1L.device)
    
    sos = cond_BD = var.class_emb(torch.cat((label_B, torch.full_like(label_B, fill_value=var.num_classes)), dim=0))
    lvl_pos = var.lvl_embed(var.lvl_1L) + var.pos_1LC
    next_token_map = sos.unsqueeze(1).expand(2 * B, var.first_l, -1) + var.pos_start.expand(2 * B, var.first_l, -1) + lvl_pos[:, :var.first_l]

    cur_L = 0
    f_hat = sos.new_zeros(B, var.Cvae, var.patch_nums[-1], var.patch_nums[-1])
    
    for b in var.blocks: b.attn.kv_caching(True)
    for si, pn in enumerate(var.patch_nums):   # si: i-th segment
        ratio = si / var.num_stages_minus_1
        # last_L = cur_L
        cur_L += pn*pn
        # assert var.attn_bias_for_masking[:, :, last_L:cur_L, :cur_L].sum() == 0, f'AR with {(var.attn_bias_for_masking[:, :, last_L:cur_L, :cur_L] != 0).sum()} / {var.attn_bias_for_masking[:, :, last_L:cur_L, :cur_L].numel()} mask item'
        cond_BD_or_gss = var.shared_ada_lin(cond_BD)
        x = next_token_map
        AdaLNSelfAttn.forward
        for b in var.blocks:
            x = b(x=x, cond_BD=cond_BD_or_gss, attn_bias=None)
        
        logits_BlV = var.get_logits(x, cond_BD)
        # the classifier-free guidance
        t = cfg * ratio
        logits_BlV = (1+t) * logits_BlV[:B] - t * logits_BlV[B:]
        idx_Bl = sample_with_top_k_top_p_(logits_BlV, rng=rng, top_k=top_k, top_p=top_p, num_samples=1)[:, :, 0]
        
        if not more_smooth: # this is the default case
            h_BChw = var.vae_quant_proxy[0].embedding(idx_Bl)   # B, l, Cvae
        else:   # not used when evaluating FID/IS/Precision/Recall
            gum_t = max(0.27 * (1 - ratio * 0.95), 0.005)   # refer to mask-git
            h_BChw = gumbel_softmax_with_rng(logits_BlV.mul(1 + ratio), tau=gum_t, hard=False, dim=-1, rng=rng) @ var.vae_quant_proxy[0].embedding.weight.unsqueeze(0)

        h_BChw = h_BChw.transpose_(1, 2).reshape(B, var.Cvae, pn, pn)
        f_hat, next_token_map = var.vae_quant_proxy[0].get_next_autoregressive_input(si, len(var.patch_nums), f_hat, h_BChw)
        
        if si == var.num_stages_minus_1:
            test_images = var.vae_proxy[0].fhat_to_img(f_hat).add_(1).mul_(0.5)
            for idx, test_image in enumerate(test_images):
                result_image = np.transpose(test_image.cpu().numpy() * 255, (1, 2, 0))
                image = Image.fromarray(result_image.astype('uint8'))
                image.save(os.path.join(save_folder, f"label_{label_B[idx].item()}_bid_{idx}_showname_{showname}.png"))
    
        if si != var.num_stages_minus_1:   # prepare for next stage
            next_token_map = next_token_map.view(B, var.Cvae, -1).transpose(1, 2)
            next_token_map = var.word_embed(next_token_map) + lvl_pos[:, cur_L:cur_L + var.patch_nums[si+1] ** 2]
            next_token_map = next_token_map.repeat(2, 1, 1)   # double the batch sizes due to CFG
    
    for b in var.blocks: b.attn.kv_caching(False)
    return var.vae_proxy[0].fhat_to_img(f_hat).add_(1).mul_(0.5)   # de-normalize, from [-1, 1] to [0, 1]


def prepare_gt_feed_for_shotcut_generation(gt_images, select_step, patch_nums):
    gt_idx_Bl = var.vae_proxy[0].img_to_idxBl(gt_images.float())
    return gt_idx_Bl[:select_step]


def get_patch_index_to_si(patch_nums):
    patch_index_to_si = {}
    si, accumulated_patches = 0, 0
    for patch_index in range(sum(patch_nums)):
        if patch_index >= accumulated_patches + patch_nums[si] ** 2:
            accumulated_patches += patch_nums[si] ** 2
            si += 1
        patch_index_to_si[patch_index] = si
    return patch_index_to_si


def prepare_ar_for_shotcut_generation(ar, label_B, select_step, patch_nums, original_var=False, use_attn_bias=True):
    B = len(label_B)
    
    if label_B is None:
        label_B = torch.multinomial(ar.uniform_prob, num_samples=B, replacement=True, generator=rng).reshape(B)
    elif isinstance(label_B, int):
        label_B = torch.full((B,), fill_value=ar.num_classes if label_B < 0 else label_B, device=ar.lvl_1L.device)
    
    sos = cond_BD = ar.class_emb(torch.cat((label_B, torch.full_like(label_B, fill_value=ar.num_classes)), dim=0))
    lvl_pos = ar.lvl_embed(ar.lvl_1L) + ar.pos_1LC
    next_token_map = sos.unsqueeze(1).expand(2 * B, ar.first_l, -1) + ar.pos_start.expand(2 * B, ar.first_l, -1) + lvl_pos[:, :ar.first_l]
    # for b in ar.blocks: b.attn.kv_caching(True)
    if not original_var:
        result_idx_Bl = []
        patch_index_to_si = get_patch_index_to_si(patch_nums)
        for patch_index in range(ar.selected_pn):   # si: i-th segment
            si = patch_index_to_si[patch_index]
            ratio = si / ar.num_stages_minus_1
            cond_BD_or_gss = ar.shared_ada_lin(cond_BD)
            x = next_token_map
            attn_bias = ar.autoregressive_attn_mask[:, :, patch_index: patch_index+1, patch_index:patch_index+1]
            attn_bias = attn_bias.repeat(x.shape[0], ar.num_heads, 1, 1)
            AdaLNSelfAttn.forward
            if not use_attn_bias:
                attn_bias = None
            for b in ar.blocks:
                x = b(x=x, cond_BD=cond_BD_or_gss, attn_bias=attn_bias)
            
            logits_BlV = ar.get_logits(x, cond_BD)
            # the classifier-free guidance
            t = cfg * ratio
            logits_BlV = (1+t) * logits_BlV[:B] - t * logits_BlV[B:]
            idx_Bl = sample_with_top_k_top_p_(logits_BlV, rng=rng, top_k=top_k, top_p=top_p, num_samples=1)[:, :, 0]
            result_idx_Bl.append(idx_Bl)
            x_BLCv = ar.idxBl_to_ar_input(idx_Bl)
            word_embed = ar.word_embed(x_BLCv.float())
            lvl_embed = ar.lvl_embed(ar.lvl_1L[:, patch_index].expand(B, -1))
            pos_embed = ar.pos_1LC[:, patch_index]
            next_token_map = word_embed + lvl_embed + pos_embed
            next_token_map = next_token_map.repeat(2, 1, 1)   # double the batch sizes due to CFG
    
        # re-organize the idx_Bl
        idx_BPl = []
        for patch_index in range(ar.selected_pn):   # si: i-th segment
            cur_si = patch_index_to_si[patch_index]
            if cur_si > len(idx_BPl) - 1:
                idx_BPl.append([])
            idx_BPl[cur_si].append(result_idx_Bl[patch_index])
        idx_BPl = [torch.stack(ele, dim=1).contiguous() for ele in idx_BPl]
    else:
        last_patch_num = ar.patch_nums[-1]
        f_hat = sos.new_zeros(B, ar.Cvae, last_patch_num, last_patch_num)
        cur_L = 0
        idx_BPl = []
        for si, pn in enumerate(ar.patch_nums[:ar.select_step]):   # si: i-th segment
            ratio = si / ar.num_stages_minus_1
            # last_L = cur_L
            cur_L += pn*pn
            # assert self.attn_bias_for_masking[:, :, last_L:cur_L, :cur_L].sum() == 0, f'AR with {(self.attn_bias_for_masking[:, :, last_L:cur_L, :cur_L] != 0).sum()} / {self.attn_bias_for_masking[:, :, last_L:cur_L, :cur_L].numel()} mask item'
            cond_BD_or_gss = ar.shared_ada_lin(cond_BD)
            x = next_token_map
            AdaLNSelfAttn.forward
            for b in ar.blocks:
                x = b(x=x, cond_BD=cond_BD_or_gss, attn_bias=None)
            
            logits_BlV = ar.get_logits(x, cond_BD)
            # the classifier-free guidance
            t = cfg * ratio
            logits_BlV = (1+t) * logits_BlV[:B] - t * logits_BlV[B:]
            idx_Bl = sample_with_top_k_top_p_(logits_BlV, rng=rng, top_k=top_k, top_p=top_p, num_samples=1)[:, :, 0]
            idx_BPl.append(idx_Bl)
            if not more_smooth: # this is the default case
                h_BChw = ar.vae_quant_proxy[0].embedding(idx_Bl)   # B, l, Cvae
            else:   # not used when evaluating FID/IS/Precision/Recall
                gum_t = max(0.27 * (1 - ratio * 0.95), 0.005)   # refer to mask-git
                h_BChw = gumbel_softmax_with_rng(logits_BlV.mul(1 + ratio), tau=gum_t, hard=False, dim=-1, rng=rng) @ ar.vae_quant_proxy[0].embedding.weight.unsqueeze(0)

            h_BChw = h_BChw.transpose_(1, 2).reshape(B, ar.Cvae, pn, pn)
            f_hat, next_token_map = ar.vae_quant_proxy[0].get_next_autoregressive_input(si, len(ar.patch_nums), f_hat, h_BChw)
        
            if si != ar.num_stages_minus_1:   # prepare for next stage
                next_token_map = next_token_map.view(B, ar.Cvae, -1).transpose(1, 2)
                next_token_map = ar.word_embed(next_token_map) + lvl_pos[:, cur_L:cur_L + ar.patch_nums[si+1] ** 2]
                next_token_map = next_token_map.repeat(2, 1, 1)   # double the batch sizes due to CFG
    # for b in ar.blocks: b.attn.kv_caching(False)
    return idx_BPl


def var_shortcut_reconstruction(label_B, cfg, top_k, top_p, more_smooth, gt_idx_Bl_selected, save_folder=None, showname=None):
    sos = var.class_emb(label_B).unsqueeze(1)
    x_BLCv_wo_first_l_selected = var.vae_quant_proxy[0].idxBl_to_var_input_given_layers(gt_idx_Bl_selected)
    gt_token_map_full = torch.cat((sos, var.word_embed(x_BLCv_wo_first_l_selected.float())), dim=1)

    B = len(label_B)
        
    if label_B is None:
        label_B = torch.multinomial(var.uniform_prob, num_samples=B, replacement=True, generator=rng).reshape(B)
    elif isinstance(label_B, int):
        label_B = torch.full((B,), fill_value=var.num_classes if label_B < 0 else label_B, device=var.lvl_1L.device)
    
    sos = cond_BD = var.class_emb(torch.cat((label_B, torch.full_like(label_B, fill_value=var.num_classes)), dim=0))
    lvl_pos = var.lvl_embed(var.lvl_1L) + var.pos_1LC
    next_token_map = sos.unsqueeze(1).expand(2 * B, var.first_l, -1) + var.pos_start.expand(2 * B, var.first_l, -1) + lvl_pos[:, :var.first_l]

    cur_L = 0
    f_hat = sos.new_zeros(B, var.Cvae, var.patch_nums[-1], var.patch_nums[-1])
    
    for b in var.blocks: b.attn.kv_caching(True)
    for si, pn in enumerate(var.patch_nums):   # si: i-th segment
        ratio = si / var.num_stages_minus_1
        cur_L += pn*pn
        cond_BD_or_gss = var.shared_ada_lin(cond_BD)
        x = next_token_map
        AdaLNSelfAttn.forward
        for b in var.blocks:
            x = b(x=x, cond_BD=cond_BD_or_gss, attn_bias=None)
        
        if si < len(gt_idx_Bl_selected) - 1:
            idx_Bl = gt_idx_Bl_selected[si]
        else:
            logits_BlV = var.get_logits(x, cond_BD)
            # the classifier-free guidance
            t = cfg * ratio
            logits_BlV = (1+t) * logits_BlV[:B] - t * logits_BlV[B:]
            idx_Bl = sample_with_top_k_top_p_(logits_BlV, rng=rng, top_k=top_k, top_p=top_p, num_samples=1)[:, :, 0]
        
        if not more_smooth: # this is the default case
            h_BChw = var.vae_quant_proxy[0].embedding(idx_Bl)   # B, l, Cvae
        else:   # not used when evaluating FID/IS/Precision/Recall
            gum_t = max(0.27 * (1 - ratio * 0.95), 0.005)   # refer to mask-git
            h_BChw = gumbel_softmax_with_rng(logits_BlV.mul(1 + ratio), tau=gum_t, hard=False, dim=-1, rng=rng) @ var.vae_quant_proxy[0].embedding.weight.unsqueeze(0)

        h_BChw = h_BChw.transpose_(1, 2).reshape(B, var.Cvae, pn, pn)
        f_hat, next_token_map = var.vae_quant_proxy[0].get_next_autoregressive_input(si, len(var.patch_nums), f_hat, h_BChw)
        
        if si == var.num_stages_minus_1:
            test_images = var.vae_proxy[0].fhat_to_img(f_hat).add_(1).mul_(0.5)
            for idx, test_image in enumerate(test_images):
                result_image = np.transpose(test_image.cpu().numpy() * 255, (1, 2, 0))
                image = Image.fromarray(result_image.astype('uint8'))
                image.save(os.path.join(save_folder, f"label_{label_B[idx].item()}_bid_{idx}_showname_{showname}.png"))
    
        # debug by Zelin, propagate features
        if si < len(gt_idx_Bl_selected) - 1:
            if si != var.num_stages_minus_1:   # prepare for next stage
                gt_token_map = gt_token_map_full[:, cur_L:cur_L + var.patch_nums[si+1] ** 2]
                next_token_map = gt_token_map + lvl_pos[:, cur_L:cur_L + var.patch_nums[si+1] ** 2]
                next_token_map = next_token_map.repeat(2, 1, 1)   # double the batch sizes due to CFG
        else:
            if si != var.num_stages_minus_1:   # prepare for next stage
                next_token_map = next_token_map.view(B, var.Cvae, -1).transpose(1, 2)
                next_token_map = var.word_embed(next_token_map) + lvl_pos[:, cur_L:cur_L + var.patch_nums[si+1] ** 2]
                next_token_map = next_token_map.repeat(2, 1, 1)   # double the batch sizes due to CFG
            
    
    for b in var.blocks: b.attn.kv_caching(False)
    return var.vae_proxy[0].fhat_to_img(f_hat).add_(1).mul_(0.5)   # de-normalize, from [-1, 1] to [0, 1]


def ar_augmented_generation(label_B, cfg, top_k, top_p, more_smooth, gt_idx_Bl_selected, 
                                x_BLCv_wo_first_l_selected, save_folder=None, showname=None):
    sos = var.class_emb(label_B).unsqueeze(1)
    gt_token_map_full = torch.cat((sos, var.word_embed(x_BLCv_wo_first_l_selected.float())), dim=1)
    
    B = len(label_B)

    if label_B is None:
        label_B = torch.multinomial(var.uniform_prob, num_samples=B, replacement=True, generator=rng).reshape(B)
    elif isinstance(label_B, int):
        label_B = torch.full((B,), fill_value=var.num_classes if label_B < 0 else label_B, device=var.lvl_1L.device)
    
    sos = cond_BD = var.class_emb(torch.cat((label_B, torch.full_like(label_B, fill_value=var.num_classes)), dim=0))
    lvl_pos = var.lvl_embed(var.lvl_1L) + var.pos_1LC
    next_token_map = sos.unsqueeze(1).expand(2 * B, var.first_l, -1) + var.pos_start.expand(2 * B, var.first_l, -1) + lvl_pos[:, :var.first_l]

    cur_L = 0
    f_hat = sos.new_zeros(B, var.Cvae, var.patch_nums[-1], var.patch_nums[-1])
    
    for b in var.blocks: b.attn.kv_caching(True)
    for si, pn in enumerate(var.patch_nums):   # si: i-th segment
        ratio = si / var.num_stages_minus_1
        cur_L += pn*pn
        cond_BD_or_gss = var.shared_ada_lin(cond_BD)
        x = next_token_map
        AdaLNSelfAttn.forward
        for b in var.blocks:
            x = b(x=x, cond_BD=cond_BD_or_gss, attn_bias=None)
        
        if si < len(gt_idx_Bl_selected) - 1:
            idx_Bl = gt_idx_Bl_selected[si]
        else:
            logits_BlV = var.get_logits(x, cond_BD)
            # the classifier-free guidance
            t = cfg * ratio
            logits_BlV = (1+t) * logits_BlV[:B] - t * logits_BlV[B:]
            idx_Bl = sample_with_top_k_top_p_(logits_BlV, rng=rng, top_k=top_k, top_p=top_p, num_samples=1)[:, :, 0]
        
        if not more_smooth: # this is the default case
            h_BChw = var.vae_quant_proxy[0].embedding(idx_Bl)   # B, l, Cvae
        else:   # not used when evaluating FID/IS/Precision/Recall
            gum_t = max(0.27 * (1 - ratio * 0.95), 0.005)   # refer to mask-git
            h_BChw = gumbel_softmax_with_rng(logits_BlV.mul(1 + ratio), tau=gum_t, hard=False, dim=-1, rng=rng) @ var.vae_quant_proxy[0].embedding.weight.unsqueeze(0)

        h_BChw = h_BChw.transpose_(1, 2).reshape(B, var.Cvae, pn, pn)
        f_hat, next_token_map = var.vae_quant_proxy[0].get_next_autoregressive_input(si, len(var.patch_nums), f_hat, h_BChw)
        
        if si == var.num_stages_minus_1:
            test_images = var.vae_proxy[0].fhat_to_img(f_hat).add_(1).mul_(0.5)
            for idx, test_image in enumerate(test_images):
                result_image = np.transpose(test_image.cpu().numpy() * 255, (1, 2, 0))
                image = Image.fromarray(result_image.astype('uint8'))
                image.save(os.path.join(save_folder, f"label_{label_B[idx].item()}_bid_{idx}_showname_{showname}.png"))
    
        # debug by Zelin, propagate features
        if si < len(gt_idx_Bl_selected) - 1:
            if si != var.num_stages_minus_1:   # prepare for next stage
                gt_token_map = gt_token_map_full[:, cur_L:cur_L + var.patch_nums[si+1] ** 2]
                next_token_map = gt_token_map + lvl_pos[:, cur_L:cur_L + var.patch_nums[si+1] ** 2]
                next_token_map = next_token_map.repeat(2, 1, 1)   # double the batch sizes due to CFG
        else:
            if si != var.num_stages_minus_1:   # prepare for next stage
                next_token_map = next_token_map.view(B, var.Cvae, -1).transpose(1, 2)
                next_token_map = var.word_embed(next_token_map) + lvl_pos[:, cur_L:cur_L + var.patch_nums[si+1] ** 2]
                next_token_map = next_token_map.repeat(2, 1, 1)   # double the batch sizes due to CFG
            
    
    for b in var.blocks: b.attn.kv_caching(False)
    return var.vae_proxy[0].fhat_to_img(f_hat).add_(1).mul_(0.5)   # de-normalize, from [-1, 1] to [0, 1]


if inference:
    # Loop through each class and sample 50 images
    top_k = 900  # default 900
    top_p = 0.95  # default 0.95
    rng = torch.Generator(device=device)
    with torch.inference_mode():
        with torch.autocast('cuda', enabled=True, dtype=torch.float16, cache_enabled=True):
            original_images, _, gt_images, label_B = load_images("exp/sample_gt_imagenet", selected_labels)
            gt_images, label_B = gt_images.float().to(device), label_B.to(device)
            # multi_scale_vqvae_reconstruction(vae, gt_images, label_B, save_folder, patch_nums=(1, 2, 3, 4, 5, 6, 8, 10, 13, 16), showname="Multi-scale VQVAE")
            # single_scale_vqvae_force_recon(vae, gt_images, label_B, save_folder, patch_nums=(1, 2, 3, 4, 5, 6, 8, 10, 13, 16), showname="Single")
            # var_original_reconstruction(label_B, cfg, top_k, top_p, more_smooth, save_folder, showname="VAR")

            # # short cut generation: gt + pure VAR
            # gt_idx_Bl_selected = prepare_gt_feed_for_shotcut_generation(gt_images, select_step=4, patch_nums=(1, 2, 3, 4, 5, 6, 8, 10, 13, 16))
            # var_shortcut_reconstruction(label_B, cfg, top_k, top_p, more_smooth, gt_idx_Bl_selected, save_folder=save_folder, showname="GT+VAR")
            
            # AR (mini) + VAR
            ar = load_ar_model(load_epoch=load_epoch, original_VAR=True)
            idx_BPl = prepare_ar_for_shotcut_generation(ar, label_B, select_step=4, patch_nums=(1, 2, 3, 4, 5, 6, 8, 10, 13, 16), original_var=True)
            var_shortcut_reconstruction(label_B, cfg, top_k, top_p, more_smooth, idx_BPl, save_folder=save_folder, showname="VAR(mini)+VAR")
            
            # # short cut generation: AR + VAR
            ar = load_ar_model(load_epoch=load_epoch, original_VAR=False)
            idx_BPl = prepare_ar_for_shotcut_generation(ar, label_B, select_step=4, patch_nums=(1, 2, 3, 4, 5, 6, 8, 10, 13, 16), original_var=False)
            var_shortcut_reconstruction(label_B, cfg, top_k, top_p, more_smooth, idx_BPl, save_folder=save_folder, showname="AR+VAR")
            print("Inference finished.")

    # save gt
    file_path = ""
    for b_id in range(len(label_B)):
        image = Image.fromarray(original_images[b_id])
        file_path = os.path.join(save_folder, f"label_{label_B[b_id].item()}_bid_{b_id}_showname_gt_sample.png")
        image.save(file_path)
    print("Inference finished.")

# combine images
image_paths = sorted(os.listdir(save_folder))
all_img_sequences = []
all_label_sequences = []
for filter_name in selected_images:
    # add each instance
    one_seq_image_paths = sorted([os.path.join(save_folder, x) for x in image_paths if filter_name in x])
    one_seq_labels = [one_p.split('_showname_')[1].split('.')[0] for one_p in one_seq_image_paths]
    sorted_indices = [i for i, _ in sorted(enumerate(one_seq_labels), key=lambda x: x[1])]
    one_seq_image_paths = [one_seq_image_paths[i] for i in sorted_indices]
    one_seq_labels = [one_seq_labels[i] for i in sorted_indices]
    all_img_sequences.append(one_seq_image_paths)
    all_label_sequences.append(one_seq_labels)

output_image_path = os.path.join(save_folder, f"{exp_name}_ar_epoch_{load_epoch}_combined_output.png")
merge_images_sequences_with_labels(all_img_sequences, all_label_sequences, output_image_path, font_size=30)
print("Program finished!")