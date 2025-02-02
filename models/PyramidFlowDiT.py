# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# GLIDE: https://github.com/openai/glide-text2im
# MAE: https://github.com/facebookresearch/mae/blob/main/models_mae.py
# --------------------------------------------------------

import math

import numpy as np
import torch
import torch.nn as nn
from timm.models.vision_transformer import Attention, Mlp, PatchEmbed
from models.guided_diffusion.unet import *
from models.DiT import DiT_models
# from models.DiT import TimestepEmbedder, modulate, LabelEmbedder, DiTBlock, FinalLayer


# class DiT(nn.Module):
#     """
#     Diffusion model with a Transformer backbone.
#     """
#     def __init__(
#         self,
#         img_resolution=32,
#         patch_size=2,
#         in_channels=4,
#         hidden_size=1152,
#         depth=28,
#         num_heads=16,
#         mlp_ratio=4.0,
#         label_dropout=0.1,
#         num_classes=1000,
#         learn_sigma=False,
#     ):
#         super().__init__()
#         self.img_resolution = img_resolution
#         self.learn_sigma = learn_sigma
#         self.in_channels = in_channels
#         self.out_channels = in_channels * 2 if learn_sigma else in_channels
#         self.patch_size = patch_size
#         self.num_heads = num_heads
#         self.num_classes = num_classes
#         self.enable_gradient_checkpointing = False

#         self.x_embedder = nn.ModuleList([PatchEmbed(one_scale_resolution, patch_size, in_channels, hidden_size, bias=True) for one_scale_resolution in self.img_resolution])
#         self.t_embedder = TimestepEmbedder(hidden_size)
#         self.y_embedder = LabelEmbedder(num_classes, hidden_size, label_dropout)
#         num_patches = [embedder.num_patches for embedder in self.x_embedder]
#         # Will use fixed sin-cos embedding:
#         self.pos_embed = nn.ParameterList([
#             nn.Parameter(torch.zeros(1, num_patch, hidden_size), requires_grad=False)
#             for num_patch in num_patches
#         ])
#         # will have a redundant model for num_levels = 2
#         self.blocks_0 = nn.ModuleList([DiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio) for _ in range(depth)])
#         self.blocks_1 = nn.ModuleList([DiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio) for _ in range(depth)])
#         self.blocks_2 = nn.ModuleList([DiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio) for _ in range(depth)])
#         self.final_layer_0 = FinalLayer(hidden_size, patch_size, self.out_channels)
#         self.final_layer_1 = FinalLayer(hidden_size, patch_size, self.out_channels)
#         self.final_layer_2 = FinalLayer(hidden_size, patch_size, self.out_channels)
#         self.initialize_weights()

#     def set_gradient_checkpointing(self):
#         self.enable_gradient_checkpointing = True

#     def initialize_weights(self):
#         # Initialize transformer layers:
#         def _basic_init(module):
#             if isinstance(module, nn.Linear):
#                 torch.nn.init.xavier_uniform_(module.weight)
#                 if module.bias is not None:
#                     nn.init.constant_(module.bias, 0)

#         self.apply(_basic_init)

#         # Initialeeize (and freeze) pos_embed by sin-cos embedding:
#         for i, embed in enumerate(self.x_embedder):
#             pos_embed = get_2d_sincos_pos_embed(self.pos_embed[i].shape[-1], int(embed.num_patches ** 0.5))
#             self.pos_embed[i].data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

#         # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
#         for embed in self.x_embedder:
#             w = embed.proj.weight.data
#             nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
#             nn.init.constant_(embed.proj.bias, 0)

#         # Initialize label embedding table:
#         nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)

#         # Initialize timestep embedding MLP:
#         nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
#         nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

#         # Zero-out adaLN modulation layers in DiT blocks:
#         for block in self.blocks_0 + self.blocks_1 + self.blocks_2:
#             nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
#             nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

#         # Zero-out output layers:
#         for final_layer in [self.final_layer_0, self.final_layer_1, self.final_layer_2]:
#             nn.init.constant_(final_layer.adaLN_modulation[-1].weight, 0)
#             nn.init.constant_(final_layer.adaLN_modulation[-1].bias, 0)
#             nn.init.constant_(final_layer.linear.weight, 0)
#             nn.init.constant_(final_layer.linear.bias, 0)

#     def unpatchify(self, x):
#         """
#         x: (N, T, patch_size**2 * C)
#         imgs: (N, H, W, C)
#         """
#         c = self.out_channels
#         p = self.patch_size
#         h = w = int(x.shape[1] ** 0.5)
#         assert h * w == x.shape[1]

#         x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
#         x = torch.einsum("nhwpqc->nchpwq", x)
#         imgs = x.reshape(shape=(x.shape[0], c, h * p, h * p))
#         return imgs

#     def ckpt_wrapper(self, module):
#         def ckpt_forward(*inputs):
#             outputs = module(*inputs)
#             return outputs

#         return ckpt_forward

#     def forward(self, t, x, y=None, scale_selector=None, **kwargs):
#         """
#         Forward pass of DiT.
#         x: (N, C, H, W) tensor of spatial inputs (images or latent representations of images)
#         t: (N,) tensor of diffusion timesteps
#         y: (N,) tensor of class labels
#         """
#         assert scale_selector is not None, "scale_selector must be provided"
#         if y is None:
#             y = torch.ones(x.size(0), dtype=torch.long, device=x.device) * (self.y_embedder.get_in_channels() - 1)
#         x = self.x_embedder[scale_selector](x) + self.pos_embed[scale_selector]  # (N, T, D), where T = H * W / patch_size ** 2
#         t = self.t_embedder(t)  # (N, D)
#         y = self.y_embedder(y, self.training)  # (N, D)
#         c = t + y  # (N, D)
#         cur_scale_blocks = getattr(self, f"blocks_{scale_selector}")
#         for block in cur_scale_blocks:
#             if not self.enable_gradient_checkpointing:
#                 x = block(x, c)  # (N, T, D)
#             else:
#                 x = torch.utils.checkpoint.checkpoint(self.ckpt_wrapper(block), x, c)
#         cur_scale_final_layer = getattr(self, f"final_layer_{scale_selector}")
#         x = cur_scale_final_layer(x, c)  # (N, T, patch_size ** 2 * out_channels)
#         x = self.unpatchify(x)  # (N, out_channels, H, W)
#         return x

#     def forward_with_cfg(self, t, x, y=None, cfg_scale=1.0, scale_selector=None, **kwargs):
#         """
#         Forward pass of DiT, but also batches the unconditional forward pass for classifier-free guidance.
#         """
#         assert scale_selector is not None, "scale_selector must be provided"
#         # https://github.com/openai/glide-text2im/blob/main/notebooks/text2im.ipynb
#         half = x[: len(x) // 2]
#         combined = torch.cat([half, half], dim=0)
#         model_out = self.forward(t, combined, y, scale_selector=scale_selector)
#         # For exact reproducibility reasons, we apply classifier-free guidance on only
#         # three channels by default. The standard approach to cfg applies it to all channels.
#         # This can be done by uncommenting the following line and commenting-out the line following that.
#         eps, rest = model_out[:, : self.in_channels], model_out[:, self.in_channels :]
#         # eps, rest = model_out[:, :3], model_out[:, 3:]
#         cond_eps, uncond_eps = torch.split(eps, len(eps) // 2, dim=0)
#         half_eps = uncond_eps + cfg_scale * (cond_eps - uncond_eps)
#         eps = torch.cat([half_eps, half_eps], dim=0)
#         return torch.cat([eps, rest], dim=1)


# #################################################################################
# #                   Sine/Cosine Positional Embedding Functions                  #
# #################################################################################
# # https://github.com/facebookresearch/mae/blob/main/util/pos_embed.py


# def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False, extra_tokens=0):
#     """
#     grid_size: int of the grid height and width
#     return:
#     pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
#     """
#     grid_h = np.arange(grid_size, dtype=np.float32)
#     grid_w = np.arange(grid_size, dtype=np.float32)
#     grid = np.meshgrid(grid_w, grid_h)  # here w goes first
#     grid = np.stack(grid, axis=0)

#     grid = grid.reshape([2, 1, grid_size, grid_size])
#     pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
#     if cls_token and extra_tokens > 0:
#         pos_embed = np.concatenate([np.zeros([extra_tokens, embed_dim]), pos_embed], axis=0)
#     return pos_embed


# def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
#     assert embed_dim % 2 == 0

#     # use half of dimensions to encode grid_h
#     emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
#     emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)

#     emb = np.concatenate([emb_h, emb_w], axis=1)  # (H*W, D)
#     return emb


# def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
#     """
#     embed_dim: output dimension for each position
#     pos: a list of positions to be encoded: size (M,)
#     out: (M, D)
#     """
#     assert embed_dim % 2 == 0
#     omega = np.arange(embed_dim // 2, dtype=np.float64)
#     omega /= embed_dim / 2.0
#     omega = 1.0 / 10000**omega  # (D/2,)

#     pos = pos.reshape(-1)  # (M,)
#     out = np.einsum("m,d->md", pos, omega)  # (M, D/2), outer product

#     emb_sin = np.sin(out)  # (M, D/2)
#     emb_cos = np.cos(out)  # (M, D/2)

#     emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
#     return emb


# #################################################################################
# #                                   DiT Configs                                  #
# #################################################################################


# def DiT_XL_2(**kwargs):
#     return DiT(depth=28, hidden_size=1152, patch_size=2, num_heads=16, **kwargs)


# def DiT_XL_4(**kwargs):
#     return DiT(depth=28, hidden_size=1152, patch_size=4, num_heads=16, **kwargs)


# def DiT_XL_8(**kwargs):
#     return DiT(depth=28, hidden_size=1152, patch_size=8, num_heads=16, **kwargs)


# def DiT_L_2(**kwargs):
#     return DiT(depth=24, hidden_size=1024, patch_size=2, num_heads=16, **kwargs)


# def DiT_L_4(**kwargs):
#     return DiT(depth=24, hidden_size=1024, patch_size=4, num_heads=16, **kwargs)


# def DiT_L_8(**kwargs):
#     return DiT(depth=24, hidden_size=1024, patch_size=8, num_heads=16, **kwargs)


# def DiT_B_2(**kwargs):
#     return DiT(depth=12, hidden_size=768, patch_size=2, num_heads=12, **kwargs)


# def DiT_B_4(**kwargs):
#     return DiT(depth=12, hidden_size=768, patch_size=4, num_heads=12, **kwargs)


# def DiT_B_8(**kwargs):
#     return DiT(depth=12, hidden_size=768, patch_size=8, num_heads=12, **kwargs)


# def DiT_S_2(**kwargs):
#     return DiT(depth=12, hidden_size=384, patch_size=2, num_heads=6, **kwargs)


# def DiT_S_4(**kwargs):
#     return DiT(depth=12, hidden_size=384, patch_size=4, num_heads=6, **kwargs)


# def DiT_S_8(**kwargs):
#     return DiT(depth=12, hidden_size=384, patch_size=8, num_heads=6, **kwargs)


# DiT_models = {
#     "DiT-XL/2": DiT_XL_2,
#     "DiT-XL/4": DiT_XL_4,
#     "DiT-XL/8": DiT_XL_8,
#     "DiT-L/2": DiT_L_2,
#     "DiT-L/4": DiT_L_4,
#     "DiT-L/8": DiT_L_8,
#     "DiT-B/2": DiT_B_2,
#     "DiT-B/4": DiT_B_4,
#     "DiT-B/8": DiT_B_8,
#     "DiT-S/2": DiT_S_2,
#     "DiT-S/4": DiT_S_4,
#     "DiT-S/8": DiT_S_8,
# }

class MultiScaleUNetModel(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        kwargs['num_classes'] = kwargs['num_classes'] + 1  # make label embedder larger than 1
        self.unet1 = UNetModel(*args, **kwargs)
        self.unet2 = UNetModel(*args, **kwargs)
        self.unet3 = UNetModel(*args, **kwargs)

    def forward(self, timesteps, x, y=None, scale_selector=None, return_emb=False):
        """
        Apply the model to an input batch.

        :param x: an [N x C x ...] Tensor of inputs.
        :param timesteps: a 1-D batch of timesteps.
        :param y: an [N] Tensor of labels, if class-conditional
        """
        assert scale_selector is not None, "scale_selector must be provided"
        if scale_selector == 0:
            return self.unet1(timesteps, x, y, return_emb)
        elif scale_selector == 1:
            return self.unet2(timesteps, x, y, return_emb)
        elif scale_selector == 2:
            return self.unet3(timesteps, x, y, return_emb)
    
    def forward_with_cfg(self, timesteps, x, y=None, cfg_scale=1.0, scale_selector=None):
        """
        Apply the model to an input batch.

        :param x: an [N x C x ...] Tensor of inputs.
        :param timesteps: a 1-D batch of timesteps.
        :param y: an [N] Tensor of labels, if class-conditional
        """
        assert scale_selector is not None, "scale_selector must be provided"
        half = x[: len(x) // 2]
        combined = torch.cat([half, half], dim=0)
        if scale_selector == 0:
            model_out = self.unet1(timesteps, combined, y)
            in_channels = self.unet1.in_channels
        elif scale_selector == 1:
            model_out = self.unet2(timesteps, combined, y)
            in_channels = self.unet2.in_channels
        elif scale_selector == 2:
            model_out = self.unet3(timesteps, combined, y)
            in_channels = self.unet3.in_channels
        # For exact reproducibility reasons, we apply classifier-free guidance on only
        # three channels by default. The standard approach to cfg applies it to all channels.
        # This can be done by uncommenting the following line and commenting-out the line following that.
        eps, rest = model_out[:, : in_channels], model_out[:, in_channels :]
        # eps, rest = model_out[:, :3], model_out[:, 3:]
        cond_eps, uncond_eps = torch.split(eps, len(eps) // 2, dim=0)
        half_eps = uncond_eps + cfg_scale * (cond_eps - uncond_eps)
        eps = torch.cat([half_eps, half_eps], dim=0)
        return torch.cat([eps, rest], dim=1)


def get_flow_model(config):
    if config.layout:
       raise NotImplementedError("Layout-based models are not supported in this snippet.")
    else:
        model = MultiScaleUNetModel(
            image_size=config.image_size // 8,
            in_channels=config.num_in_channels,
            model_channels=config.nf,
            out_channels=config.num_out_channels,
            num_res_blocks=config.num_res_blocks,
            attention_resolutions=config.attn_resolutions,
            dropout=config.dropout,
            channel_mult=config.ch_mult,
            conv_resample=config.resamp_with_conv,
            dims=2,
            num_classes=config.num_classes,
            use_checkpoint=False,
            use_fp16=False,
            num_heads=config.num_heads,
            num_head_channels=config.num_head_channels,
            num_heads_upsample=config.num_head_upsample,
            use_scale_shift_norm=config.use_scale_shift_norm,
            resblock_updown=config.resblock_updown,
            use_new_attention_order=config.use_new_attention_order,
        )

    return model


def multi_scale_create_network(config):
    if config.use_origin_adm:
        # todo: implement this
        return get_flow_model(config)

    if "DiT" not in config.model_type:
        raise RuntimeError("Only DiT models are supported when calling this function.")
    
    if "MultiScale" in config.model_type:
        raise RuntimeError("MultiScale DiT models are not supported in this snippet.")
    else:
        largest_size = config.image_size // config.f  # 32 for latent
        if config.num_levels == 2:
            image_resolution = [largest_size, largest_size // 2]
        else:
            image_resolution = [largest_size, largest_size // 2, largest_size // 4]
        dit_models = [DiT_models[config.model_type](
            img_resolution=one_resolution,
            in_channels=config.num_in_channels,
            label_dropout=config.label_dropout,
            num_classes=config.num_classes,
        ) for one_resolution in image_resolution]
    return dit_models