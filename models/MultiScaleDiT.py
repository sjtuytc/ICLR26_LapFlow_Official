import torch
import torch.nn as nn
import numpy as np
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from models.DiT import modulate, TimestepEmbedder, LabelEmbedder, FinalLayer, get_2d_sincos_pos_embed
# from .modeling_dit import *
from models.rope_embed import apply_rotary_emb, compute_axial_cis
from timm.models.vision_transformer import PatchEmbed, Mlp
import argparse
from functools import partial


# automatically import fused operators
dropout_add_layer_norm = fused_mlp_func = memory_efficient_attention = flash_attn_func = None
# try:
#     from flash_attn.ops.layer_norm import dropout_add_layer_norm
#     from flash_attn.ops.fused_dense import fused_mlp_func
# except ImportError: pass
# # automatically import faster attention implementations
# try: from xformers.ops import memory_efficient_attention
# except ImportError: pass
# try: from flash_attn import flash_attn_func              # qkv: BLHc, ret: BLHcq
# except ImportError: pass
from torch.nn.functional import scaled_dot_product_attention as slow_attn    # q, k, v: BHLc


class SelfAttention(nn.Module):
    def __init__(
        self, patch_nums, embed_dim=768, num_heads=12, use_mot=False,
        attn_drop=0., proj_drop=0., attn_l2_norm=False, flash_if_available=False,
    ):
        super().__init__()
        self.patch_nums, self.num_levels = patch_nums, len(patch_nums)
        assert embed_dim % num_heads == 0
        self.use_mot = use_mot
        self.num_heads, self.head_dim = num_heads, embed_dim // num_heads  # =64
        self.attn_l2_norm = attn_l2_norm  # todo: check this option
        if self.attn_l2_norm:
            self.scale = 1
            self.scale_mul_1H11 = nn.Parameter(torch.full(size=(1, self.num_heads, 1, 1), fill_value=4.0).log(), requires_grad=True)
            self.max_scale_mul = torch.log(torch.tensor(100)).item()
        else:
            self.scale = 0.25 / math.sqrt(self.head_dim)
        
        if self.use_mot:
            self.mat_qkvs = nn.ModuleList([nn.Linear(embed_dim, embed_dim * 3, bias=False) for _ in range(len(patch_nums))])
            self.q_biases = nn.ParameterList([nn.Parameter(torch.zeros(embed_dim)) for _ in range(len(patch_nums))])
            self.v_biases = nn.ParameterList([nn.Parameter(torch.zeros(embed_dim)) for _ in range(len(patch_nums))])
            for i in range(len(patch_nums)):
                self.register_buffer(f'zero_k_bias_{i}', torch.zeros(embed_dim))
            self.projs = nn.ModuleList([nn.Linear(embed_dim, embed_dim) for _ in range(len(patch_nums))])
        else:
            self.mat_qkv = nn.Linear(embed_dim, embed_dim * 3, bias=False)
            self.q_bias, self.v_bias = nn.Parameter(torch.zeros(embed_dim)), nn.Parameter(torch.zeros(embed_dim))
            self.register_buffer('zero_k_bias', torch.zeros(embed_dim))
            self.proj = nn.Linear(embed_dim, embed_dim)
        self.proj_drop = nn.Dropout(proj_drop, inplace=True) if proj_drop > 0 else nn.Identity()
        self.attn_drop: float = attn_drop
        # todo: check flash attention
        self.using_flash = flash_if_available and flash_attn_func is not None
        self.using_xform = flash_if_available and memory_efficient_attention is not None
        # only used during inference
        self.caching, self.cached_k, self.cached_v = False, None, None
    
    def kv_caching(self, enable: bool): self.caching, self.cached_k, self.cached_v = enable, None, None
    
    # NOTE: attn_bias is None during inference because kv cache is enabled
    def forward(self, x, attn_bias,use_rope=False, freqs_cis=None):
        if self.use_mot:
            qkv = [F.linear(input=x[scale_id], weight=self.mat_qkvs[scale_id + self.num_levels - len(x)].weight, 
                             bias=torch.cat((self.q_biases[scale_id + self.num_levels - len(x)], 
                                             getattr(self, f'zero_k_bias_{scale_id + self.num_levels - len(x)}'), self.v_biases[scale_id + self.num_levels - len(x)]))) 
                   for scale_id in range(len(x))]
            B, L, C = torch.cat(x, dim=1).shape
            qkv = torch.cat(qkv, dim=1).view(B, L, 3, self.num_heads, self.head_dim)
        else:
            B, L, C = x.shape
            qkv = F.linear(input=x, weight=self.mat_qkv.weight, bias=torch.cat((self.q_bias, self.zero_k_bias, self.v_bias))).view(B, L, 3, self.num_heads, self.head_dim)
            if use_rope:
                q,k,v=qkv[:,:,0], qkv[:,:,1], qkv[:,:,2] # q,k,v: BLHc
                freqs_cis = freqs_cis.to(qkv.device)
                # transpose into BHLc
                q = q.permute(0, 2, 1, 3).contiguous() # BHLc   
                k = k.permute(0, 2, 1, 3).contiguous() # BHLc
                q,k = apply_rotary_emb(q,k, freqs_cis=freqs_cis)
                # transpose back
                q = q.permute(0, 2, 1, 3).contiguous() # BLHc
                k = k.permute(0, 2, 1, 3).contiguous() # BLHc
                qkv = torch.stack([q, k, v], dim=2) # BL3Hc
        main_type = qkv.dtype
        # qkv: BL3Hc
        using_flash = self.using_flash and attn_bias is None and qkv.dtype != torch.float32
        if using_flash or self.using_xform: q, k, v = qkv.unbind(dim=2); dim_cat = 1   # q or k or v: BLHc
        else: q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(dim=0); dim_cat = 2               # q or k or v: BHLc
        
        if self.attn_l2_norm:
            scale_mul = self.scale_mul_1H11.clamp_max(self.max_scale_mul).exp()
            if using_flash or self.using_xform: scale_mul = scale_mul.transpose(1, 2)  # 1H11 to 11H1
            q = F.normalize(q, dim=-1).mul(scale_mul)
            k = F.normalize(k, dim=-1)
        
        if self.caching:
            if self.cached_k is None: self.cached_k = k; self.cached_v = v
            else: k = self.cached_k = torch.cat((self.cached_k, k), dim=dim_cat); v = self.cached_v = torch.cat((self.cached_v, v), dim=dim_cat)
        
        dropout_p = self.attn_drop if self.training else 0.0
        if using_flash:
            oup = flash_attn_func(q.to(dtype=main_type), k.to(dtype=main_type), v.to(dtype=main_type), dropout_p=dropout_p, softmax_scale=self.scale).view(B, L, C)
        elif self.using_xform:
            oup = memory_efficient_attention(q.to(dtype=main_type), k.to(dtype=main_type), v.to(dtype=main_type), attn_bias=None if attn_bias is None else attn_bias.to(dtype=main_type).expand(B, self.num_heads, -1, -1), p=dropout_p, scale=self.scale).view(B, L, C)
        else:
            oup = slow_attn(query=q, key=k, value=v, scale=self.scale, attn_mask=attn_bias, dropout_p=dropout_p).transpose(1, 2).reshape(B, L, C)
        if self.use_mot:
            oup = oup.split([ele.shape[1] for ele in x], dim=1)
            return [self.proj_drop(self.projs[idx + self.num_levels - len(x)](oup[idx])) for idx in range(len(x))]
        else:
            return self.proj_drop(self.proj(oup))
        # attn = (q @ k.transpose(-2, -1)).add_(attn_bias + self.local_rpb())  # BHLc @ BHcL => BHLL
        # attn = self.attn_drop(attn.softmax(dim=-1))
        # oup = (attn @ v).transpose_(1, 2).reshape(B, L, -1)     # BHLL @ BHLc = BHLc => BLHc => BLC

    def extra_repr(self) -> str:
        return f'using_flash={self.using_flash}, using_xform={self.using_xform}, attn_l2_norm={self.attn_l2_norm}'


class MultiScaleDiTBlock(nn.Module):
    def __init__(self, patch_nums, hidden_size, num_heads, patch_size, mlp_ratio=4.0, use_mask=True, use_mot=False, **block_kwargs):
        super().__init__()
        self.use_mot = use_mot
        self.attn = SelfAttention(patch_nums=patch_nums, embed_dim=hidden_size, num_heads=num_heads, use_mot=use_mot, **block_kwargs)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        if self.use_mot:
            self.norm1s = nn.ModuleList([nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6) for _ in range(len(patch_nums))])
            self.norm2s = nn.ModuleList([nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6) for _ in range(len(patch_nums))])
            self.mlps = nn.ModuleList([Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0) for _ in range(len(patch_nums))])
            self.adaLN_modulations = nn.ModuleList([nn.Sequential(
                nn.SiLU(),
                nn.Linear(hidden_size, 6 * hidden_size, bias=True)
            ) for _ in range(len(patch_nums))])
        else:
            self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
            self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
            self.mlp = Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0)
            self.adaLN_modulation = nn.Sequential(
                nn.SiLU(),
                nn.Linear(hidden_size, 6 * hidden_size, bias=True)
            )
        self.patch_nums = patch_nums
        self.num_levels = len(patch_nums)
        self.patch_num_sum = sum([ele**2 for ele in self.patch_nums])
        self.use_mask = use_mask
        # multi scale version, casual mask
        self.T_sum = sum([(ele // patch_size)**2 for ele in self.patch_nums])
        d = torch.cat([torch.full((pn*pn // patch_size ** 2,), i) for i, pn in enumerate(self.patch_nums)]).view(1, self.T_sum, 1)
        dT = d.transpose(1, 2)
        if not use_mot:  # for compatibility, remove in future
            lvl_1L = dT[:, 0].contiguous()
            self.register_buffer('lvl_1L', lvl_1L)
        casual_mask = torch.where(d <= dT, 0., -torch.inf).reshape(1, 1, self.T_sum, self.T_sum)
        self.register_buffer('casual_mask', casual_mask.contiguous())

    def forward(self, x, c, pad_mask_list=None, use_rope=False, freqs_cis=None):
        if self.use_mot:
            modulated_x = []
            gate_msas, shift_mlps, scale_mlps, gate_mlps = [], [], [], []
            for idx, cur_x in enumerate(x):
                cur_real_idx = idx + self.num_levels - len(x)
                shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulations[cur_real_idx](c).chunk(6, dim=1)
                gate_msas.append(gate_msa)
                shift_mlps.append(shift_mlp)
                scale_mlps.append(scale_mlp)
                gate_mlps.append(gate_mlp)
                cur_x = modulate(self.norm1s[cur_real_idx](cur_x), shift_msa, scale_msa)
                modulated_x.append(cur_x)
            
            if self.use_mask:
                T_sum = torch.cat(modulated_x, dim=1).shape[1]
                attn_mask = self.casual_mask[:, :, -T_sum:, -T_sum:]
                if pad_mask_list is not None:
                    pad_mask_matrix = torch.zeros_like(attn_mask)
                    pad_mask_matrix = pad_mask_matrix.masked_fill(pad_mask_list == 1, -torch.inf)
                    attn_mask = attn_mask + pad_mask_matrix
            else:
                attn_mask = None
            global_attn_x = self.attn(x=modulated_x, attn_bias=attn_mask)
            for idx, _ in enumerate(global_attn_x):
                cur_real_idx = idx + self.num_levels - len(x)
                x[idx] = x[idx] + gate_msas[idx].unsqueeze(1) * global_attn_x[idx]
                modulated_x_before_mlp = modulate(self.norm2s[cur_real_idx](x[idx]), shift_mlps[idx], scale_mlps[idx])
                x[idx] = x[idx] + gate_mlps[idx].unsqueeze(1) * self.mlps[cur_real_idx](modulated_x_before_mlp)
        else:
            if self.use_mask:
                bs, T_sum = x.shape[0], x.shape[1]
                attn_mask = self.casual_mask[:, :, -T_sum:, -T_sum:]
                if pad_mask_list is not None and len(pad_mask_list) > 0:
                    pad_mask_list = pad_mask_list[:, None, None, :].expand(bs, 1, T_sum, T_sum)
                    pad_mask_matrix = torch.zeros_like(pad_mask_list).to(dtype=torch.float32)
                    pad_mask_matrix = pad_mask_matrix.masked_fill(pad_mask_list == 1, -torch.inf)
                    attn_mask = attn_mask + pad_mask_matrix
            else:
                attn_mask = None
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
            x = x + gate_msa.unsqueeze(1) * self.attn(x=modulate(self.norm1(x), shift_msa, scale_msa), attn_bias=attn_mask, use_rope=use_rope, freqs_cis=freqs_cis)
            x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class MultiScaleDiT(nn.Module):
    def __init__(
        self,
        input_size=32,
        patch_size=2,
        in_channels=4,
        hidden_size=1152,
        depth=28,
        num_heads=16,
        mlp_ratio=4.0,
        class_dropout_prob=0.1,
        num_classes=1000,
        learn_sigma=False,
        use_mask=False,
        use_mot=False,
        use_rope=False,
        rope_theta=10000.00
    ):
        super().__init__()
        self.input_size = input_size
        self.num_levels = len(input_size)
        self.learn_sigma = learn_sigma
        self.in_channels = in_channels
        self.out_channels = in_channels * 2 if learn_sigma else in_channels
        self.patch_size = patch_size
        self.num_heads = num_heads
        self.use_mask = use_mask
        self.use_mot = use_mot
        self.use_rope = use_rope
        self.hidden_size = hidden_size

        # multi-scale settings
        self.L = sum([ele**2 for ele in self.input_size])
        self.T_sum = sum([(ele // patch_size)**2 for ele in self.input_size])
        self.x_embedder = nn.ModuleList([PatchEmbed(scale_size, patch_size, in_channels, hidden_size, bias=True) for scale_size in self.input_size])
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.y_embedder = LabelEmbedder(num_classes, hidden_size, class_dropout_prob)
        
        # Will use fixed sin-cos embedding
        num_patches = [embedder.num_patches for embedder in self.x_embedder]
        self.pos_embed = nn.ParameterList([
            nn.Parameter(torch.zeros(1, num_patch, hidden_size), requires_grad=False)
            for num_patch in num_patches
        ])

        # This is the global attention block
        self.blocks = nn.ModuleList([
                MultiScaleDiTBlock(self.input_size, hidden_size, num_heads, patch_size, 
                                   mlp_ratio=mlp_ratio, use_mask=use_mask, use_mot=use_mot) for _ in range(depth)
            ])
        if self.use_mot:
            self.final_layers = nn.ModuleList([FinalLayer(hidden_size, patch_size, self.out_channels) for _ in self.input_size])
        else:
            self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels)
        self.initialize_weights()
        self.dtype = next(self.parameters()).dtype 
        self.sample_size = hidden_size
        
        # initi rope embedding
        if self.use_rope:
            print('using rotary positional encoding...')
            self.freqs_cis=[]
            self.rope_norm = self.input_size[-1] # use the largest resolution
            self.compute_cis = partial(compute_axial_cis, dim=hidden_size//num_heads, theta=rope_theta, normalize=self.rope_norm)
            pns = [in_size // patch_size for in_size in self.input_size]
            for pn in pns:
                freqs_cis = self.compute_cis(end_x = pn, end_y = pn)
                self.freqs_cis.append(freqs_cis)
            self.freqs_cis=torch.cat(self.freqs_cis,dim=0)
        else:
            self.freqs_cis = None

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # Initialeeize (and freeze) pos_embed by sin-cos embedding:
        for i, embed in enumerate(self.x_embedder):
            pos_embed = get_2d_sincos_pos_embed(self.pos_embed[i].shape[-1], int(embed.num_patches ** 0.5))
            self.pos_embed[i].data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))
        
        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
        for embed in self.x_embedder:
            w = embed.proj.weight.data
            nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
            nn.init.constant_(embed.proj.bias, 0)

        # Initialize label embedding table:
        nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)

        # Initialize timestep embedding MLP:
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # Zero-out adaLN modulation layers in DiT blocks:
        if self.use_mot:
            for block in self.blocks:
                for adaLN_modulation in block.adaLN_modulations:
                    nn.init.constant_(adaLN_modulation[-1].weight, 0)
                    nn.init.constant_(adaLN_modulation[-1].bias, 0)
        else:
            for block in self.blocks:
                nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
                nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out output layers:
        if self.use_mot:
            for final_layer in self.final_layers:
                nn.init.constant_(final_layer.adaLN_modulation[-1].weight, 0)
                nn.init.constant_(final_layer.adaLN_modulation[-1].bias, 0)
                nn.init.constant_(final_layer.linear.weight, 0)
                nn.init.constant_(final_layer.linear.bias, 0)
        else:
            nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
            nn.init.constant_(self.final_layer.linear.weight, 0)
            nn.init.constant_(self.final_layer.linear.bias, 0)

    def unpatchify(self, x):
        """
        x: (N, T, patch_size**2 * C)
        imgs: (N, H, W, C)
        """
        c = self.out_channels
        p = self.patch_size
        h = w = int(x.shape[1] ** 0.5)
        assert h * w == x.shape[1]

        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(x.shape[0], c, h * p, h * p))
        return imgs

    def forward(self, t, x_list, var_scale=None, y=None, pad_masks=None):
        """
        Forward pass of DiT.
        input x_list: a list of x of different spatial inputs
        x: (N, C, H, W) tensor of spatial inputs (images or latent representations of images)
        t: (N,) tensor of diffusion timesteps
        y: (N,) tensor of class labels
        """
        assert type(x_list) == list or type(x_list) == tuple, "the input of MultiScaleDiT should be a list of tensors"
        assert var_scale is None or type(var_scale) == list
        if var_scale is not None:
            x_list = [one_x / one_scale for one_x, one_scale in zip(x_list, var_scale)]
        output_list, pad_masks_list = [], []
        for i, x in enumerate(x_list):
            cur_real_idx = i + self.num_levels - len(x_list)
            if not self.use_rope:
                output_list.append(self.x_embedder[cur_real_idx](x) + self.pos_embed[cur_real_idx]) # T = H * W / patch_size ** 2
            else:
                output_list.append(self.x_embedder[cur_real_idx](x)) # T = H * W / patch_size ** 2
            # else: # use rope
            #     b, c, h, w = x.shape
            #     max_res = self.input_size[-1] # use the largest resolution
            #     x_embed = self.x_embedder[cur_real_idx](x)
            #     freqs_cis = compute_axial_cis(dim=self.hidden_size, end_x=h, end_y=w, normalize=max_res)
            #     x_embed = apply_rotary_emb(x_embed, freqs_cis)
            #     output_list.append()
            if pad_masks is not None:
                pad_masks_list.append(pad_masks[i].unsqueeze(-1) * torch.ones(x.shape[0], output_list[-1].shape[1], dtype=torch.bool, device=pad_masks[i].device))
        t = self.t_embedder(t)                   # (N, D)
        y = self.y_embedder(y, self.training)    # (N, D)
        c = t + y                                # (N, D)
        if self.use_mot:
            x = output_list
            for block in self.blocks:
                x = block(x, c)         # (N, T_sum, D)
            res_list = []
            for idx, cur_x in enumerate(x):
                res_list.append(self.unpatchify(self.final_layers[i + self.num_levels - len(x)](cur_x, c)))
        else:  # this is not supported
            x = torch.cat(output_list, dim=1)        # (N, T_sum, D)
            if pad_masks is not None:
                pad_masks_list = torch.cat(pad_masks_list, dim=1)
            for block in self.blocks:
                x = block(x, c, pad_masks_list, self.use_rope, self.freqs_cis)                      # (N, T_sum, D)
            # Compute split sizes based on output_list
            split_sizes = [one_output.shape[1] for one_output in output_list]

            # Efficiently slice x using torch.split
            res_list = list(torch.split(x, split_sizes, dim=1))

            # Apply final_layer and unpatchify in a single loop
            res_list = [self.unpatchify(self.final_layer(res, c)) for res in res_list]
        if var_scale is not None:
            res_list = [one_res * one_scale for one_res, one_scale in zip(res_list, var_scale)]
        return tuple(res_list)

    def forward_with_cfg(self, t, x_list, var_scale=None, y=None, cfg_scale=None):
        """
        Forward pass of DiT, but also batches the unconditional forward pass for classifier-free guidance.
        """
        if var_scale is not None:
            x_list = [one_x / one_scale for one_x, one_scale in zip(x_list, var_scale)]
        assert type(x_list) == list or type(x_list) == tuple, "the input of MultiScaleDiT should be a list of tensors"
        # https://github.com/openai/glide-text2im/blob/main/notebooks/text2im.ipynb
        combined_list = []
        for i, x in enumerate(x_list):
            half = x[: len(x) // 2]
            combined = torch.cat([half, half], dim=0)
            combined_list.append(combined)
        model_out_list = self.forward(t=t, x_list=combined_list, var_scale=var_scale, y=y)
        model_out_list = list(model_out_list)
        # For exact reproducibility reasons, we apply classifier-free guidance on only
        # three channels by default. The standard approach to cfg applies it to all channels.
        # This can be done by uncommenting the following line and commenting-out the line following that.
        # eps, rest = model_out[:, :self.in_channels], model_out[:, self.in_channels:]
        for i, model_out in enumerate(model_out_list):
            eps, rest = model_out[:, :3], model_out[:, 3:]
            cond_eps, uncond_eps = torch.split(eps, len(eps) // 2, dim=0)
            half_eps = uncond_eps + cfg_scale * (cond_eps - uncond_eps)
            eps = torch.cat([half_eps, half_eps], dim=0)
            model_out_list[i] = torch.cat([eps, rest], dim=1)
        if var_scale is not None:
            model_out_list = [one_res * one_scale for one_res, one_scale in zip(model_out_list, var_scale)]
        return tuple(model_out_list)
    
    @property
    def device(self):
        return next(self.parameters()).device
    

#################################################################################
#                                   MultiScaleDiT Configs                                  #
#################################################################################

def MultiScaleDiT_XL_2(**kwargs):
    return MultiScaleDiT(depth=28, hidden_size=1152, patch_size=2, num_heads=16, **kwargs)

def MultiScaleDiT_XL_4(**kwargs):
    return MultiScaleDiT(depth=28, hidden_size=1152, patch_size=4, num_heads=16, **kwargs)

def MultiScaleDiT_XL_8(**kwargs):
    return MultiScaleDiT(depth=28, hidden_size=1152, patch_size=8, num_heads=16, **kwargs)

def MultiScaleDiT_L_2(**kwargs):
    return MultiScaleDiT(depth=24, hidden_size=1024, patch_size=2, num_heads=16, **kwargs)

def MultiScaleDiT_L_4(**kwargs):
    return MultiScaleDiT(depth=24, hidden_size=1024, patch_size=4, num_heads=16, **kwargs)

def MultiScaleDiT_L_8(**kwargs):
    return MultiScaleDiT(depth=24, hidden_size=1024, patch_size=8, num_heads=16, **kwargs)

def MultiScaleDiT_B_2(**kwargs):
    return MultiScaleDiT(depth=12, hidden_size=768, patch_size=2, num_heads=12, **kwargs)

def MultiScaleDiT_B_4(**kwargs):
    return MultiScaleDiT(depth=12, hidden_size=768, patch_size=4, num_heads=12, **kwargs)

def MultiScaleDiT_B_8(**kwargs):
    return MultiScaleDiT(depth=12, hidden_size=768, patch_size=8, num_heads=12, **kwargs)

def MultiScaleDiT_S_2(**kwargs):
    return MultiScaleDiT(depth=12, hidden_size=384, patch_size=2, num_heads=6, **kwargs)

def MultiScaleDiT_S_4(**kwargs):
    return MultiScaleDiT(depth=12, hidden_size=384, patch_size=4, num_heads=6, **kwargs)

def MultiScaleDiT_S_8(**kwargs):
    return MultiScaleDiT(depth=12, hidden_size=384, patch_size=8, num_heads=6, **kwargs)


MultiScaleDiT_models = {
    'DiT-XL/2': MultiScaleDiT_XL_2,  'DiT-XL/4': MultiScaleDiT_XL_4,  'DiT-XL/8': MultiScaleDiT_XL_8,
    'DiT-L/2':  MultiScaleDiT_L_2,   'DiT-L/4':  MultiScaleDiT_L_4,   'DiT-L/8':  MultiScaleDiT_L_8,
    'DiT-B/2':  MultiScaleDiT_B_2,   'DiT-B/4':  MultiScaleDiT_B_4,   'DiT-B/8':  MultiScaleDiT_B_8,
    'DiT-S/2':  MultiScaleDiT_S_2,   'DiT-S/4':  MultiScaleDiT_S_4,   'DiT-S/8':  MultiScaleDiT_S_8,
}


def create_network(config):
    if config.use_origin_adm:
        raise NotImplementedError("The original ADM model is not implemented in this code.")
    model_num_classes = config.num_classes + 1 if config.num_classes > 1 else config.num_classes # enable CFG
    return MultiScaleDiT_models[config.model_type](
        input_size=config.input_size,
        in_channels=config.num_in_channels,
        class_dropout_prob=config.label_dropout,
        num_classes=model_num_classes,
        use_mot=config.use_mot,
        use_mask=config.use_mask,
        use_rope=config.use_rope
    )

if __name__ == "__main__":
    # Test the model
    # MultiScaleDiT(depth=12, hidden_size=768, patch_size=4, num_heads=12, **kwargs)
    parser = argparse.ArgumentParser(description='MultiScaleDiT Model')
    parser.add_argument('--input_size', type=int, default=32, help='Input size of the model')
    parser.add_argument('--num_classes', type=int, default=100, help='Number of classes')
    parser.add_argument('--model_type', type=str, default='DiT-B/2', help='Model type')
    parser.add_argument('--use_origin_adm', action='store_true', help='Use original ADM model')
    parser.add_argument('--image_size', type=int, default=256, help='Image size')
    parser.add_argument('--f', type=int, default=8, help='Downsampling factor')
    parser.add_argument('--num_in_channels', type=int, default=4, help='Downsampling factor')
    parser.add_argument('--label_dropout', type=float, default=0.1, help='Downsampling factor')
    parser.add_argument('--use_mot', action='store_true')
    parser.add_argument('--use_mask', action='store_true')
    parser.add_argument('--use_rope', action='store_true')
    args = parser.parse_args()
    args.input_size = [16, 32]
    model = create_network(args).cuda()
    B = 12
    x1 = torch.randn(B, 4, 8, 8).cuda()
    x2 = torch.randn(B, 4, 16, 16).cuda()
    x3 = torch.randn(B, 4, 32, 32).cuda()
    t = torch.tensor([0]).cuda()
    y = torch.tensor([0]).cuda()

    # # test forward
    # out1 = model([x1, x2, x3], t, y)
    out1 = model(t, [x2, x3], None, y)
    # print output shapes
    for ele in out1:
        print(ele.shape)
    # out2 = model([x1, x2], t, y)
    # out3 = model([x1], t, y)
    # print(len(out2), len(out3))

    # test forward_with_cfg
    # out4 = model.forward_with_cfg([x1, x2, x3], t, y, 4)
    # for ele in out4:
        # print(ele.shape)

