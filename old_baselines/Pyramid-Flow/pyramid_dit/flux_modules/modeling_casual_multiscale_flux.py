# implemented by Zelin, not used for now because we are using the DiT
from typing import Any, Dict, List, Optional, Union
import torch
import os
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from tqdm import tqdm
from diffusers.utils.torch_utils import randn_tensor
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.modeling_utils import ModelMixin
from diffusers.utils import is_torch_version
from .modeling_normalization import AdaLayerNormContinuous
from .modeling_embedding import CombinedTimestepGuidanceTextProjEmbeddings, CombinedTimestepTextProjEmbeddings
from .modeling_flux_block import FluxTransformerBlock, FluxSingleTransformerBlock
from trainer_misc import (
    is_sequence_parallel_initialized,
    get_sequence_parallel_group,
    get_sequence_parallel_world_size,
    get_sequence_parallel_rank,
    all_to_all,
)
from .modeling_pyramid_flux import rope, EmbedND


class MultiscaleCasualFluxTransformer(ModelMixin, ConfigMixin):
    """
    The Transformer model introduced in Flux.

    Reference: https://blackforestlabs.ai/announcing-black-forest-labs/

    Parameters:
        patch_size (`int`): Patch size to turn the input data into small patches.
        in_channels (`int`, *optional*, defaults to 16): The number of channels in the input.
        num_layers (`int`, *optional*, defaults to 18): The number of layers of MMDiT blocks to use.
        num_single_layers (`int`, *optional*, defaults to 18): The number of layers of single DiT blocks to use.
        attention_head_dim (`int`, *optional*, defaults to 64): The number of channels in each head.
        num_attention_heads (`int`, *optional*, defaults to 18): The number of heads to use for multi-head attention.
        joint_attention_dim (`int`, *optional*): The number of `encoder_hidden_states` dimensions to use.
        pooled_projection_dim (`int`): Number of dimensions to use when projecting the `pooled_projections`.
    """

    _supports_gradient_checkpointing = True

    @register_to_config
    def __init__(
        self,
        patch_size: int = 1,
        in_channels: int = 64,
        num_layers: int = 19,
        num_single_layers: int = 38,
        attention_head_dim: int = 64,
        num_attention_heads: int = 24,
        joint_attention_dim: int = 4096,
        pooled_projection_dim: int = 768,
        axes_dims_rope: List[int] = [16, 24, 24] ,
        use_flash_attn: bool = False,
        use_temporal_causal: bool = True,
        interp_condition_pos: bool = True,
        use_gradient_checkpointing: bool = False,
        gradient_checkpointing_ratio: float = 0.6,
        use_casual_mask: bool = False,
        use_residual: bool = False,
    ):
        super().__init__()
        self.out_channels = in_channels
        self.use_casual_mask = use_casual_mask
        self.use_residual = use_residual
        self.inner_dim = self.config.num_attention_heads * self.config.attention_head_dim

        self.pos_embed = EmbedND(dim=self.inner_dim, theta=10000, axes_dim=axes_dims_rope)
        self.time_text_embed = CombinedTimestepTextProjEmbeddings(
            embedding_dim=self.inner_dim, pooled_projection_dim=self.config.pooled_projection_dim
        )

        self.context_embedder = nn.Linear(self.config.joint_attention_dim, self.inner_dim)
        self.x_embedder = torch.nn.Linear(self.config.in_channels, self.inner_dim)

        self.transformer_blocks = nn.ModuleList(
            [
                FluxTransformerBlock(
                    dim=self.inner_dim,
                    num_attention_heads=self.config.num_attention_heads,
                    attention_head_dim=self.config.attention_head_dim,
                    use_flash_attn=use_flash_attn,
                )
                for i in range(self.config.num_layers)
            ]
        )

        self.single_transformer_blocks = nn.ModuleList(
            [
                FluxSingleTransformerBlock(
                    dim=self.inner_dim,
                    num_attention_heads=self.config.num_attention_heads,
                    attention_head_dim=self.config.attention_head_dim,
                    use_flash_attn=use_flash_attn,
                )
                for i in range(self.config.num_single_layers)
            ]
        )

        self.norm_out = AdaLayerNormContinuous(self.inner_dim, self.inner_dim, elementwise_affine=False, eps=1e-6)
        self.proj_out = nn.Linear(self.inner_dim, patch_size * patch_size * self.out_channels, bias=True)

        self.gradient_checkpointing = use_gradient_checkpointing
        assert not self.gradient_checkpointing, "Gradient checkpointing is not supported for now"
        self.gradient_checkpointing_ratio = gradient_checkpointing_ratio

        self.use_temporal_causal = use_temporal_causal
        if self.use_temporal_causal:
            print("Using temporal causal attention")

        self.use_flash_attn = use_flash_attn
        if self.use_flash_attn:
            print("Using Flash attention")

        self.patch_size = 2   # hard-code for now

        # init weights
        self.initialize_weights()

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, (nn.Linear, nn.Conv2d, nn.Conv3d)):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # Initialize all the conditioning to normal init
        nn.init.normal_(self.time_text_embed.timestep_embedder.linear_1.weight, std=0.02)
        nn.init.normal_(self.time_text_embed.timestep_embedder.linear_2.weight, std=0.02)
        nn.init.normal_(self.time_text_embed.text_embedder.linear_1.weight, std=0.02)
        nn.init.normal_(self.time_text_embed.text_embedder.linear_2.weight, std=0.02)
        nn.init.normal_(self.context_embedder.weight, std=0.02)

        # Zero-out adaLN modulation layers in DiT blocks:
        for block in self.transformer_blocks:
            nn.init.constant_(block.norm1.linear.weight, 0)
            nn.init.constant_(block.norm1.linear.bias, 0)
            nn.init.constant_(block.norm1_context.linear.weight, 0)
            nn.init.constant_(block.norm1_context.linear.bias, 0)

        for block in self.single_transformer_blocks:
            nn.init.constant_(block.norm.linear.weight, 0)
            nn.init.constant_(block.norm.linear.bias, 0)

        # Zero-out output layers:
        nn.init.constant_(self.norm_out.linear.weight, 0)
        nn.init.constant_(self.norm_out.linear.bias, 0)
        nn.init.constant_(self.proj_out.weight, 0)
        nn.init.constant_(self.proj_out.bias, 0)

    @torch.no_grad()
    def _prepare_image_ids(self, batch_size, temp, height, width, train_height, train_width, device, start_time_stamp=0):
        latent_image_ids_B_TxHxW_3 = torch.zeros(temp, height, width, 3)

        # Temporal Rope
        latent_image_ids_B_TxHxW_3[..., 0] = latent_image_ids_B_TxHxW_3[..., 0] + torch.arange(start_time_stamp, start_time_stamp + temp)[:, None, None]

        # height Rope
        if height != train_height:
            height_pos = F.interpolate(torch.arange(train_height)[None, None, :].float(), height, mode='linear').squeeze(0, 1)
        else:
            height_pos = torch.arange(train_height).float()

        latent_image_ids_B_TxHxW_3[..., 1] = latent_image_ids_B_TxHxW_3[..., 1] + height_pos[None, :, None]

        # width rope
        if width != train_width:
            width_pos = F.interpolate(torch.arange(train_width)[None, None, :].float(), width, mode='linear').squeeze(0, 1)
        else:
            width_pos = torch.arange(train_width).float()

        latent_image_ids_B_TxHxW_3[..., 2] = latent_image_ids_B_TxHxW_3[..., 2] + width_pos[None, None, :]

        latent_image_ids_B_TxHxW_3 = latent_image_ids_B_TxHxW_3[None, :].repeat(batch_size, 1, 1, 1, 1)
        latent_image_ids_B_TxHxW_3 = rearrange(latent_image_ids_B_TxHxW_3, 'b t h w c -> b (t h w) c')

        return latent_image_ids_B_TxHxW_3.to(device=device)

    @torch.no_grad()
    def _prepare_pyramid_image_ids(self, sample_S1BCTHW, batch_size, device):
        image_ids_list_SB_TxHxW_3 = []

        for i_b, sample_1BCTHW in enumerate(sample_S1BCTHW):
            if not isinstance(sample_1BCTHW, list):
                sample_1BCTHW = [sample_1BCTHW]

            cur_image_ids_B_TxHxW_3 = []
            start_time_stamp = 0

            train_height = sample_1BCTHW[-1].shape[-2] // self.patch_size
            train_width = sample_1BCTHW[-1].shape[-1] // self.patch_size

            for clip_ in sample_1BCTHW:
                _, _, temp, height, width = clip_.shape
                height = height // self.patch_size
                width = width // self.patch_size
                cur_image_ids_B_TxHxW_3.append(self._prepare_image_ids(batch_size, temp, height, width, train_height, train_width, device, start_time_stamp=start_time_stamp))
                start_time_stamp += temp

            cur_image_ids_B_TxHxW_3 = torch.cat(cur_image_ids_B_TxHxW_3, dim=1)
            image_ids_list_SB_TxHxW_3.append(cur_image_ids_B_TxHxW_3)

        return image_ids_list_SB_TxHxW_3

    def merge_input(self, sample_S1BCTHW, encoder_hidden_length, encoder_attention_mask_BN):
        """
            Merge the input video with different resolutions into one sequence
            Sample: From low resolution to high resolution
        """
        if isinstance(sample_S1BCTHW[0], list):
            device = sample_S1BCTHW[0][-1].device
            pad_batch_size = sample_S1BCTHW[0][-1].shape[0]
        else:
            device = sample_S1BCTHW[0].device
            pad_batch_size = sample_S1BCTHW[0].shape[0]

        num_stages = len(sample_S1BCTHW)
        height_list_S = [];width_list_S = [];temp_list_S = []
        trainable_token_list_S = []

        for i_b, sample_1BCTHW in enumerate(sample_S1BCTHW):
            if isinstance(sample_1BCTHW, list):  # take the last one
                sample_1BCTHW = sample_1BCTHW[-1]
            _, _, temp, height, width = sample_1BCTHW.shape
            height = height // self.patch_size
            width = width // self.patch_size
            temp_list_S.append(temp)
            height_list_S.append(height)
            width_list_S.append(width)
            trainable_token_list_S.append(height * width * temp)

        # prepare the RoPE IDs,  
        image_ids_list_SB_TxHxW_3 = self._prepare_pyramid_image_ids(sample_S1BCTHW, pad_batch_size, device)  #[2,256,3]
        text_ids_BN3 = torch.zeros(pad_batch_size, encoder_attention_mask_BN.shape[1], 3).to(device=device) #[2,336,3]
        image_rotary_emb_BN1D22 = [self.pos_embed(image_ids_B_TxHxW_3) for image_ids_B_TxHxW_3 in image_ids_list_SB_TxHxW_3 + [text_ids_BN3]]  # [bs, seq_len, 1, head_dim // 2, 2, 2]
        image_rotary_emb_BN1D22 = torch.cat(image_rotary_emb_BN1D22, dim=1)

        if is_sequence_parallel_initialized():
            sp_group = get_sequence_parallel_group()
            sp_group_size = get_sequence_parallel_world_size()
            concat_output = True if self.training else False
            image_rotary_emb_BN1D22 = [all_to_all(x_.repeat(1, 1, sp_group_size, 1, 1, 1), sp_group, sp_group_size, scatter_dim=2, gather_dim=0, concat_output=concat_output) for x_ in image_rotary_emb_SBN1D22]
            input_ids_list_SBN3 = [all_to_all(input_ids.repeat(1, 1, sp_group_size), sp_group, sp_group_size, scatter_dim=2, gather_dim=0, concat_output=concat_output) for input_ids in input_ids_list_SBN3]
            raise NotImplementedError("This needs to be re-implemented")

        hidden_states_SBND, hidden_length_S = [], []
    
        for sample_1BCTHW in sample_S1BCTHW:
            video_tokens_BND = []

            for each_latent in sample_1BCTHW:
                each_latent = rearrange(each_latent, 'b c t h w -> b t h w c')
                each_latent = rearrange(each_latent, 'b t (h p1) (w p2) c -> b (t h w) (p1 p2 c)', p1=self.patch_size, p2=self.patch_size)
                video_tokens_BND.append(each_latent)

            video_tokens_BND = torch.cat(video_tokens_BND, dim=1)
            video_tokens_BND = self.x_embedder(video_tokens_BND)
            hidden_states_SBND.append(video_tokens_BND)
            hidden_length_S.append(video_tokens_BND.shape[1])

        # prepare the attention mask
        if self.use_flash_attn:
            attention_mask_B1NN = None
            indices_list = []
            for scale_id, length in enumerate(hidden_length_S):
                pad_attention_mask = torch.ones((pad_batch_size, length), dtype=encoder_attention_mask_BN.dtype).to(device)
                pad_attention_mask = torch.cat([encoder_attention_mask_BN[scale_id::num_stages], pad_attention_mask], dim=1)
                
                if is_sequence_parallel_initialized():
                    sp_group = get_sequence_parallel_group()
                    sp_group_size = get_sequence_parallel_world_size()
                    pad_attention_mask = all_to_all(pad_attention_mask.unsqueeze(2).repeat(1, 1, sp_group_size), sp_group, sp_group_size, scatter_dim=2, gather_dim=0)
                    pad_attention_mask = pad_attention_mask.squeeze(2)

                seqlens_in_batch = pad_attention_mask.sum(dim=-1, dtype=torch.int32)
                indices = torch.nonzero(pad_attention_mask.flatten(), as_tuple=False).flatten()

                indices_list.append(
                    {
                        'indices': indices,
                        'seqlens_in_batch': seqlens_in_batch,
                    }
                )
            encoder_attention_mask_BN = indices_list
        else:
            assert encoder_attention_mask_BN.shape[1] == encoder_hidden_length  # this is N
            real_batch_size = encoder_attention_mask_BN.shape[0]

            # prepare text ids
            text_ids_BN = torch.arange(1, real_batch_size + 1, dtype=encoder_attention_mask_BN.dtype).unsqueeze(1).repeat(1, encoder_hidden_length)
            text_ids_BN = text_ids_BN.to(device)
            text_ids_BN[encoder_attention_mask_BN == 0] = 0

            # prepare image ids
            image_ids_BN = torch.arange(1, real_batch_size + 1, dtype=encoder_attention_mask_BN.dtype).unsqueeze(1).repeat(1, max(hidden_length_S))
            image_ids_BN = image_ids_BN.to(device)
            image_ids_list_SBN = []
            for scale_id, length in enumerate(hidden_length_S):
                image_ids_list_SBN.append(image_ids_BN[:, :length])

            if is_sequence_parallel_initialized():
                sp_group = get_sequence_parallel_group()
                sp_group_size = get_sequence_parallel_world_size()
                concat_output = True if self.training else False
                text_ids_BN = all_to_all(text_ids_BN.unsqueeze(2).repeat(1, 1, sp_group_size), sp_group, sp_group_size, scatter_dim=2, gather_dim=0, concat_output=concat_output).squeeze(2)
                image_ids_list_SBN = [all_to_all(image_ids_.unsqueeze(2).repeat(1, 1, sp_group_size), sp_group, sp_group_size, scatter_dim=2, gather_dim=0, concat_output=concat_output).squeeze(2) for image_ids_ in image_ids_list_SB_TxHxW_3]
            
            if self.use_temporal_causal:
                raise NotImplementedError("Temporal causal mask is not implemented yet")

            image_ids_BN = torch.cat(image_ids_list_SBN, dim=-1)
            token_ids_BN = torch.cat([text_ids_BN, image_ids_BN], dim=1)
            attention_mask_B1NN = rearrange(token_ids_BN, 'b i -> b 1 i 1') == rearrange(token_ids_BN, 'b j -> b 1 1 j')  # [bs, 1, q_len, k_len]
        return hidden_states_SBND, hidden_length_S, temp_list_S, height_list_S, width_list_S, trainable_token_list_S, encoder_attention_mask_BN, attention_mask_B1NN, image_rotary_emb_BN1D22

    def split_output(self, batch_hidden_states, hidden_length, temps, heights, widths, trainable_token_list):
        # To split the hidden states
        batch_size = batch_hidden_states.shape[0]
        output_hidden_list = []
        batch_hidden_states = torch.split(batch_hidden_states, hidden_length, dim=1)

        if is_sequence_parallel_initialized():
            sp_group_size = get_sequence_parallel_world_size()
            if self.training:
                batch_size = batch_size // sp_group_size

        for i_p, length in enumerate(hidden_length):
            width, height, temp = widths[i_p], heights[i_p], temps[i_p]
            trainable_token_num = trainable_token_list[i_p]
            hidden_states = batch_hidden_states[i_p]

            if is_sequence_parallel_initialized():
                sp_group = get_sequence_parallel_group()
                sp_group_size = get_sequence_parallel_world_size()

                if not self.training:
                    hidden_states = hidden_states.repeat(sp_group_size, 1, 1)

                hidden_states = all_to_all(hidden_states, sp_group, sp_group_size, scatter_dim=0, gather_dim=1)

            # only the trainable token are taking part in loss computation
            hidden_states = hidden_states[:, -trainable_token_num:]

            # unpatchify
            hidden_states = hidden_states.reshape(
                shape=(batch_size, temp, height, width, self.patch_size, self.patch_size, self.out_channels // 4)
            )
            hidden_states = rearrange(hidden_states, "b t h w p1 p2 c -> b t (h p1) (w p2) c")
            hidden_states = rearrange(hidden_states, "b t h w c -> b c t h w")
            output_hidden_list.append(hidden_states)

        return output_hidden_list

    def forward(
        self,
        sample_S1BCTHW: torch.FloatTensor,
        encoder_hidden_states_BND: torch.Tensor,
        encoder_attention_mask_BN: torch.FloatTensor,
        pooled_projections_BD: torch.Tensor,
        timestep_ratio_B: torch.LongTensor,
    ):
        temb_BD = self.time_text_embed(timestep_ratio_B, pooled_projections_BD)
        encoder_hidden_states_BND = self.context_embedder(encoder_hidden_states_BND)
        encoder_hidden_length_B = encoder_hidden_states_BND.shape[1]
        num_stages = len(sample_S1BCTHW)

        # Get the input sequence
        hidden_states_SBND, hidden_length_S, temp_list_S, height_list_S, width_list_S, trainable_token_list_S, encoder_attention_mask_BN, attention_mask_B1NN, \
                image_rotary_emb_BN1D22 = self.merge_input(sample_S1BCTHW, encoder_hidden_length_B, encoder_attention_mask_BN)
        
        # split the long latents if necessary
        if is_sequence_parallel_initialized():
            sp_group = get_sequence_parallel_group()
            sp_group_size = get_sequence_parallel_world_size()
            concat_output = True if self.training else False
            
            # sync the input hidden states
            batch_hidden_states = []
            for i_p, hidden_states_ in enumerate(hidden_states_SBND):
                assert hidden_states_.shape[1] % sp_group_size == 0, "The sequence length should be divided by sequence parallel size"
                hidden_states_ = all_to_all(hidden_states_, sp_group, sp_group_size, scatter_dim=1, gather_dim=0, concat_output=concat_output)
                hidden_length_S[i_p] = hidden_length_S[i_p] // sp_group_size
                batch_hidden_states.append(hidden_states_)

            # sync the encoder hidden states
            hidden_states_SBND = torch.cat(batch_hidden_states, dim=1)
            encoder_hidden_states_BND = all_to_all(encoder_hidden_states_BND, sp_group, sp_group_size, scatter_dim=1, gather_dim=0, concat_output=concat_output)
            temb_BD = all_to_all(temb_BD.unsqueeze(1).repeat(1, sp_group_size, 1), sp_group, sp_group_size, scatter_dim=1, gather_dim=0, concat_output=concat_output)
            temb_BD = temb_BD.squeeze(1)
        else:
            # concatenate across scales
            hidden_states_BND = torch.cat(hidden_states_SBND, dim=1)
            encoder_hidden_token_num = encoder_hidden_states_BND.shape[1]
            bs, hidden_states_token_num, dimension = hidden_states_BND.shape
            num_tokens = encoder_hidden_token_num + hidden_states_token_num
            hidden_length_sum = [sum(hidden_length_S)]
            attention_mask_B1NN = torch.ones(bs, 1, num_tokens, num_tokens, dtype=hidden_states_BND.dtype).to(hidden_states_BND.device)

        for index_block, block in enumerate(self.transformer_blocks):
            if self.training and self.gradient_checkpointing and (index_block <= int(len(self.transformer_blocks) * self.gradient_checkpointing_ratio)):

                def create_custom_forward(module):
                    def custom_forward(*inputs):
                        return module(*inputs)

                    return custom_forward

                ckpt_kwargs: Dict[str, Any] = {"use_reentrant": False} if is_torch_version(">=", "1.11.0") else {}
                encoder_hidden_states_BND, hidden_states_BND = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(block),
                    hidden_states_BND,
                    encoder_hidden_states_BND,
                    encoder_attention_mask_BN,
                    temb_BD,
                    attention_mask_B1NN,
                    hidden_length_sum,
                    image_rotary_emb_BN1D22,
                    **ckpt_kwargs,
                )

            else:
                encoder_hidden_states_BND, hidden_states_BND = block(
                    hidden_states=hidden_states_BND, # [2, 256, 1920] [2, 336, 1920]
                    encoder_hidden_states=encoder_hidden_states_BND, # [2, 128, 1920]
                    encoder_attention_mask=encoder_attention_mask_BN,  # [2, 128]
                    temb=temb_BD, # [2, 1920]
                    attention_mask=attention_mask_B1NN,  # [2, 1, 256, 256] [2, 1, 720, 720] 
                    hidden_length=hidden_length_sum,  # [256] [336]
                    image_rotary_emb=image_rotary_emb_BN1D22,  # [2, 384=256+128, 1, 32, 2, 1, 1]
                )

        # remerge for single attention block
        num_stages = len(hidden_length_sum)
        batch_hidden_states = list(torch.split(hidden_states_BND, hidden_length_sum, dim=1))
        concat_hidden_length = []

        if is_sequence_parallel_initialized():
            sp_group = get_sequence_parallel_group()
            sp_group_size = get_sequence_parallel_world_size()
            encoder_hidden_states_BND = all_to_all(encoder_hidden_states_BND, sp_group, sp_group_size, scatter_dim=0, gather_dim=1)

        for i_p in range(len(hidden_length_sum)):

            if is_sequence_parallel_initialized():
                sp_group = get_sequence_parallel_group()
                sp_group_size = get_sequence_parallel_world_size()
                batch_hidden_states[i_p] = all_to_all(batch_hidden_states[i_p], sp_group, sp_group_size, scatter_dim=0, gather_dim=1)

            batch_hidden_states[i_p] = torch.cat([encoder_hidden_states_BND[i_p::num_stages], batch_hidden_states[i_p]], dim=1)

            if is_sequence_parallel_initialized():
                sp_group = get_sequence_parallel_group()
                sp_group_size = get_sequence_parallel_world_size()
                batch_hidden_states[i_p] = all_to_all(batch_hidden_states[i_p], sp_group, sp_group_size, scatter_dim=1, gather_dim=0)

            concat_hidden_length.append(batch_hidden_states[i_p].shape[1])

        hidden_states_BND = torch.cat(batch_hidden_states, dim=1)

        for index_block, block in enumerate(self.single_transformer_blocks):
            if self.training and self.gradient_checkpointing and (index_block <= int(len(self.single_transformer_blocks) * self.gradient_checkpointing_ratio)):

                def create_custom_forward(module):
                    def custom_forward(*inputs):
                        return module(*inputs)

                    return custom_forward

                ckpt_kwargs: Dict[str, Any] = {"use_reentrant": False} if is_torch_version(">=", "1.11.0") else {}
                hidden_states_BND = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(block),
                    hidden_states_BND,
                    temb_BD,
                    encoder_attention_mask_BN,
                    attention_mask_B1NN,
                    concat_hidden_length,
                    image_rotary_emb_BN1D22,
                    **ckpt_kwargs,
                )

            else:
                hidden_states_BND = block(
                    hidden_states=hidden_states_BND,
                    temb=temb_BD,
                    encoder_attention_mask=encoder_attention_mask_BN,
                    attention_mask=attention_mask_B1NN,
                    hidden_length=concat_hidden_length,
                    image_rotary_emb=image_rotary_emb_BN1D22,
                )

        batch_hidden_states = list(torch.split(hidden_states_BND, concat_hidden_length, dim=1))

        for i_p in range(len(concat_hidden_length)):
            if is_sequence_parallel_initialized():
                sp_group = get_sequence_parallel_group()
                sp_group_size = get_sequence_parallel_world_size()
                batch_hidden_states[i_p] = all_to_all(batch_hidden_states[i_p], sp_group, sp_group_size, scatter_dim=0, gather_dim=1)
            
            batch_hidden_states[i_p] = batch_hidden_states[i_p][:, encoder_hidden_length_B :, ...]

            if is_sequence_parallel_initialized():
                sp_group = get_sequence_parallel_group()
                sp_group_size = get_sequence_parallel_world_size()
                batch_hidden_states[i_p] = all_to_all(batch_hidden_states[i_p], sp_group, sp_group_size, scatter_dim=1, gather_dim=0)
            
        hidden_states_BND = torch.cat(batch_hidden_states, dim=1)
        hidden_states_BND = self.norm_out(hidden_states_BND, temb_BD, hidden_length=hidden_length_sum)
        hidden_states_BND = self.proj_out(hidden_states_BND)

        output = self.split_output(hidden_states_BND, hidden_length_S, temp_list_S, height_list_S, width_list_S, trainable_token_list_S)

        return output
    

if __name__ == "__main__":
    # running by python -m pyramid_dit.flux_modules.modeling_pyramid_flux
    model_path = 'pretrained_models/pyramid_flow_flux_model/diffusion_transformer_image'
    model_dtype = torch.bfloat16
    use_gradient_checkpointing = False
    gradient_checkpointing_ratio = 0.6
    use_flash_attn = False
    use_temporal_causal = False
    interp_condition_pos = True
    device = "cuda"
    dit = MultiscaleCasualFluxTransformer.from_pretrained(
            model_path, torch_dtype=model_dtype,
            use_gradient_checkpointing=use_gradient_checkpointing, 
            gradient_checkpointing_ratio=gradient_checkpointing_ratio,
            use_flash_attn=use_flash_attn, use_temporal_causal=use_temporal_causal,
            interp_condition_pos=interp_condition_pos, axes_dims_rope=[16, 24, 24],
        ).to(device)
    
    # init from scratch
    # dit = PyramidFluxTransformer(patch_size=refer_dit.patch_size, in_channels=refer_dit.out_channels, 
    #         num_layers=3, num_single_layers=3, 
    #         attention_head_dim=refer_dit.config.attention_head_dim, 
    #         num_attention_heads=refer_dit.config.num_attention_heads, 
    #         joint_attention_dim=refer_dit.config.joint_attention_dim, 
    #         pooled_projection_dim=refer_dit.config.pooled_projection_dim, 
    #         axes_dims_rope=refer_dit.config.axes_dims_rope, 
    #         use_flash_attn=refer_dit.use_flash_attn, 
    #         use_temporal_causal=refer_dit.use_temporal_causal, 
    #         interp_condition_pos=refer_dit.interp_condition_pos, 
    #         use_gradient_checkpointing= refer_dit.gradient_checkpointing, 
    #         gradient_checkpointing_ratio= refer_dit.gradient_checkpointing_ratio)
    print("model built")
    # Initialize inputs to the model as Gaussian noises
    batch_size = 2
    channels = 16
    temp = 1
    height = 32
    width = 32
    num_stages = 3
    hidden_states_size = 128 # 336
    # todo: check the hidden states
    heights = [height // 4, height // 2, height]
    widths = [width // 4, width // 2, width]
    encoder_hidden_states_BND = torch.randn(batch_size, hidden_states_size, 4096, dtype=model_dtype).to(device)
    encoder_attention_mask_BN = torch.ones(batch_size, hidden_states_size, dtype=model_dtype).to(device)
    pooled_projections_BD = torch.randn(batch_size, 768, dtype=model_dtype).to(device)
    timestep_ratio_B = torch.randint(0, 1000, (batch_size,), dtype=torch.long).to(device)
    sample_S1BCTHW_all = [[torch.randn((batch_size, channels, temp, heights[i], widths[i]), dtype=model_dtype).to(device)] for i in range(num_stages)]
    
    sample_S1BCTHW = [sample_S1BCTHW_all[0]] # only use the last one
    print("Test 1: s3 (smallest resolution)")
    print("Model input shapes:", [s[0].shape for s in sample_S1BCTHW])
    model_output = dit(
        sample_S1BCTHW=sample_S1BCTHW,
        encoder_hidden_states_BND=encoder_hidden_states_BND,
        encoder_attention_mask_BN=encoder_attention_mask_BN,
        pooled_projections_BD=pooled_projections_BD,
        timestep_ratio_B=timestep_ratio_B,
    )
    print("Model output shape:", [o.shape for o in model_output])

    sample_S1BCTHW = [sample_S1BCTHW_all[0], sample_S1BCTHW_all[1]]
    print("Test 2: s2, s3 (middle resolution)")
    print("Model input shapes:", [s[0].shape for s in sample_S1BCTHW])
    model_output = dit(
        sample_S1BCTHW=sample_S1BCTHW,
        encoder_hidden_states_BND=encoder_hidden_states_BND,
        encoder_attention_mask_BN=encoder_attention_mask_BN,
        pooled_projections_BD=pooled_projections_BD,
        timestep_ratio_B=timestep_ratio_B,
    )
    print("Model output shape:", [o.shape for o in model_output])

    sample_S1BCTHW = sample_S1BCTHW_all
    print("Test 3: s1, s2, s3 (largest resolution)")
    print("Model input shapes:", [s[0].shape for s in sample_S1BCTHW])
    model_output = dit(
        sample_S1BCTHW=sample_S1BCTHW,
        encoder_hidden_states_BND=encoder_hidden_states_BND,
        encoder_attention_mask_BN=encoder_attention_mask_BN,
        pooled_projections_BD=pooled_projections_BD,
        timestep_ratio_B=timestep_ratio_B,
    )
    print("Model output shape:", [o.shape for o in model_output])
