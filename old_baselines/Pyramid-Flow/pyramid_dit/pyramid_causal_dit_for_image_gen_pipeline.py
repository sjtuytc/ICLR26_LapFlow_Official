import torch
import os
import gc
import sys
import torch.nn as nn
import torch.nn.functional as F

from collections import OrderedDict
from einops import rearrange
from diffusers.utils.torch_utils import randn_tensor
import numpy as np
import math
import random
import PIL
from PIL import Image
from tqdm import tqdm
from torchvision import transforms
from copy import deepcopy
from typing import Any, Callable, Dict, List, Optional, Union
from accelerate import Accelerator, cpu_offload
from diffusion_schedulers import PyramidCausalFlowMatchEulerDiscreteScheduler 
from video_vae.modeling_causal_vae import CausalVideoVAE
from diffusers.models import AutoencoderKL

from trainer_misc import (
    all_to_all,
    is_sequence_parallel_initialized,
    get_sequence_parallel_group,
    get_sequence_parallel_group_rank,
    get_sequence_parallel_rank,
    get_sequence_parallel_world_size,
    get_rank,
)

from .mmdit_modules import (
    PyramidDiffusionMMDiT,
    SD3TextEncoderWithMask,
)

from .flux_modules import (
    PyramidFluxTransformer,
    FluxTextEncoderWithMask,
    MultiscaleCasualFluxTransformer,
)

from .dit_modules import MultiScaleDiT_B_4


def compute_density_for_timestep_sampling(
    weighting_scheme: str, batch_size: int, logit_mean: float = None, logit_std: float = None, mode_scale: float = None
):
    if weighting_scheme == "logit_normal":
        # See 3.1 in the SD3 paper ($rf/lognorm(0.00,1.00)$).
        u = torch.normal(mean=logit_mean, std=logit_std, size=(batch_size,), device="cpu")
        u = torch.nn.functional.sigmoid(u)
    elif weighting_scheme == "mode":
        u = torch.rand(size=(batch_size,), device="cpu")
        u = 1 - u - mode_scale * (torch.cos(math.pi * u / 2) ** 2 - 1 + u)
    else:
        u = torch.rand(size=(batch_size,), device="cpu")
    return u


def build_pyramid_dit(
    model_name : str,
    model_path : str,
    torch_dtype,
    use_flash_attn : bool,
    use_mixed_training: bool,
    interp_condition_pos: bool = True,
    use_gradient_checkpointing: bool = False,
    use_temporal_causal: bool = True,
    gradient_checkpointing_ratio: float = 0.6,
):
    model_dtype = torch.float32 if use_mixed_training else torch_dtype
    if model_name == "pyramid_flux":
        dit = MultiscaleCasualFluxTransformer.from_pretrained(
            model_path, torch_dtype=model_dtype,
            use_gradient_checkpointing=use_gradient_checkpointing, 
            gradient_checkpointing_ratio=gradient_checkpointing_ratio,
            use_flash_attn=use_flash_attn, use_temporal_causal=use_temporal_causal,
            interp_condition_pos=interp_condition_pos, axes_dims_rope=[16, 24, 24],
        )
    elif model_name == "dit":
        dit = MultiScaleDiT_B_4(
            input_size=[8, 16, 32],  # hard coded for now
            num_classes=100, # 100 classes hard coded for now
            in_channels=4
        )
    else:
        raise NotImplementedError(f"Unsupported DiT architecture, please set the model_name to `pyramid_flux`")

    return dit


def build_text_encoder(
    model_name : str,
    model_path : str,
    torch_dtype,
    load_text_encoder: bool = True,
):
    # The text encoder
    if load_text_encoder:
        if model_name == "pyramid_flux":
            text_encoder = FluxTextEncoderWithMask(model_path, torch_dtype=torch_dtype)
        elif model_name == "pyramid_mmdit":
            text_encoder = SD3TextEncoderWithMask(model_path, torch_dtype=torch_dtype)
        else:
            raise NotImplementedError(f"Unsupported Text Encoder architecture, please set the model_name to `pyramid_flux` or `pyramid_mmdit`")
    else:
        text_encoder = None

    return text_encoder


class MultiscaleCausalDiTForImageGeneration:
    """
        The pyramid dit for both image and video generation, The running class wrapper
        This class is mainly for fixed unit implementation: 1 + n + n + n
    """
    def __init__(self, model_path, model_dtype='bf16', model_name='pyramid_flux', use_gradient_checkpointing=False, 
        return_log=True, model_variant="diffusion_transformer_768p", timestep_shift=1.0, stage_range=[0, 1/3, 2/3, 1],
        sample_ratios=[1, 1, 1], scheduler_gamma=1/3, use_mixed_training=False, use_flash_attn=False, 
        load_text_encoder=True, load_vae=True, max_temporal_length=31, frame_per_unit=1, use_temporal_causal=True, 
        corrupt_ratio=1/3, interp_condition_pos=True, stages=[1, 2, 4], video_sync_group=8, gradient_checkpointing_ratio=0.6, **kwargs,
    ):
        super().__init__()

        if model_dtype == 'bf16':
            torch_dtype = torch.bfloat16
        elif model_dtype == 'fp16':
            torch_dtype = torch.float16
        else:
            torch_dtype = torch.float32

        self.stages = stages
        self.sample_ratios = sample_ratios
        self.corrupt_ratio = corrupt_ratio

        dit_path = os.path.join(model_path, model_variant)

        # The dit
        self.dit = build_pyramid_dit(
            model_name, dit_path, torch_dtype, 
            use_flash_attn=use_flash_attn, use_mixed_training=use_mixed_training,
            interp_condition_pos=interp_condition_pos, use_gradient_checkpointing=use_gradient_checkpointing,
            use_temporal_causal=use_temporal_causal, gradient_checkpointing_ratio=gradient_checkpointing_ratio,
        )

        # The text encoder
        self.text_encoder = build_text_encoder(
            model_name, model_path, torch_dtype, load_text_encoder=load_text_encoder,
        )
        self.load_text_encoder = load_text_encoder

        # The base video vae decoder
        if load_vae:
            if model_name == "dit":
                self.vae = AutoencoderKL.from_pretrained(f"stabilityai/sd-vae-ft-ema")
            else:  
                self.vae = CausalVideoVAE.from_pretrained(os.path.join(model_path, 'causal_video_vae'), torch_dtype=torch_dtype, interpolate=False)
            # Freeze vae
            for parameter in self.vae.parameters():
                parameter.requires_grad = False
        else:
            self.vae = None
        self.load_vae = load_vae
        
        # For the image latent
        if model_name == "pyramid_flux":
            self.vae_shift_factor = -0.04
            self.vae_scale_factor = 1 / 1.8726
        elif model_name == "pyramid_mmdit":
            self.vae_shift_factor = 0.1490
            self.vae_scale_factor = 1 / 1.8415
        elif model_name == "dit":
            self.vae_shift_factor = 0.0
            self.vae_scale_factor = 0.18215
        else:
            raise NotImplementedError(f"Unsupported model name : {model_name}")

        # For the video latent
        self.vae_video_shift_factor = -0.2343
        self.vae_video_scale_factor = 1 / 3.0986

        self.downsample = 8

        # Configure the video training hyper-parameters
        # The video sequence: one frame + N * unit
        self.frame_per_unit = frame_per_unit
        self.max_temporal_length = max_temporal_length
        assert (max_temporal_length - 1) % frame_per_unit == 0, "The frame number should be divided by the frame number per unit"
        self.num_units_per_video = 1 + ((max_temporal_length - 1) // frame_per_unit) + int(sum(sample_ratios))

        self.scheduler = PyramidCausalFlowMatchEulerDiscreteScheduler(
            shift=timestep_shift, stages=len(self.stages), 
            stage_range=stage_range,
        )
        print(f"The start sigmas and end sigmas of each stage is Start: {self.scheduler.start_sigmas}, End: {self.scheduler.end_sigmas}, Ori_start: {self.scheduler.ori_start_sigmas}")
        
        self.cfg_rate = 0.1
        self.return_log = return_log
        self.use_flash_attn = use_flash_attn
        self.model_name = model_name
        self.sequential_offload_enabled = False
        self.accumulate_steps = 0
        self.video_sync_group = video_sync_group
        
    def _enable_sequential_cpu_offload(self, model):
        self.sequential_offload_enabled = True
        torch_device = torch.device("cuda")
        device_type = torch_device.type
        device = torch.device(f"{device_type}:0")
        offload_buffers = len(model._parameters) > 0
        cpu_offload(model, device, offload_buffers=offload_buffers)
    
    def enable_sequential_cpu_offload(self):
        self._enable_sequential_cpu_offload(self.text_encoder)
        self._enable_sequential_cpu_offload(self.dit)

    def load_checkpoint(self, checkpoint_path, model_key='model', **kwargs):
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        dit_checkpoint = OrderedDict()
        for key in checkpoint:
            if key.startswith('vae') or key.startswith('text_encoder'):
                continue
            if key.startswith('dit'):
                new_key = key.split('.')
                new_key = '.'.join(new_key[1:])
                dit_checkpoint[new_key] = checkpoint[key]
            else:
                dit_checkpoint[key] = checkpoint[key]

        load_result = self.dit.load_state_dict(dit_checkpoint, strict=True)
        print(f"Load checkpoint from {checkpoint_path}, load result: {load_result}")

    def load_vae_checkpoint(self, vae_checkpoint_path, model_key='model'):
        checkpoint = torch.load(vae_checkpoint_path, map_location='cpu')
        checkpoint = checkpoint[model_key]
        loaded_checkpoint = OrderedDict()
        
        for key in checkpoint.keys():
            if key.startswith('vae.'):
                new_key = key.split('.')
                new_key = '.'.join(new_key[1:])
                loaded_checkpoint[new_key] = checkpoint[key]

        load_result = self.vae.load_state_dict(loaded_checkpoint)
        print(f"Load the VAE from {vae_checkpoint_path}, load result: {load_result}")

    # Sample stage number as stage is now the same for the whole batch
    @torch.no_grad()
    def determine_stage(self, stage_weights):
        total_weight = sum(stage_weights)
        stage_probs = torch.Tensor([w / total_weight for w in stage_weights])
        return torch.multinomial(stage_probs, 1).item()

    @torch.no_grad()
    def add_pyramid_noise(
        self, 
        latents_list,
        sample_ratios=[1, 1, 1],
    ):
        """
        add the noise for each pyramidal stage
            noting that, this method is a general strategy for pyramid-flow, it 
            can be used for both image and video training.
            You can also use this method to train pyramid-flow with full-sequence 
            diffusion in video generation (without using temporal pyramid and autoregressive modeling)

        Params:
            latent_list: [low_res, mid_res, high_res] The laplacian pyramid of VAE latents
            sample_ratios: The proportion of each stage in the training batch
        """
        noise = torch.randn_like(latents_list[-1])
        device = noise.device
        dtype = latents_list[-1].dtype
        t = noise.shape[2]

        stages = len(self.stages)
        tot_samples = noise.shape[0]
        batch_size = tot_samples
        
        noise = rearrange(noise, 'b c t h w -> (b t) c h w')
        noise_list = self.generate_laplacian_pyramid(noise, stages)  # make sure from low res to high res
        noise_list = [rearrange(n, '(b t) c h w -> b c t h w', t=t) for n in noise_list]
        
        # In this version a single stage is used for the entire batch
        batch_stage = self.determine_stage(sample_ratios)

        noisy_latents_list = []
        targets_list = []
        training_steps_maxres = len(self.scheduler.timesteps_per_stage[batch_stage])# 1000, 667, 334

        # For each datapoint in the batch the timestep should be consistent across resolutions
        u = compute_density_for_timestep_sampling(
            weighting_scheme='random',
            batch_size=batch_size,
            logit_mean=0.0,
            logit_std=1.0,
            mode_scale=1.29,
        )

        indices = (u * training_steps_maxres).long()   # Sampling the timestep from the ranfe of the largest active resolution
        indices = indices.clamp(0, training_steps_maxres-1)
        t = self.scheduler.timesteps_per_stage[batch_stage][indices].to(device=device) # Timesteps in global time (these are the same for all stages)

        timesteps_list = [t]# This is the timestep in the format [0, 1]

        # Construct residual targets
        for res_num in range(batch_stage + 1):# Stages numbered from 0, for stage i there are (i+1) active resolutions
            start_point = noise_list[res_num]# Pure noise (Residual if res_num > 0)
            end_point = latents_list[res_num]# [bs, c, t, h, w] - Clean data (Residual if res_num > 0)

            t_i = self.scheduler.start_timesteps[res_num] # start of stage in global time [0, 0.34, 0.66]

            while len(t.shape) < start_point.ndim:
                t = t.unsqueeze(-1)

            # interpolate the latent
            noisy_latents = (t - t_i) / (1 - t_i) * end_point + (1 - t) * start_point# unified for all stages
            targets = 1 / (1 - t_i) * end_point - start_point# FM taget
            targets_list.append(targets)
            noisy_latents_list.append([noisy_latents.to(dtype)]) # [stage1_latent, stage2_latent, ..., stagen_latent], which will be concat after patching
            
            # TODO revisit last_cond_noisy_sigma = torch.rand(size=(batch_size,), device=device) * self.corrupt_ratio

        return noisy_latents_list, timesteps_list, targets_list

    def sample_stage_length(self, num_stages, max_units=None):
        max_units_in_training = 1 + ((self.max_temporal_length - 1) // self.frame_per_unit)
        cur_rank = get_rank()

        self.accumulate_steps = self.accumulate_steps + 1
        total_turns =  max_units_in_training // self.video_sync_group
        update_turn = self.accumulate_steps % total_turns

        # # uniformly sampling each position
        cur_highres_unit = max(int((cur_rank % self.video_sync_group + 1) + update_turn * self.video_sync_group), 1)
        cur_mid_res_unit = max(1 + max_units_in_training - cur_highres_unit, 1)
        cur_low_res_unit = cur_mid_res_unit

        if max_units is not None:
            cur_highres_unit = min(cur_highres_unit, max_units)
            cur_mid_res_unit = min(cur_mid_res_unit, max_units)
            cur_low_res_unit = min(cur_low_res_unit, max_units)

        length_list = [cur_low_res_unit, cur_mid_res_unit, cur_highres_unit]
        
        assert len(length_list) == num_stages

        return length_list

    
    @torch.no_grad()
    def get_pyramid_latent(self, x, stage_num):
        # x is the origin vae latent
        vae_latent_list = []
        vae_latent_list.append(x)

        temp, height, width = x.shape[-3], x.shape[-2], x.shape[-1]
        for _ in range(stage_num):
            height //= 2
            width //= 2
            x = rearrange(x, 'b c t h w -> (b t) c h w')
            x = torch.nn.functional.interpolate(x, size=(height, width), mode='bilinear')
            x = rearrange(x, '(b t) c h w -> b c t h w', t=temp)
            vae_latent_list.append(x)

        vae_latent_list = list(reversed(vae_latent_list))
        return vae_latent_list

    @torch.no_grad()
    def get_vae_latent(self, video, use_temporal_pyramid=False, use_dit_vae=False):
        if use_dit_vae:
            assert video.shape[1] == 3, "The vae is loaded, the input should be raw pixels"
            video = self.vae.encode(video.squeeze(2)).latent_dist.sample().unsqueeze(2) # [b c t h w]
        else:
            if self.load_vae:
                assert video.shape[1] == 3, "The vae is loaded, the input should be raw pixels"
                video = self.vae.encode(video).latent_dist.sample() # [b c t h w]

        if video.shape[2] == 1:
            # is image
            video = (video - self.vae_shift_factor) * self.vae_scale_factor
        else:
            raise NotImplementedError("Video generation is not supported!")
        
        # Get the laplacian stages
        temp = video.shape[2]
        video = rearrange(video, 'b c t h w -> (b t) c h w')
        vae_latent_list = self.generate_laplacian_pyramid(video, len(self.stages))  # self.get_pyramid_latent(video, len(self.stages) - 1)
        vae_latent_list = [rearrange(l, '(b t) c h w -> b c t h w', t=temp) for l in vae_latent_list]

        if use_temporal_pyramid:
            raise NotImplementedError("Video generation is not supported!")
        else:
            # Only use the spatial pyramidal (without temporal ar)
            noisy_latents_list, timesteps_list, targets_list = self.add_pyramid_noise(vae_latent_list, self.sample_ratios)
        
        return noisy_latents_list, timesteps_list, targets_list

    @torch.no_grad()
    def get_text_embeddings(self, text, rand_idx, device):
        if self.load_text_encoder:
            batch_size = len(text)   # Text is a str list
            for idx in range(batch_size):
                if rand_idx[idx].item():
                    text[idx] = ''
            return self.text_encoder(text, device)   # [b s c]
        else:
            batch_size = len(text['prompt_embeds'])

            for idx in range(batch_size):
                if rand_idx[idx].item():
                    text['prompt_embeds'][idx] = self.null_text_embeds['prompt_embed'].to(device)
                    text['prompt_attention_mask'][idx] = self.null_text_embeds['prompt_attention_mask'].to(device)
                    text['pooled_prompt_embeds'][idx] = self.null_text_embeds['pooled_prompt_embed'].to(device)

            return text['prompt_embeds'], text['prompt_attention_mask'], text['pooled_prompt_embeds']

    def calculate_loss(self, model_preds_list, targets_list, scale_loss=True):
        loss_list = []
        default_loss_scale = None
        for model_pred, target in zip(model_preds_list, targets_list):
            # Compute the loss.
            loss_weight = torch.ones_like(target)

            loss = torch.mean(
                (loss_weight.float() * (model_pred.float() - target.float()) ** 2).reshape(target.shape[0], -1),
                1,
            )

            if scale_loss and default_loss_scale is None:
                default_loss_scale = loss.norm().detach()
            if scale_loss and default_loss_scale is not None:
                loss = loss / loss.norm().detach() * default_loss_scale
            loss_list.append(loss)

        diffusion_loss = torch.cat(loss_list, dim=0).mean()

        if self.return_log:
            log = {}
            split="train"
            log[f'{split}/loss'] = diffusion_loss.detach()
            return diffusion_loss, log
        else:
            return diffusion_loss, {}

    def __call__(self, video, text, identifier=['video'], use_temporal_pyramid=False, accelerator: Accelerator=None):
        xdim = video.ndim
        device = video.device

        if 'video' in identifier:
            raise NotImplementedError('Video generation not available')
        else:
            assert 'video' not in identifier
            video = video.unsqueeze(2)  # 'b c h w -> b c 1 h w'

        if self.model_name == "dit":
            text = torch.tensor(text, device=device, dtype=torch.long)
            with torch.no_grad(), accelerator.autocast():
                noisy_latents_list, timesteps_list, targets_list = self.get_vae_latent(video, use_temporal_pyramid=use_temporal_pyramid, use_dit_vae=True)
            # preprocess shapes to accommodate the DiT model
            noisy_latents_list = [noisy_latent[0].squeeze(2) for noisy_latent in noisy_latents_list]
            model_preds_list = self.dit(noisy_latents_list, timesteps_list[0], text)
            model_preds_list = [model_pred.unsqueeze(2) for model_pred in model_preds_list] # add back temporal
        else:
            # TODO: now have 3 stages, firstly get the vae latents
            with torch.no_grad(), accelerator.autocast():
                # 10% prob drop the text
                batch_size = len(video)
                rand_idx = torch.rand((batch_size,)) <= self.cfg_rate
                prompt_embeds, prompt_attention_mask, pooled_prompt_embeds = self.get_text_embeddings(text, rand_idx, device)
                noisy_latents_list, timesteps_list, targets_list = self.get_vae_latent(video, use_temporal_pyramid=use_temporal_pyramid)

                timesteps = torch.cat([timestep.unsqueeze(-1) for timestep in timesteps_list], dim=-1) # timesteps in global time
                timesteps = timesteps.reshape(-1)

                assert timesteps.shape[0] == prompt_embeds.shape[0]

                # DiT forward
                model_preds_list = self.dit(
                    sample_S1BCTHW=noisy_latents_list,
                    timestep_ratio_B=timesteps,
                    encoder_hidden_states_BND=prompt_embeds,
                    encoder_attention_mask_BN=prompt_attention_mask,
                    pooled_projections_BD=pooled_prompt_embeds,
                )

        # calculate the loss
        return self.calculate_loss(model_preds_list, targets_list)

    def prepare_latents(
        self,
        batch_size,
        num_channels_latents,
        temp,
        height,
        width,
        dtype,
        device,
        generator,
    ):
        shape = (
            batch_size,
            num_channels_latents,
            int(temp),
            int(height) // self.downsample,
            int(width) // self.downsample,
        )
        latents = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
        return latents

    def sample_block_noise(self, bs, ch, temp, height, width):
        gamma = self.scheduler.config.gamma
        dist = torch.distributions.multivariate_normal.MultivariateNormal(torch.zeros(4), torch.eye(4) * (1 + gamma) - torch.ones(4, 4) * gamma)
        block_number = bs * ch * temp * (height // 2) * (width // 2)
        noise = torch.stack([dist.sample() for _ in range(block_number)]) # [block number, 4]
        noise = rearrange(noise, '(b c t h w) (p q) -> b c t (h p) (w q)',b=bs,c=ch,t=temp,h=height//2,w=width//2,p=2,q=2)
        return noise

    @torch.no_grad()
    def generate_one_unit(
        self,
        latents,
        prompt_embeds,
        prompt_attention_mask,
        pooled_prompt_embeds,
        num_inference_steps,
        height,
        width,
        temp,
        device,
        dtype,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
    ):
        stages = self.stages
        scheduler = self.scheduler
        intermed_latents = []
        initial_latents = [scheduler.scale_start_point(latents[i]) for i in range(len(latents))]# Save initial Laplacian noise
        latents = [] # This list will grow together with the stage to contain the relevant resolutions

        for i_s in range(len(stages)):
            self.scheduler.set_timesteps(num_inference_steps[i_s], i_s, device=device)
            timesteps = self.scheduler.timesteps

            latents.append(initial_latents[i_s]) # Add the next resolution

            for idx, t in enumerate(timesteps):
                # expand the latents if we are doing classifier free guidance
                # take all latents from min_res to min_res+i_s+1
                if self.do_classifier_free_guidance:
                    latent_model_input = [torch.cat([latents[i]] * 2) for i in range(i_s+1)]
                else:
                    latent_model_input = [latents[i] for i in range(i_s+1)]
            
                # broadcast to batch dimension in a way that's compatible with ONNX/Core ML
                timestep = t.expand(latent_model_input[-1].shape[0]).to(latent_model_input.dtype)

                if is_sequence_parallel_initialized():
                    # sync the input latent
                    sp_group_rank = get_sequence_parallel_group_rank()
                    global_src_rank = sp_group_rank * get_sequence_parallel_world_size()
                    torch.distributed.broadcast(latent_model_input, global_src_rank, group=get_sequence_parallel_group())

                noise_pred = self.dit(
                    sample=latent_model_input,
                    timestep_ratio=timestep,
                    encoder_hidden_states=prompt_embeds,
                    encoder_attention_mask=prompt_attention_mask,
                    pooled_projections=pooled_prompt_embeds,
                )
                
                # perform guidance
                if self.do_classifier_free_guidance:
                    for i in range(len(noise_pred)):
                        noise_pred_uncond, noise_pred_text = noise_pred[i].chunk(2)
                        noise_pred[i] = noise_pred_uncond + self.guidance_scale * (noise_pred_text - noise_pred_uncond)

                # compute the previous noisy sample x_t -> x_t-1
                latents = self.scheduler.step(
                    model_output=noise_pred,
                    timestep=timestep,
                    sample=latents,
                    generator=generator,
                ).prev_sample

            intermed_latents.append(latents)

        return intermed_latents
    
    @torch.no_grad()
    def generate_dit(self,
        cls_id: Union[str, List[str]] = None,
        height: Optional[int] = None,
        width: Optional[int] = None,
        temp: int = 1,
        num_inference_steps: Optional[Union[int, List[int]]] = 28,
        video_num_inference_steps: Optional[Union[int, List[int]]] = 28,
        guidance_scale: float = 7.0,
        min_guidance_scale: float = 2.0,
        alpha: float = 0.5,
        negative_prompt: Optional[Union[str, List[str]]]="cartoon style, worst quality, low quality, blurry, absolute black, absolute white, low res, extra limbs, extra digits, misplaced objects, mutated anatomy, monochrome, horror",
        num_images_per_prompt: Optional[int] = 1,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        output_type: Optional[str] = "pil",
        save_memory: bool = True,
        inference_multigpu: bool = False,
    ):
        device = self.device
        dtype = self.dtype

        assert temp == 1, "Video not supported, temp should be 1"
        assert self.frame_per_unit == 1, "Video not supported, frame_per_unit should be 1"

        model = self.dit.module if isinstance(self.dit, torch.nn.parallel.DistributedDataParallel) else self.dit
        model.eval() # Run eval before inference
        stages_num = len(self.stages)

        # Pass a list to use different stage lenghts
        if isinstance(num_inference_steps, int):
            num_inference_steps = [num_inference_steps] * len(self.stages)
        batch_size = 1  if not isinstance(cls_id, List) else len(cls_id)

        # Classifier-free guidance scale
        self._guidance_scale = guidance_scale
        # Set dummy class for classifier-free guidance as last class + 1
        if self.do_classifier_free_guidance:
            num_classes = model.y_embedder.num_classes
            cls_id = torch.tensor([cls_id, torch.tensor(num_classes).to(device)]).to(device)
        
        # Create the initial random noise
        num_channels_latents = model.in_channels
        latents_max_res = self.prepare_latents(
            batch_size * num_images_per_prompt,
            num_channels_latents,
            temp,
            height,
            width,
            dtype,
            device,
            generator,
        )
        # Generate the residual noise
        latents_max_res = rearrange(latents_max_res, 'b c t h w -> (b t) c h w')# rearrange for down/up sample
        latents = self.generate_laplacian_pyramid(latents_max_res, num_stages=len(self.stages))# Ordered min to max resolution
        latents = [rearrange(l, '(b t) c h w -> b c t h w', t=temp) for l in latents]# rearrange back

        intermed_latents = []# Latents for all timesteps
        for i_s in range(stages_num):
            self.scheduler.set_timesteps(num_inference_steps[i_s], i_s, device=device)
            timesteps = self.scheduler.timesteps[:-1]# From start of stage to start of next stage (e.g. 0.3 ... 0.6)
            active_latents = latents[:i_s+1]# Take latents appropriate for the stage

            for idx, t in enumerate(timesteps):
                # expand the latents if we are doing classifier free guidance
                latent_model_input = [torch.cat([l] * 2) for l in active_latents] if self.do_classifier_free_guidance else active_latents
            
                # broadcast to batch dimension in a way that's compatible with ONNX/Core ML
                timestep = t.expand(latent_model_input[0].shape[0]).to(latent_model_input[0].dtype)

                if is_sequence_parallel_initialized():
                    # sync the input latent
                    sp_group_rank = get_sequence_parallel_group_rank()
                    global_src_rank = sp_group_rank * get_sequence_parallel_world_size()
                    torch.distributed.broadcast(latent_model_input, global_src_rank, group=get_sequence_parallel_group())
                
                # List of noises
                noise_preds = self.dit(
                    [l.squeeze(2) for l in latent_model_input],
                    timestep,
                    cls_id
                )
                noise_preds = [np.unsqueeze(2) for np in noise_preds]# Add back the temporal dimension
                assert len(noise_preds) == len(latent_model_input)# 1 prediction for every active latent

                # perform guidance
                if self.do_classifier_free_guidance:
                    for i in range(len(noise_preds)):
                        noise_pred_uncond, noise_pred_text = noise_preds[i].chunk(2)
                        noise_preds[i] = noise_pred_uncond + self.guidance_scale * (noise_pred_text - noise_pred_uncond)
                
                # compute the previous noisy sample x_t -> x_t-1
                active_latents = self.scheduler.step(
                    model_output=noise_preds,
                    timestep=timestep,
                    sample=active_latents,
                    generator=generator,
                ).prev_sample

            # Update latents
            latents[:i_s+1] = active_latents
            intermed_latents.append(latents)

        generated_latents = intermed_latents[-1]
        assert len(generated_latents) == stages_num # Final generated latent should contain all resolutions

        current_generation = generated_latents[0]# Starting with the lowest resolution
        width = current_generation.shape[-1]
        height = current_generation.shape[-2]
        temp = current_generation.shape[-3]
        for i_s in range(1, stages_num):# Iterate the residual latents
            height *= 2
            width *= 2
            current_generation = rearrange(current_generation, 'b c t h w -> (b t) c h w')# rearrange for down/up sample
            current_generation = F.interpolate(current_generation, size=(height, width)) # Upsample to next resolution
            current_generation = rearrange(current_generation, '(b t) c h w -> b c t h w', t=temp)# rearrange back
            current_generation += generated_latents[i_s] # Add next residual
        
        # Run VAE decoder
        image = self.decode_latent(current_generation, save_memory=save_memory, inference_multigpu=inference_multigpu, dit_vae_decoding=True)
        model.train() # Return model to training spec
        return image
    
    # Generate pyramid of residuals, use for both noise and data
    def generate_laplacian_pyramid(self, max_res_data, num_stages, scaling_factor=2):
        downsampled_data = [max_res_data]
        width = max_res_data.shape[-1]
        height = max_res_data.shape[-2]
        # Calculate downsampled
        for _ in range(num_stages - 1):
            width //= scaling_factor
            height //= scaling_factor
            downsampled_data.append(F.interpolate(downsampled_data[-1], size=(height, width), mode='bilinear'))
        laplacian_data = [downsampled_data[-1]] # The lowest resolution remains the same
        # Calculate residuals
        for i in range(num_stages - 1):
            height *= scaling_factor
            width *= scaling_factor
            upsampled = F.interpolate(downsampled_data[-1-i], size=(height, width), mode='nearest')# Up(Down(x_i))
            laplacian_data.append(downsampled_data[-2-i] - upsampled)# x_i - up(down(x_i))
        return laplacian_data # List of tensors, ordered min_res to max_res

    def decode_latent(self, latents, save_memory=True, inference_multigpu=False, dit_vae_decoding=False):
        # only the main process needs vae decoding
        if inference_multigpu and get_rank() != 0:
            return None

        if latents.shape[2] == 1:
            latents = (latents / self.vae_scale_factor) + self.vae_shift_factor
        else:
            latents[:, :, :1] = (latents[:, :, :1] / self.vae_scale_factor) + self.vae_shift_factor
            latents[:, :, 1:] = (latents[:, :, 1:] / self.vae_video_scale_factor) + self.vae_video_shift_factor
        
        if dit_vae_decoding:
            image = self.vae.decode(latents.squeeze(2)).sample.unsqueeze(2)
        elif save_memory:
            # reducing the tile size and temporal chunk window size
            image = self.vae.decode(latents, temporal_chunk=True, window_size=1, tile_sample_min_size=256).sample
        else:
            image = self.vae.decode(latents, temporal_chunk=True, window_size=2, tile_sample_min_size=512).sample

        image = image.mul(127.5).add(127.5).clamp(0, 255).byte()
        image = rearrange(image, "B C T H W -> (B T) H W C")
        image = image.cpu().numpy()
        image = self.numpy_to_pil(image)
        
        return image

    @staticmethod
    def numpy_to_pil(images):
        """
        Convert a numpy image or a batch of images to a PIL image.
        """
        if images.ndim == 3:
            images = images[None, ...]
        
        if images.shape[-1] == 1:
            # special case for grayscale (single channel) images
            pil_images = [Image.fromarray(image.squeeze(), mode="L") for image in images]
        else:
            pil_images = [Image.fromarray(image) for image in images]

        return pil_images

    @property
    def device(self):
        return next(self.dit.parameters()).device

    @property
    def dtype(self):
        return next(self.dit.parameters()).dtype

    @property
    def guidance_scale(self):
        return self._guidance_scale

    @property
    def video_guidance_scale(self):
        return self._video_guidance_scale

    @property
    def do_classifier_free_guidance(self):
        return self._guidance_scale > 0
