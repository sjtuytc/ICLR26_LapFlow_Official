import torch
import torch.nn as nn
from functools import partial
from torchdiffeq import odeint_adjoint as odeint
import torch.nn.functional as F


class NFECount(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.register_buffer("nfe", torch.tensor(0.0))

    def __call__(self, t, x, *args, **kwargs):
        self.nfe += 1.0
        return self.model(t, x, *args, **kwargs)

ADAPTIVE_SOLVER = ["dopri5", "dopri8", "adaptive_heun", "bosh3"]
FIXER_SOLVER = ["euler", "rk4", "midpoint", "stochastic"]
LAPLACIAN_SCALING_FACTOR = 2


def down(x, factor):
    if len(x.shape) == 3:
        return down(x.unsqueeze(0), factor)[0]
    x_height, x_width = x.shape[-2], x.shape[-1]
    return F.interpolate(x, size=(x_height // factor, x_width // factor), mode='bilinear')


def up(x, use_bilinear_up=False):
    if len(x.shape) == 3:
        return up(x.unsqueeze(0), use_bilinear_up=use_bilinear_up)[0]
    mode = 'bilinear' if use_bilinear_up else 'nearest'
    x_height, x_width = x.shape[-2], x.shape[-1]
    return F.interpolate(x, size=(x_height * LAPLACIAN_SCALING_FACTOR, x_width * LAPLACIAN_SCALING_FACTOR), mode=mode)  # following Edify Image eq 11


def generate_xt_and_u(time_seg_small, z_1_data, t, scale_selector, num_levels, use_lfm):
    # take in the data and t
    # 0 is real noise, 1 is real data
    assert scale_selector in [0, 1, 2], "scale selector should be 0, 1, or 2"
    z_1_all_scales = generate_laplacian_pyramid(z_1_data, num_levels)
    if num_levels == 2:
        z_0_noise = torch.randn_like(z_1_data)
        if scale_selector == 1:
            if use_lfm:
                mu_k_x_1_data = t * z_1_data
                d_mu_k_dt = z_1_data
            else:
                z_0_noise = down(z_0_noise, 2)
                mu_k_x_1_data = t * z_1_all_scales[1]  # eq 3.1
                d_mu_k_dt = z_1_all_scales[1]
        else:  # scale_selector = 0
            mu_k_x_1_data = (t - time_seg_small) / (1 - time_seg_small) * z_1_all_scales[0] + t * up(z_1_all_scales[1])
            d_mu_k_dt = 1 / (1 - time_seg_small) * z_1_all_scales[0] + up(z_1_all_scales[1])
    else:
        if scale_selector == 2:
            z_0_noise = down(torch.randn_like(z_1_data), 4)
            mu_k_x_1_data = t * z_1_all_scales[2]  # eq 3.1
            d_mu_k_dt = z_1_all_scales[2]
        elif scale_selector == 1:
            z_0_noise = down(torch.randn_like(z_1_data), 2)
            mu_k_x_1_data = (t - TIME_SEG_SMALL) / (1 - TIME_SEG_SMALL) * z_1_all_scales[1] + t * up(z_1_all_scales[2])  # eq 3.2
            d_mu_k_dt = 1 / (1 - TIME_SEG_SMALL) * z_1_all_scales[1] + up(z_1_all_scales[2])
        else:  # scale_selector = 0
            z_0_noise = torch.randn_like(z_1_data)
            mu_k_x_1_data = (t - TIME_SEG_SMALL) / (1 - TIME_SEG_SMALL) * z_1_all_scales[1] + t * up(z_1_all_scales[2])
            mu_k_x_1_data =  (t - TIME_SEG_LARGE) / (1 - TIME_SEG_LARGE) * z_1_all_scales[0] + up(mu_k_x_1_data)  # eq 3.3
            d_mu_k_dt = 1 / (1 - TIME_SEG_LARGE) * z_1_all_scales[0] + 1 / (1 - TIME_SEG_SMALL) * up(z_1_all_scales[1]) + up(up(z_1_all_scales[2]))
    x_t = (1 - t) * z_0_noise + mu_k_x_1_data  # eq 7
    u = - z_0_noise + d_mu_k_dt  # eq 8
    return u, x_t


def edify_image_sample_from_model(models, scale_selector, noise_gaussian_scale_0, model_kwargs, args, use_lfm, largest_only=False):
    if args.method in ADAPTIVE_SOLVER:
        options = {"dtype": torch.float64}
    else:
        options = {"step_size": args.step_size, "perturb": args.perturb}
    if args.compute_nfe:  # not implemented error
        # model.count_nfe = True
        models = NFECount(models).to(noise_gaussian_scale_0.device)  # count wrapper

    def get_denoiser_from_model(one_model):
        def denoiser(t, x_0):
            if args.cfg_scale > 1.0:
                return one_model.forward_with_cfg(t, x_0, **model_kwargs)
            else:
                return one_model(t, x_0, **model_kwargs)
        return denoiser, one_model.parameters()
    
    partial_odeint = partial(odeint, method=args.method, options=options, atol=args.atol, rtol=args.rtol,
                            adjoint_method=args.method, adjoint_atol=args.atol, adjoint_rtol=args.rtol, )
    return_images = []
    if args.num_levels == 2:
        if scale_selector == 1:
            model_stage_1, model_stage_1_parameters = get_denoiser_from_model(models[-1])
            # generating the smallest_scale
            current_t = torch.tensor([0.0, 1.0], dtype=noise_gaussian_scale_0.dtype, device="cuda")
            if use_lfm:
                noise_gaussian_scale_1 = torch.randn_like(noise_gaussian_scale_0)
            else:
                noise_gaussian_scale_1 = down(noise_gaussian_scale_0, 2)
            denoised_scale_1 = partial_odeint(model_stage_1, noise_gaussian_scale_1, current_t, adjoint_params=model_stage_1_parameters)
            denoised_scale_0_final = denoised_scale_1[-1]
            return_images.append(denoised_scale_0_final)
        else:
            model_stage_1, model_stage_1_parameters = get_denoiser_from_model(models[1])
            model_stage_0, model_stage_0_parameters = get_denoiser_from_model(models[0])
            # generating the lowest scale
            current_t = torch.tensor([0.0, args.time_seg_small, 1.0], dtype=noise_gaussian_scale_0.dtype, device="cuda")
            noise_gaussian_scale_1 = down(noise_gaussian_scale_0, 2)
            denoised_scale_1 = partial_odeint(model_stage_1, noise_gaussian_scale_1, current_t, adjoint_params=model_stage_1_parameters)  # eq 10
            assert len(denoised_scale_1) == 3, "should have 3 outputs"
            return_images.append(up(denoised_scale_1[-1]))
            # generating the largest scale
            noised_image_scale_0 = up(denoised_scale_1[1]) + (1 - args.time_seg_small)*(noise_gaussian_scale_0 - up(noise_gaussian_scale_1))  # eq 13
            current_t = torch.tensor([args.time_seg_small, 1.0], dtype=noise_gaussian_scale_0.dtype, device="cuda")
            denoised_scale_0_final = partial_odeint(model_stage_0, noised_image_scale_0, current_t, adjoint_params=model_stage_0_parameters)[-1]  # eq 14
            return_images.append(denoised_scale_0_final)
    else:
        # prepare models
        model_stage_2, model_stage_2_parameters = get_denoiser_from_model(scale=2)
        model_stage_1, model_stage_1_parameters = get_denoiser_from_model(scale=1)
        model_stage_0, model_stage_0_parameters = get_denoiser_from_model(scale=0)
        # generating the lowest scale
        current_t = torch.tensor([0.0, TIME_SEG_SMALL, 1.0], dtype=noise_gaussian_scale_0.dtype, device="cuda")
        noise_gaussian_scale_2 = down(noise_gaussian_scale_0, 4)
        denoised_scale_2 = partial_odeint(model_stage_2, noise_gaussian_scale_2, current_t, adjoint_params=model_stage_2_parameters)  # eq 10
        assert len(denoised_scale_2) == 3, "should have 3 outputs"
        noise_gaussian_scale_2_t_small, noise_gaussian_scale_2_final = denoised_scale_2[1], denoised_scale_2[-1]
        noise_gaussian_scale_2_final_full_scale = up(up(noise_gaussian_scale_2_final))
        return_images.append(noise_gaussian_scale_2_final_full_scale)  # this should be clean lowest scale images
        # generating the middle scale
        noised_image_scale_1 = up(noise_gaussian_scale_2_t_small) + (1 - TIME_SEG_SMALL)*(down(noise_gaussian_scale_0, 2) - up(down(noise_gaussian_scale_0, 4)))  # eq 11
        current_t = torch.tensor([TIME_SEG_SMALL, TIME_SEG_LARGE, 1.0], dtype=noise_gaussian_scale_0.dtype, device="cuda")
        denoised_scale_1 = partial_odeint(model_stage_1, noised_image_scale_1, current_t, adjoint_params=model_stage_1_parameters)  # eq 12
        assert len(denoised_scale_1) == 3, "should have 3 outputs"
        noise_gaussian_scale_1_t_large, noise_gaussian_scale_1_final = denoised_scale_1[1], denoised_scale_1[-1]
        noise_gaussian_scale_1_final_full_scale = up(noise_gaussian_scale_1_final)
        return_images.append(noise_gaussian_scale_1_final_full_scale)
        noised_image_scale_0 = up(noise_gaussian_scale_1_t_large) + (1 - TIME_SEG_LARGE)*(noise_gaussian_scale_0 - up(down(noise_gaussian_scale_0, 2)))  # eq 13
        current_t = torch.tensor([TIME_SEG_LARGE, 1.0], dtype=noise_gaussian_scale_0.dtype, device="cuda")
        denoised_scale_0_final = partial_odeint(model_stage_0, noised_image_scale_0, current_t, adjoint_params=model_stage_0_parameters)[-1]  # eq 14
        return_images.append(denoised_scale_0_final)
    if args.compute_nfe:
        return torch.cat(return_images), models.nfe
    if largest_only:
        return denoised_scale_0_final
    else:
        return torch.cat(return_images)


def generate_laplacian_pyramid(max_res_data, num_levels, disable_residual=False, use_bilinear_up=False):
    if disable_residual: # not supported
        laplacian_data = [max_res_data, down(max_res_data), down(down(max_res_data))]
        raise RuntimeError("Not supported")
    else:
        if num_levels == 2:
            x1 = down(max_res_data, 2) # smallest scale # 1a
            x0 = max_res_data - up(down(max_res_data, 2), use_bilinear_up) # 1b
            laplacian_data = [x0, x1]
        else:  # todo: use this only for all num_levels
            laplacian_data = []
            current_scale = max_res_data
            # Downsample to generate coarse levels
            for i in range(num_levels - 1):
                downscaled = down(current_scale, 2)
                residual = current_scale - up(downscaled, use_bilinear_up)
                laplacian_data.append(residual)
                current_scale = downscaled
            # Add the coarsest scale
            laplacian_data.append(current_scale)
            # hard_coded_laplacian = [max_res_data - up(down(max_res_data, 2), use_bilinear_up), down(max_res_data, 2) - up(down(down(max_res_data, 2), 2), use_bilinear_up), down(down(max_res_data, 2), 2)]
            # diff_0 = laplacian_data[0] - hard_coded_laplacian[0]
            # diff_1 = laplacian_data[1] - hard_coded_laplacian[1]
            # diff_2 = laplacian_data[2] - hard_coded_laplacian[2]
            # print(f"diff_0: {diff_0}, diff_1: {diff_1}, diff_2: {diff_2}")
    return laplacian_data # List of tensors, ordered min_res to max_res


def generate_multiscale_noise(max_noise, num_levels):
    if num_levels == 2:
        return generate_laplacian_pyramid(max_noise, 2)
    else:
        return [max_noise, torch.randn_like(down(max_noise, 2)), torch.randn_like(down(max_noise, 4))]
