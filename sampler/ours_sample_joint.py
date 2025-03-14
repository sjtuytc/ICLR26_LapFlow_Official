import torch
import numpy as np
import torch.nn as nn
from functools import partial
from torchdiffeq import odeint_adjoint as odeint
import torch.nn.functional as F
from sampler.edify_image_sample import NFECount, down, up, generate_laplacian_pyramid, ADAPTIVE_SOLVER, FIXER_SOLVER, LAPLACIAN_SCALING_FACTOR


def shift_t_according_to_scale(t_list, scale_selector_list, args):
    t_schedule = 'linear' # ['linear', 'log']
    for i in range(len(t_list)):
        if args.num_levels == 2:
            if scale_selector_list[i].item() == 0: # large res trained through [TIME_SEG_SMALL, 1]
                if t_schedule == "linear":
                    t_list[i] = args.time_seg_small + t_list[i] * (1 - args.time_seg_small)
                elif t_schedule == "log":
                    t_list[i] = args.time_seg_small * ((1 / args.time_seg_small) ** t_list[i])
                else:
                    assert NotImplementedError("Not supported schedulers")
            else: # small res trained throughout the [0, 1]
                t_list[i] = t_list[i]
        else:
            raise NotImplementedError()
    return t_list


def generate_xt_and_u_joint_ours(time_segments, time_seg_small, z_1_data, t_list, scale_selector, num_levels, args, use_bilinear_up=False):
    # take in the data and t
    # 0 is real noise, 1 is real data
    z_1_all_scales = generate_laplacian_pyramid(z_1_data, num_levels)
    if num_levels == 2:
        bs = len(z_1_data)
        loss_scales, u_all, x_t_all, pad_masks = [], [], [], []
        for i in range(bs):
            t = t_list[i]
            z_0_noise = torch.randn_like(z_1_data[i])
            pad_term = z_0_noise * 0
            if scale_selector[i].item() == 1:
                z_0_noise = down(z_0_noise, 2)
                data_term = z_1_all_scales[1][i]  # eq 3.1
                if args.zelin_dev:
                    alpha_t = torch.cos((1 - t) * np.pi / 2)
                    d_alpha_t = np.pi / 2 * torch.sin((1 - t) * np.pi / 2)
                    sigma_t = torch.sin((1-t) * np.pi / 2)
                    d_sigma_t = - np.pi / 2 * torch.cos((1-t) * np.pi / 2)
                    x_t = sigma_t * z_0_noise + alpha_t * data_term
                    u = d_sigma_t * z_0_noise + d_alpha_t * data_term
                    cur_loss_scale = 1.0
                else:
                    epsilon = 0 if args.epsilon is None else args.epsilon
                    x_t = (1 - (1 - epsilon) * t) * z_0_noise + t * data_term  # eq 7
                    u = - (1-epsilon) * z_0_noise + data_term  # eq 8
                    cur_loss_scale = 1.0
                loss_scales.append([0.0, cur_loss_scale])
                pad_masks.append([True, False])
                u_all.append([pad_term, u])
                x_t_all.append(tuple([pad_term, x_t]))
            else:  # scale_selector = 0
                noise_laplacian = generate_laplacian_pyramid(z_0_noise, num_levels)
                if args.zelin_dev:
                    alpha_t_0 = torch.cos((1 - t) / (1 - time_seg_small) * np.pi / 2)
                    d_alpha_t_0 = np.pi / 2 * torch.sin((1 - t) / (1 - time_seg_small) * np.pi / 2) / (1 - time_seg_small)
                    sigma_t_0 = torch.sin((1-t) * np.pi / 2)
                    d_sigma_t_0 = - np.pi / 2 * torch.cos((1-t) * np.pi / 2)
                    x_t_0 = alpha_t_0 * z_1_all_scales[0][i] + sigma_t_0 * noise_laplacian[0]
                    u_0 = d_alpha_t_0 * z_1_all_scales[0][i] + d_sigma_t_0 * noise_laplacian[0]
                    alpha_t_1 = torch.cos((1 - t) * np.pi / 2)
                    d_alpha_t_1 = np.pi / 2 * torch.sin((1 - t) * np.pi / 2)
                    sigma_t_1 = torch.sin((1-t) * np.pi / 2)
                    d_sigma_t_1 = - np.pi / 2 * torch.cos((1-t) * np.pi / 2)
                    x_t_1 = alpha_t_1 * z_1_all_scales[1][i] + sigma_t_1 * noise_laplacian[1]
                    u_1 = d_alpha_t_1 * z_1_all_scales[1][i] + d_sigma_t_1 * noise_laplacian[1]
                else:
                    x_t_0 = (t - time_seg_small) / (1 - time_seg_small) * z_1_all_scales[0][i] + (1 - t) * noise_laplacian[0]  # eq 3.3
                    x_t_1 = t * z_1_all_scales[1][i] + (1 - t) * noise_laplacian[1]
                    u_0 = 1 / (1 - time_seg_small) * z_1_all_scales[0][i] - noise_laplacian[0]  # eq 3.4
                    u_1 = z_1_all_scales[1][i] - noise_laplacian[1]
                loss_scales.append([0.5 * (1 - time_seg_small), 0.5]) # implement loss balance factors here
                pad_masks.append([False, False])
                u_all.append([u_0, u_1])
                x_t_all.append(tuple([x_t_0, x_t_1]))
        u_all = [torch.stack([one_u_all[i] for one_u_all in u_all]) for i in range(args.num_levels)]
        x_t_all = [torch.stack([one_x_t_all[i] for one_x_t_all in x_t_all]) for i in range(args.num_levels)]
        pad_masks = [torch.tensor([one_pad_masks[i] for one_pad_masks in pad_masks]) for i in range(args.num_levels)]
        loss_scales = [torch.tensor([one_loss_scales[i] for one_loss_scales in loss_scales], device=z_1_data.device) for i in range(args.num_levels)]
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
    return u_all, x_t_all, loss_scales, pad_masks


def ours_sample_from_joint_model(model, noise_gaussian_scale_0, model_kwargs, args, use_lfm, largest_only=False):
    if args.method in ADAPTIVE_SOLVER:
        options = {"dtype": torch.float64}
    else:
        options = {"step_size": args.step_size, "perturb": args.perturb}
    if args.compute_nfe:  # not implemented error
        # model.count_nfe = True
        model = NFECount(model).to(noise_gaussian_scale_0.device)  # count wrapper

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
        model_stage_1, model_stage_1_parameters = get_denoiser_from_model(model)
        model_stage_0, model_stage_0_parameters = get_denoiser_from_model(model)
        noise_laplacians = generate_laplacian_pyramid(noise_gaussian_scale_0, 2)
        # generating the lowest scale
        current_t = torch.tensor([0.0, args.time_seg_small, 1.0], dtype=noise_gaussian_scale_0.dtype, device="cuda")
        denoised_scale_1 = partial_odeint(model_stage_1, tuple([noise_laplacians[1]]), current_t, adjoint_params=model_stage_1_parameters)[0]  # eq 10
        assert len(denoised_scale_1) == 3, "should have 3 outputs"
        return_images.append(denoised_scale_1[-1])
        # generating the largest scale
        current_t = torch.tensor([args.time_seg_small, 1.0], dtype=noise_gaussian_scale_0.dtype, device="cuda")
        sigma_t_seg = 1 - args.time_seg_small if not args.zelin_dev else np.sin((1-args.time_seg_small) * np.pi / 2)
        denoised_allscales = partial_odeint(model_stage_0, tuple([noise_laplacians[0]*sigma_t_seg, denoised_scale_1[1]]), current_t, adjoint_params=model_stage_0_parameters)  # eq 14
        final_scale_0, final_scale_1 = denoised_allscales[0][-1], denoised_allscales[1][-1]
        # recover from laplacian
        denoised_scale_0_final = final_scale_0 + up(final_scale_1)
        return_images[0] = final_scale_0 + up(return_images[0])
        return_images.append(denoised_scale_0_final)
    else: # not implemented yet
        # prepare models
        model, model_parameters = get_denoiser_from_model(model)  # only support a single model
        time_segments = [0.0] + args.time_segments + [1.0]
        num_levels = args.num_levels
        noise_laplacians = generate_laplacian_pyramid(noise_gaussian_scale_0, args.num_levels, disable_residual=False, use_bilinear_up=use_bilinear_up)
        last_stage_res = []
        for i in range(len(time_segments) - 1):
            current_t = torch.tensor([time_segments[i], time_segments[i + 1]], dtype=noise_gaussian_scale_0.dtype, device="cuda")
            noise_scale_factor = 1 - time_segments[i]
            model_inputs = [noise_laplacians[num_levels - 1 - i] * noise_scale_factor] + last_stage_res
            denoised_allscales = partial_odeint(model, tuple(model_inputs), current_t, adjoint_params=model_parameters)
            last_stage_res = [x[-1] for x in denoised_allscales]
        # recover from laplacian
        return_image = last_stage_res[-1]
        for lap in reversed(last_stage_res[:-1]):
            return_image = up(return_image) + lap
        return_images = [return_image]

    if args.compute_nfe:
        return torch.cat(return_images), model.nfe
    if largest_only:
        return denoised_scale_0_final
    else:
        return return_images