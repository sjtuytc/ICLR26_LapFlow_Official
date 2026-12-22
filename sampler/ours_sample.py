import math
import torch
import numpy as np
import torch.nn as nn
from functools import partial
from torchdiffeq import odeint_adjoint as odeint
import torch.nn.functional as F
from sampler.edify_image_sample import NFECount, down, up, generate_laplacian_pyramid, ADAPTIVE_SOLVER, FIXER_SOLVER, LAPLACIAN_SCALING_FACTOR, generate_multiscale_noise


def safe_load_model(model, model_ckpt):
    for key in list(model_ckpt.keys()):
        if key.startswith("module."):
            model_ckpt[key[7:]] = model_ckpt.pop(key)
    model.load_state_dict(model_ckpt, strict=True)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    return model


def square_path(t, time_seg_small, scale, z_0_noise, data_term, args):
    if scale == 1:
        alpha_t = torch.cos((1 - t)**2 * np.pi / 2)
        d_alpha_t = (1 - t) * np.pi * torch.sin((1 - t)**2 * np.pi / 2)
        sigma_t = torch.sin((1-t)**2 * np.pi / 2)
        d_sigma_t = -(1 - t) * np.pi * torch.cos((1 - t)**2 * np.pi / 2)
        x_t = sigma_t * z_0_noise + alpha_t * data_term
        u = d_sigma_t * z_0_noise + d_alpha_t * data_term
        loss_scale = 1.0
    else:
        assert scale == 0, "only support scale 0 for square path"
        alpha_t_0 = torch.cos((1 - t)**2 / (1 - time_seg_small) * np.pi / 2)
        factor = np.pi / (2 * (1 - time_seg_small))
        d_alpha_t_0 = torch.sin(((1 - t)**2) * factor) * (2 * (1 - t) * factor)
        sigma_t_0 = torch.sin((1-t)**2 * np.pi / 2)
        factor = np.pi / 2
        d_sigma_t_0 = - torch.cos(((1 - t)**2) * factor) * (2 * (1 - t) * factor)
        x_t = alpha_t_0 * data_term + sigma_t_0 * z_0_noise
        u = d_alpha_t_0 * data_term + d_sigma_t_0 * z_0_noise
        loss_scale = 1.0
    return x_t, u, loss_scale


def square_get_noise_at_seg(time_seg_small, noise):
    return torch.sin((1-time_seg_small)**2 * np.pi / 2) * noise


def second_path(t, time_seg_small, scale, z_0_noise, data_term, args):
    if scale == 1:
        epsilon = 0 if args.epsilon is None else args.epsilon
        x_t = (1 - (1 - epsilon) * t) * z_0_noise + t * data_term  # eq 7
        u = - (1-epsilon) * z_0_noise + data_term  # eq 8
    else:
        x_t = (t - time_seg_small) / (1 - time_seg_small) * data_term + (1 - t) * z_0_noise  # eq 3.3
        u = 1 / (1 - time_seg_small) * data_term - z_0_noise  # eq 3.4
    return x_t, u


# def get_pi_t_lognormal(param_m, param_s, t):
#     pre_coeff1 = 1 / (param_s * math.sqrt(2*math.pi))
#     pre_coeff2 = 1 / (t * (1 - t))
#     exp = torch.exp(-(torch.log(t / (1 - t)) - param_m) ** 2 / (2*param_s**2))
#     pi_t_lognormal = pre_coeff1 * pre_coeff2 * exp
#     return pi_t_lognormal

def sample_logit_normal(param_m, param_s, t_shape):
    std = torch.tensor(param_s).view(1).expand(t_shape)
    eps = torch.randn_like(std)
    u = param_m + eps * std
    return torch.sigmoid(u)  # map to (0, 1)


def generate_xt_and_u(time_segments, time_seg_small, z_1_data, t, scale_selector, num_levels, use_lfm, args, use_bilinear_up=False):
    # take in the data and t
    # 0 is real noise, 1 is real data
    assert scale_selector in [0, 1, 2], "scale selector should be 0, 1, or 2"
    z_1_all_scales = generate_laplacian_pyramid(z_1_data, num_levels)
    z_0_noise = torch.randn_like(z_1_data)
    if num_levels == 2:
        if args.noise_var_factor is not None:
            z_0_noise = z_0_noise * args.noise_var_factor
        if scale_selector == 1:
            loss_scales = [1.0]
            if use_lfm:
                data_term = z_1_data
            else:
                z_0_noise = down(z_0_noise, 2)
                data_term = z_1_all_scales[1]  # eq 3.1
            if args.path_type == "square":
                x_t, u, loss_scale = square_path(t, time_seg_small, 1, z_0_noise, data_term, args)
                loss_scales = [loss_scale]
            elif args.path_type == "second_more":
                x_t, u = second_path(t, time_seg_small, 1, z_0_noise, data_term, args)
            elif args.use_gvp:
                alpha_t = torch.cos((1 - t) * np.pi / 2)
                d_alpha_t = np.pi / 2 * torch.sin((1 - t) * np.pi / 2)
                sigma_t = torch.sin((1-t) * np.pi / 2)
                d_sigma_t = - np.pi / 2 * torch.cos((1-t) * np.pi / 2)
                x_t = sigma_t * z_0_noise + alpha_t * data_term
                u = d_sigma_t * z_0_noise + d_alpha_t * data_term
            else:
                epsilon = 0 if args.epsilon is None else args.epsilon
                x_t = (1 - (1 - epsilon) * t) * z_0_noise + t * data_term  # eq 7
                u = - (1-epsilon) * z_0_noise + data_term  # eq 8
            var_scale = z_0_noise.std() if args.variance_aware else None
            if args.use_mot:
                x_t, u, var_scale = tuple([x_t]), [u], None
        else:  # scale_selector = 0
            # noise_laplacian = generate_laplacian_pyramid(z_0_noise, num_levels)
            noise_laplacian = generate_multiscale_noise(z_0_noise, num_levels)
            if args.path_type == "square":
                x_t_0, u_0, loss_scale_0 = square_path(t, time_seg_small, 0, noise_laplacian[0], z_1_all_scales[0], args)
                x_t_1, u_1, loss_scale_1 = square_path(t, time_seg_small, 1, noise_laplacian[1], z_1_all_scales[1], args)
            elif args.path_type == "second_more":
                x_t_0, u_0 = second_path(t, time_seg_small, 0, z_0_noise, z_1_data, args)
                x_t_1, u_1 = second_path(t, time_seg_small, 1, noise_laplacian[1], z_1_all_scales[1], args)
            elif args.use_gvp:
                alpha_t_0 = torch.cos((1 - t) / (1 - time_seg_small) * np.pi / 2)
                d_alpha_t_0 = np.pi / 2 * torch.sin((1 - t) / (1 - time_seg_small) * np.pi / 2) / (1 - time_seg_small)
                sigma_t_0 = torch.sin((1-t) * np.pi / 2)
                d_sigma_t_0 = - np.pi / 2 * torch.cos((1-t) * np.pi / 2)
                x_t_0 = alpha_t_0 * z_1_all_scales[0] + sigma_t_0 * noise_laplacian[0]
                u_0 = d_alpha_t_0 * z_1_all_scales[0] + d_sigma_t_0 * noise_laplacian[0]
                alpha_t_1 = torch.cos((1 - t) * np.pi / 2)
                d_alpha_t_1 = np.pi / 2 * torch.sin((1 - t) * np.pi / 2)
                sigma_t_1 = torch.sin((1-t) * np.pi / 2)
                d_sigma_t_1 = - np.pi / 2 * torch.cos((1-t) * np.pi / 2)
                x_t_1 = alpha_t_1 * z_1_all_scales[1] + sigma_t_1 * noise_laplacian[1]
                u_1 = d_alpha_t_1 * z_1_all_scales[1] + d_sigma_t_1 * noise_laplacian[1]
            else:
                x_t_0 = (t - time_seg_small) / (1 - time_seg_small) * z_1_all_scales[0] + (1 - t) * noise_laplacian[0]  # eq 3.3
                x_t_1 = t * z_1_all_scales[1] + (1 - t) * noise_laplacian[1]
                u_0 = 1 / (1 - time_seg_small) * z_1_all_scales[0] - noise_laplacian[0]  # eq 3.4
                u_1 = z_1_all_scales[1] - noise_laplacian[1]
            x_t = tuple([x_t_0, x_t_1])
            u = [u_0, u_1]
            loss_scales = [args.loss_weight_scale_0, args.loss_weight_scale_1]  # todo: update this
            # loss_scales = [0.5 * (1 - time_seg_small), 0.5] # implement loss balance factors here
            var_scale = [noise_laplacian[0].std(), noise_laplacian[1].std()] if args.variance_aware else None
    else:
        assert num_levels == 3, "only support 2 or 3 levels for now"
        var_scale = None
        loss_scales = [1.0 for i in range(num_levels-scale_selector)]
        assert not args.variance_aware, "variance aware not implemented for 3 levels"
        T_list = [1] + time_segments[::-1] + [0]
        def get_alpha_t(t, scale):
            return (t - T_list[scale+1]) / (1 - T_list[scale+1])
        def get_alpha_t_grad(t, scale):
            return 1 / (1 - T_list[scale+1])
        def get_sigma_t(t):
            return 1 - t
        def get_sigma_t_grad(t):
            return -1
        noise_laplacian = generate_multiscale_noise(z_0_noise, num_levels)
        # noise_laplacian = generate_laplacian_pyramid(z_0_noise, num_levels)
        alpha_all = [get_alpha_t(t, i) for i in range(3)]
        sigma_all = [get_sigma_t(t) for i in range(3)]
        alpha_grad_all = [get_alpha_t_grad(t, i) for i in range(3)]
        sigma_grad_all = [get_sigma_t_grad(t) for i in range(3)]
        x_t = [alpha_all[i] * z_1_all_scales[i] + sigma_all[i] * noise_laplacian[i] for i in range(3)][scale_selector:]
        u = [alpha_grad_all[i] * z_1_all_scales[i] + sigma_grad_all[i] * noise_laplacian[i] for i in range(3)][scale_selector:]
        if args.use_mot or scale_selector <= 1:
            x_t = tuple(x_t)
        else:
            x_t = x_t[0]
            u = u[0]
    return u, x_t, loss_scales, var_scale


def ours_sample_from_model(models, scale_selector, noise_gaussian_scale_0, model_kwargs, args, use_lfm, largest_only=False):
    if args.noise_var_factor is not None:
        noise_gaussian_scale_0 = noise_gaussian_scale_0 * args.noise_var_factor
    if args.method in ADAPTIVE_SOLVER:
        options = {"dtype": torch.float64}
    else:
        options = {"step_size": args.step_size, "perturb": args.perturb}
    if args.compute_nfe:  # not implemented error
        # model.count_nfe = True
        models = NFECount(models).to(noise_gaussian_scale_0.device)  # count wrapper

    def get_denoiser_from_model(one_model, var_scale=None):
        def denoiser(t, x_0):
            if args.cfg_scale > 1.0:
                return one_model.forward_with_cfg(t, x_0, var_scale=var_scale, **model_kwargs)
            else:
                return one_model(t, x_0, var_scale=var_scale, **model_kwargs)
        return denoiser, one_model.parameters()
    
    partial_odeint = partial(odeint, method=args.method, options=options, atol=args.atol, rtol=args.rtol,
                            adjoint_method=args.method, adjoint_atol=args.atol, adjoint_rtol=args.rtol, )
    return_images = []
    if args.num_levels == 2:
        if scale_selector == 1:
            # generating the smallest_scale
            current_t = torch.tensor([0.0, 1.0], dtype=noise_gaussian_scale_0.dtype, device="cuda")
            if use_lfm:
                noise_gaussian_scale_1 = torch.randn_like(noise_gaussian_scale_0)
            else:
                noise_gaussian_scale_1 = down(noise_gaussian_scale_0, 2)
            var_scale = noise_gaussian_scale_1.std() if args.variance_aware else None
            model_stage_1, model_stage_1_parameters = get_denoiser_from_model(models[-1], var_scale=var_scale)
            denoised_scale_1 = partial_odeint(model_stage_1, noise_gaussian_scale_1, current_t, adjoint_params=model_stage_1_parameters)
            denoised_scale_0_final = denoised_scale_1[-1]
            return_images.append(denoised_scale_0_final)
        else:
            noise_laplacians = generate_laplacian_pyramid(noise_gaussian_scale_0, 2)
            if args.use_mot:
                model_stage_1, model_stage_1_parameters = get_denoiser_from_model(models[0], var_scale=None)
                model_stage_0, model_stage_0_parameters = get_denoiser_from_model(models[0], var_scale=None)  # same model
                init_input = tuple([noise_laplacians[1]])
            else:
                model_stage_1, model_stage_1_parameters = get_denoiser_from_model(models[1], var_scale=noise_laplacians[1].std() if args.variance_aware else None)
                model_stage_0, model_stage_0_parameters = get_denoiser_from_model(models[0], var_scale=[noise_laplacians[0].std(), noise_laplacians[1].std()] if args.variance_aware else None)
                init_input = noise_laplacians[1]
            # generating the lowest scale
            current_t = torch.tensor([0.0, args.time_seg_small, 1.0], dtype=noise_gaussian_scale_0.dtype, device="cuda")
            denoised_scale_1 = partial_odeint(model_stage_1, init_input, current_t, adjoint_params=model_stage_1_parameters)  # eq 10
            if args.use_mot:
                denoised_state_1_seg = denoised_scale_1[0][1]
            else:
                assert len(denoised_scale_1) == 3, "should have 3 outputs"
                return_images.append(denoised_scale_1[-1])
                denoised_state_1_seg = denoised_scale_1[1]
            # generating the largest scale
            current_t = torch.tensor([args.time_seg_small, 1.0], dtype=noise_gaussian_scale_0.dtype, device="cuda")
            if args.path_type == "second_more":
                noise_at_segment = noise_gaussian_scale_0 * (1 - args.time_seg_small)
            elif args.path_type == "square":
                noise_at_segment = square_get_noise_at_seg(noise_laplacians[0], args.time_seg_small)
            else:
                sigma_t_seg = 1 - args.time_seg_small if not args.use_gvp else np.sin((1 - args.time_seg_small) * np.pi / 2)
                noise_at_segment = noise_laplacians[0] * sigma_t_seg
            denoised_allscales = partial_odeint(model_stage_0, tuple([noise_at_segment, denoised_state_1_seg]), current_t, adjoint_params=model_stage_0_parameters)  # eq 14
            final_scale_0, final_scale_1 = denoised_allscales[0][-1], denoised_allscales[1][-1]
            if args.path_type == "second_more":
                denoised_scale_0_final = final_scale_0
            else:
                # recover from laplacian
                denoised_scale_0_final = final_scale_0 + up(final_scale_1)
                if not args.use_mot:  # only works for separate model
                    return_images[0] = final_scale_0 + up(return_images[0])
            return_images.append(denoised_scale_0_final)
    else:
        assert args.num_levels == 3, "only support 2 or 3 levels for now"
        assert not use_lfm, "only support use lfm for 2 levels"
        assert not args.use_gvp, "only support use gvp for 2 levels"
        if scale_selector == 2 or scale_selector == 1:
            # this visualization is not important
            current_t = torch.tensor([0.0, 1.0], dtype=noise_gaussian_scale_0.dtype, device="cuda")
            noise_gaussian_scale_2 = down(down(noise_gaussian_scale_0, 2), 2)  # this is inconsistent
            model_stage_2, model_stage_2_parameters = get_denoiser_from_model(models[-1], var_scale=None)
            denoised_scale_0 = partial_odeint(model_stage_2, noise_gaussian_scale_2, current_t, adjoint_params=model_stage_2_parameters)
            denoised_scale_0_final = denoised_scale_0[-1]
            return_images.append(denoised_scale_0_final)
        else:
            noise_laplacians = generate_multiscale_noise(noise_gaussian_scale_0, num_levels=3)
            # noise_laplacians = generate_laplacian_pyramid(noise_gaussian_scale_0, num_levels=3)
            if args.use_mot:
                model_stage_2, model_stage_2_parameters = get_denoiser_from_model(models[0], var_scale=None)
                model_stage_1, model_stage_1_parameters = get_denoiser_from_model(models[0], var_scale=None)
                model_stage_0, model_stage_0_parameters = get_denoiser_from_model(models[0], var_scale=None)  # same model
                init_input = tuple([noise_laplacians[2]])
            else:
                model_stage_2, model_stage_2_parameters = get_denoiser_from_model(models[2], var_scale=None)
                model_stage_1, model_stage_1_parameters = get_denoiser_from_model(models[1], var_scale=None)
                model_stage_0, model_stage_0_parameters = get_denoiser_from_model(models[0], var_scale=None)
                init_input = noise_laplacians[2]
            current_t = torch.tensor([0.0, args.time_segments[0]], dtype=noise_gaussian_scale_0.dtype, device="cuda")
            if args.use_mot:
                denoised_scale_2 = partial_odeint(model_stage_2, init_input, current_t, adjoint_params=model_stage_2_parameters)[0][-1]  # eq 10
            else:
                denoised_scale_2 = partial_odeint(model_stage_2, init_input, current_t, adjoint_params=model_stage_2_parameters)[-1]  # eq 10
            current_t = torch.tensor([args.time_segments[0], args.time_segments[1]], dtype=noise_gaussian_scale_0.dtype, device="cuda")
            noise_at_segment = noise_laplacians[1] * (1 - args.time_segments[0])
            denoised_all_scales = partial_odeint(model_stage_1, tuple([noise_at_segment, denoised_scale_2]), current_t, adjoint_params=model_stage_1_parameters)
            denoised_scale_1, denoised_scale_2 = denoised_all_scales[0][-1], denoised_all_scales[1][-1]
            current_t = torch.tensor([args.time_segments[1], 1], dtype=noise_gaussian_scale_0.dtype, device="cuda")
            noise_at_segment = noise_laplacians[0] * (1 - args.time_segments[1])
            denoised_all_scales = partial_odeint(model_stage_0, tuple([noise_at_segment, denoised_scale_1, denoised_scale_2]), current_t, adjoint_params=model_stage_0_parameters)
            denoised_scale_0, denoised_scale_1, denoised_scale_2 = denoised_all_scales[0][-1], denoised_all_scales[1][-1], denoised_all_scales[2][-1]
            denoised_scale_0_final = denoised_scale_0 + up(denoised_scale_1) + up(up(denoised_scale_2))
            return_images.append(denoised_scale_0_final)

    if args.compute_nfe:
        return torch.cat(return_images), models.nfe
    if largest_only:
        return denoised_scale_0_final
    else:
        return return_images


def ours_sample_diagnose(z1_data, models, scale_selector, noise_gaussian_scale_0, model_kwargs, args, use_lfm, largest_only=False):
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
            noise_laplacians = generate_laplacian_pyramid(noise_gaussian_scale_0, 2)
            if use_lfm:
                # generating the lowest scale
                current_t = torch.tensor([1.0, 1 - args.time_seg_small, 0.0], dtype=noise_gaussian_scale_0.dtype, device="cuda")
                denoised_scale_1 = partial_odeint(model_stage_1, torch.randn_like(noise_gaussian_scale_0), current_t, adjoint_params=model_stage_1_parameters)  # eq 10
                assert len(denoised_scale_1) == 3, "should have 3 outputs"
                # z1_data_inf = denoised_scale_1[-1]
                # denoised_scale_1 = (1 - args.time_seg_small) * noise_laplacians[1] + args.time_seg_small * down(z1_data_inf, 2) 
                denoised_scale_1 = down(denoised_scale_1[1], 2)
            # return_images.append(up(denoised_scale_1[-1]))
            else:
                z1_data_inf = z1_data
                denoised_scale_1 = (1 - args.time_seg_small) * noise_laplacians[1] + args.time_seg_small * down(z1_data_inf, 2) 
            # generating the largest scale
            current_t = torch.tensor([args.time_seg_small, 1.0], dtype=noise_gaussian_scale_0.dtype, device="cuda")
            denoised_allscales = partial_odeint(model_stage_0, tuple([noise_laplacians[0]*(1 - args.time_seg_small), denoised_scale_1]), current_t, adjoint_params=model_stage_0_parameters)  # eq 14
            final_scale_0, final_scale_1 = denoised_allscales[0][-1], denoised_allscales[1][-1]
            # recover from laplacian
            if use_lfm:
                # denoised_scale_0_final = z1_data_inf
                # denoised_scale_0_final = final_scale_0 + up(down(z1_data_inf, 2))  # this is bad
                denoised_scale_0_final = final_scale_0 + up(final_scale_1)  # this is ok
            else:
                denoised_scale_0_final = final_scale_0 + up(final_scale_1)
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