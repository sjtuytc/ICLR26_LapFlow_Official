# written by Zelin
import torch
from .gaussian_diffusion import *
from .respace import _WrappedModel
import torch.nn.functional as F
from .gaussian_diffusion import _extract_into_tensor

class MultiScaleGaussianDiffusion(GaussianDiffusion):
    def __init__(
        self,
        patch_nums,
        *,
        betas,
        model_mean_type,
        model_var_type,
        loss_type,
    ):
        super().__init__(
            betas=betas,
            model_mean_type=model_mean_type,
            model_var_type=model_var_type,
            loss_type=loss_type,
        )
        self.patch_nums = patch_nums
        square_of_patches = sum([pn**2 for pn in self.patch_nums])
        self.loss_scale_factors = [1/3, 1/3, 1/3]
        # self.loss_scale_factors = [pn**2 / square_of_patches for pn in self.patch_nums]
        assert sum(self.loss_scale_factors) == 1.0, "the sum of loss_scale_factors must be 1"

        # Use float64 for accuracy.
        betas = np.array(betas, dtype=np.float64)
        self.betas = [betas * (pn / self.patch_nums[-1])**2 for pn in self.patch_nums]
        assert len(self.betas) == len(self.patch_nums), "betas must have the same length as patch_nums"
        assert len(self.betas[0].shape) == 1, "betas must be 1-D"
        assert (betas[0] > 0).all() and (betas[0] <= 1).all()
        self.num_timesteps = int(betas.shape[0])  # 1000

        alphas = [1.0 - one_beta for one_beta in self.betas]
        self.alphas_cumprod = [np.cumprod(one_alpha, axis=0) for one_alpha in alphas]
        self.alphas_cumprod_prev = [np.append(1.0, one_alphas_cumprod[:-1]) for one_alphas_cumprod in self.alphas_cumprod]
        self.alphas_cumprod_next = [np.append(one_alphas_cumprod[1:], 0.0) for one_alphas_cumprod in self.alphas_cumprod]
        assert self.alphas_cumprod_prev[0].shape == (self.num_timesteps,)

        # calculations for diffusion q(x_t | x_{t-1}) and others
        self.sqrt_alphas_cumprod = [np.sqrt(alphas_cumprod) for alphas_cumprod in self.alphas_cumprod]
        self.sqrt_one_minus_alphas_cumprod = [np.sqrt(1.0 - one_alphas_cumprod) for one_alphas_cumprod in self.alphas_cumprod]
        self.log_one_minus_alphas_cumprod = [np.log(1.0 - one_alphas_cumprod) for one_alphas_cumprod in self.alphas_cumprod] 
        self.sqrt_recip_alphas_cumprod = [np.sqrt(1.0 / one_alphas_cumprod) for one_alphas_cumprod in self.alphas_cumprod]
        self.sqrt_recipm1_alphas_cumprod = [np.sqrt(1.0 / one_alphas_cumprod - 1) for one_alphas_cumprod in self.alphas_cumprod]

    def q_sample(self, x_start, t, noise=None):
        """
        Diffuse the data for a given number of diffusion steps.
        In other words, sample from q(x_t | x_0).
        :param x_start: the initial data batch.
        :param t: the number of diffusion steps (minus 1). Here, 0 means one step.
        :param noise: if specified, the split-out normal noise.
        :return: A list of noise tensors
        """
        if noise is None:
            assert x_start.shape[-1] == self.patch_nums[-1], "the shape num of the start isn't correct"
            b, c, h, w = x_start.shape
            noise = [th.randn(b, c, p, p).to(x_start.device) for p in self.patch_nums]
        
        return_noised = []
        for scale_id, one_x_start in enumerate(x_start):
            cur_noise = _extract_into_tensor(self.sqrt_alphas_cumprod[scale_id], t, one_x_start.shape) * one_x_start
            + _extract_into_tensor(self.sqrt_one_minus_alphas_cumprod[scale_id], t, one_x_start.shape) * noise[scale_id]
            return_noised.append(cur_noise)
        return return_noised

    def training_losses(self, model, x_start, t, model_kwargs=None, noise=None):
        """
        Compute training losses for a single timestep.
        :param model: the model to evaluate loss on.
        :param x_start: the [N x C x ...] tensor of inputs.
        :param t: a batch of timestep indices.
        :param model_kwargs: if not None, a dict of extra keyword arguments to
            pass to the model. This can be used for conditioning.
        :param noise: if specified, the specific Gaussian noise to try to remove.
        :return: a dict with the key "loss" containing a tensor of shape [N].
                 Some mean or variance settings may also have other keys.
        """
        if model_kwargs is None:
            model_kwargs = {}
        
        # create multi-scale xstarts
        x_start_list = [F.interpolate(x_start, size=(p, p), mode='bilinear', align_corners=False) for p in self.patch_nums]
        if noise is None:
            assert x_start.shape[-1] == self.patch_nums[-1], "the shape num of the start isn't correct"
            b, c, h, w = x_start.shape
            noise = [th.randn(b, c, p, p).to(x_start.device) for p in self.patch_nums]
        
        x_t = self.q_sample(x_start_list, t, noise=noise)

        terms = {}

        scale_id = 0
        if self.loss_type == LossType.KL or self.loss_type == LossType.RESCALED_KL:
            raise NotImplementedError()
        elif self.loss_type == LossType.MSE or self.loss_type == LossType.RESCALED_MSE:
            model_output = model(x_t, t, **model_kwargs)
            if self.model_var_type in [
                ModelVarType.LEARNED,
                ModelVarType.LEARNED_RANGE,
            ]:
                for one_output, one_x_start, one_x_t, one_scale_factor, one_noise in zip(model_output, x_start_list, x_t, self.loss_scale_factors, noise):
                    B, C = one_x_t.shape[:2]
                    assert one_output.shape == (B, C * 2, *one_x_t.shape[2:])
                    one_output, model_var_values = th.split(one_output, C, dim=1)
                    # Learn the variance using the variational bound, but don't let
                    # it affect our mean prediction.
                    frozen_out = th.cat([one_output.detach(), model_var_values], dim=1)
                    terms[f"vb_s{scale_id}"] = self._vb_terms_bpd(
                        model=lambda *args, r=frozen_out: r,
                        scale_id=scale_id,
                        x_start=one_x_start,
                        x_t=one_x_t,
                        t=t,
                        clip_denoised=False,
                    )["output"] * one_scale_factor
                    if self.loss_type == LossType.RESCALED_MSE:
                        # Divide by 1000 for equivalence with initial implementation.
                        # Without a factor of 1/1000, the VB term hurts the MSE term.
                        terms[f"vb_s{scale_id}"] *= self.num_timesteps / 1000.0
                        raise RuntimeError("this should handle differently!")

                    target = {
                        ModelMeanType.PREVIOUS_X: self.q_posterior_mean_variance(
                            x_start=one_x_start, x_t=one_x_t, t=t
                        )[0],
                        ModelMeanType.START_X: one_x_start,
                        ModelMeanType.EPSILON: one_noise,   # this by default
                    }[self.model_mean_type]
                    assert one_output.shape == target.shape == one_x_start.shape
                    terms[f"mse_s{scale_id}"] = mean_flat((target - one_output) ** 2)
                    scale_id += 1
            else:
                raise NotImplementedError(self.model_var_type)
            # Summarizing losses
            terms["mse"] = sum([terms[f"mse_s{i}"] * self.loss_scale_factors[i] for i in range(scale_id)])
            terms["vb"] = sum([terms[f"vb_s{i}"] * self.loss_scale_factors[i] for i in range(scale_id)])
            terms["loss"] = terms["mse"] + terms["vb"]
        else:
            raise NotImplementedError(self.loss_type)

        return terms
    

class MultiScaleSpacedDiffusion(MultiScaleGaussianDiffusion):
    """
    A diffusion process which can skip steps in a base diffusion process.
    :param use_timesteps: a collection (sequence or set) of timesteps from the
                          original diffusion process to retain.
    :param kwargs: the kwargs to create the base diffusion process.
    """

    def __init__(self, use_timesteps, **kwargs):
        super().__init__(**kwargs)
        self.use_timesteps = set(use_timesteps)
        self.original_num_steps = len(kwargs["betas"])
        self.patch_nums = kwargs["patch_nums"]

        base_diffusion = MultiScaleGaussianDiffusion(**kwargs)  # pylint: disable=missing-kwoa
        last_alpha_cumprod = 1.0
        self.timestep_map = []
        new_betas = []
        for scale_id, alphas_cumprod in enumerate(base_diffusion.alphas_cumprod):
            beta_cur_scale = []
            timestep_map_cur_scale = []
            for i, alpha_cumprod in enumerate(alphas_cumprod):
                if i in self.use_timesteps:
                    beta_cur_scale.append(1 - alpha_cumprod / last_alpha_cumprod)
                    last_alpha_cumprod = alpha_cumprod
                    timestep_map_cur_scale.append(i)
            new_betas.append(np.array(beta_cur_scale))
            self.timestep_map.append(timestep_map_cur_scale)
        assert all(element == self.timestep_map[0] for element in self.timestep_map), "Scales of timestep_map are not equal"
        self.timestep_map = self.timestep_map[0]
        kwargs["betas"] = np.array(new_betas)

    def p_mean_variance(
        self, model, *args, **kwargs
    ):  # pylint: disable=signature-differs
        return super().p_mean_variance(self._wrap_model(model), *args, **kwargs)

    def training_losses(
        self, model, *args, **kwargs
    ):  # pylint: disable=signature-differs
        return super().training_losses(self._wrap_model(model), *args, **kwargs)

    def condition_mean(self, cond_fn, *args, **kwargs):
        return super().condition_mean(self._wrap_model(cond_fn), *args, **kwargs)

    def condition_score(self, cond_fn, *args, **kwargs):
        return super().condition_score(self._wrap_model(cond_fn), *args, **kwargs)

    def _wrap_model(self, model):
        if isinstance(model, _WrappedModel):
            return model
        return _WrappedModel(
            model, self.timestep_map, self.original_num_steps
        )

    def _scale_timesteps(self, t):
        # Scaling is done by the wrapped model.
        return t
    
    def p_mean_variance(self, model, scale_id, x, t, clip_denoised=True, denoised_fn=None, model_kwargs=None):
        """
        Single scale version
        Apply the model to get p(x_{t-1} | x_t), as well as a prediction of
        the initial x, x_0.
        :param model: the model, which takes a signal and a batch of timesteps
                      as input.
        :param x: the [N x C x ...] tensor at time t.
        :param t: a 1-D Tensor of timesteps.
        :param clip_denoised: if True, clip the denoised signal into [-1, 1].
        :param denoised_fn: if not None, a function which applies to the
            x_start prediction before it is used to sample. Applies before
            clip_denoised.
        :param model_kwargs: if not None, a dict of extra keyword arguments to
            pass to the model. This can be used for conditioning.
        :return: a dict with the following keys:
                 - 'mean': the model mean output.
                 - 'variance': the model variance output.
                 - 'log_variance': the log of 'variance'.
                 - 'pred_xstart': the prediction for x_0.
        """
        if model_kwargs is None:
            model_kwargs = {}

        B, C = x.shape[:2]
        assert t.shape == (B,)
        model_output = model(x, t, **model_kwargs)
        if isinstance(model_output, tuple):
            model_output, extra = model_output
        else:
            extra = None

        if self.model_var_type in [ModelVarType.LEARNED, ModelVarType.LEARNED_RANGE]:
            assert model_output.shape == (B, C * 2, *x.shape[2:])
            model_output, model_var_values = th.split(model_output, C, dim=1)
            min_log = _extract_into_tensor(self.posterior_log_variance_clipped, t, x.shape)
            max_log = _extract_into_tensor(np.log(self.betas[scale_id]), t, x.shape)
            # The model_var_values is [-1, 1] for [min_var, max_var].
            frac = (model_var_values + 1) / 2
            model_log_variance = frac * max_log + (1 - frac) * min_log
            model_variance = th.exp(model_log_variance)
        else:
            model_variance, model_log_variance = {
                # for fixedlarge, we set the initial (log-)variance like so
                # to get a better decoder log likelihood.
                ModelVarType.FIXED_LARGE: (
                    np.append(self.posterior_variance[1], self.betas[1:]),
                    np.log(np.append(self.posterior_variance[1], self.betas[1:])),
                ),
                ModelVarType.FIXED_SMALL: (
                    self.posterior_variance,
                    self.posterior_log_variance_clipped,
                ),
            }[self.model_var_type]
            model_variance = _extract_into_tensor(model_variance, t, x.shape)
            model_log_variance = _extract_into_tensor(model_log_variance, t, x.shape)

        def process_xstart(x):
            if denoised_fn is not None:
                x = denoised_fn(x)
            if clip_denoised:
                return x.clamp(-1, 1)
            return x

        if self.model_mean_type == ModelMeanType.START_X:
            pred_xstart = process_xstart(model_output)
        else:
            pred_xstart = process_xstart(
                self._predict_xstart_from_eps(x_t=x, scale_id=scale_id, t=t, eps=model_output)
            )
        model_mean, _, _ = self.q_posterior_mean_variance(x_start=pred_xstart, x_t=x, t=t)

        assert model_mean.shape == model_log_variance.shape == pred_xstart.shape == x.shape
        return {
            "mean": model_mean,
            "variance": model_variance,
            "log_variance": model_log_variance,
            "pred_xstart": pred_xstart,
            "extra": extra,
        }
    
    def _vb_terms_bpd(
        self, model, scale_id, x_start, x_t, t, clip_denoised=True, model_kwargs=None
    ):
        """
        Single scale version
        Get a term for the variational lower-bound.
        The resulting units are bits (rather than nats, as one might expect).
        This allows for comparison to other papers.
        :return: a dict with the following keys:
                 - 'output': a shape [N] tensor of NLLs or KLs.
                 - 'pred_xstart': the x_0 predictions.
        """
        true_mean, _, true_log_variance_clipped = self.q_posterior_mean_variance(
            x_start=x_start, x_t=x_t, t=t
        )
        out = self.p_mean_variance(
            model, scale_id, x_t, t, clip_denoised=clip_denoised, model_kwargs=model_kwargs
        )
        kl = normal_kl(
            true_mean, true_log_variance_clipped, out["mean"], out["log_variance"]
        )
        kl = mean_flat(kl) / np.log(2.0)

        decoder_nll = -discretized_gaussian_log_likelihood(
            x_start, means=out["mean"], log_scales=0.5 * out["log_variance"]
        )
        assert decoder_nll.shape == x_start.shape
        decoder_nll = mean_flat(decoder_nll) / np.log(2.0)

        # At the first timestep return the decoder NLL,
        # otherwise return KL(q(x_{t-1}|x_t,x_0) || p(x_{t-1}|x_t))
        output = th.where((t == 0), decoder_nll, kl)
        return {"output": output, "pred_xstart": out["pred_xstart"]}

    def _predict_xstart_from_eps(self, x_t, scale_id, t, eps):
        assert x_t.shape == eps.shape
        return (
            _extract_into_tensor(self.sqrt_recip_alphas_cumprod[scale_id], t, x_t.shape) * x_t
            - _extract_into_tensor(self.sqrt_recipm1_alphas_cumprod[scale_id], t, x_t.shape) * eps
        )

    def _predict_eps_from_xstart(self, x_t, score_id, t, pred_xstart):
        return (
            _extract_into_tensor(self.sqrt_recip_alphas_cumprod[score_id], t, x_t.shape) * x_t - pred_xstart
        ) / _extract_into_tensor(self.sqrt_recipm1_alphas_cumprod[score_id], t, x_t.shape)