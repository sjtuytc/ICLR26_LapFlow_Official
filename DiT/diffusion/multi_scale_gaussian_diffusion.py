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
        square_of_patches = [pn**2 for pn in self.patch_nums]
        self.loss_scale_factors = [pn / sum(self.patch_nums) for pn in self.patch_nums]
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

        if self.loss_type == LossType.KL or self.loss_type == LossType.RESCALED_KL:
            terms["loss"] = self._vb_terms_bpd(
                model=model,
                x_start=x_start,
                x_t=x_t,
                t=t,
                clip_denoised=False,
                model_kwargs=model_kwargs,
            )["output"]
            if self.loss_type == LossType.RESCALED_KL:
                terms["loss"] *= self.num_timesteps
        elif self.loss_type == LossType.MSE or self.loss_type == LossType.RESCALED_MSE:
            model_output = model(x_t, t, **model_kwargs)
            if self.model_var_type in [
                ModelVarType.LEARNED,
                ModelVarType.LEARNED_RANGE,
            ]:
                terms["vb"], terms["mse"], terms["loss"] = 0, 0, 0
                for one_output, one_x_start, one_x_t, one_scale_factor in zip(model_output, x_start_list, x_t, self.loss_scale_factors):
                    B, C = one_x_t.shape[:2]
                    assert one_output.shape == (B, C * 2, *one_x_t.shape[2:])
                    one_output, model_var_values = th.split(one_output, C, dim=1)
                    # Learn the variance using the variational bound, but don't let
                    # it affect our mean prediction.
                    frozen_out = th.cat([one_output.detach(), model_var_values], dim=1)
                    terms["vb"] += self._vb_terms_bpd(
                        model=lambda *args, r=frozen_out: r,
                        x_start=one_x_start,
                        x_t=one_x_t,
                        t=t,
                        clip_denoised=False,
                    )["output"] * one_scale_factor
                    if self.loss_type == LossType.RESCALED_MSE:
                        # Divide by 1000 for equivalence with initial implementation.
                        # Without a factor of 1/1000, the VB term hurts the MSE term.
                        terms["vb"] *= self.num_timesteps / 1000.0

                target = {
                    ModelMeanType.PREVIOUS_X: self.q_posterior_mean_variance(
                        x_start=one_x_start, x_t=one_x_t, t=t
                    )[0],
                    ModelMeanType.START_X: one_x_start,
                    ModelMeanType.EPSILON: noise,
                }[self.model_mean_type]
                assert one_output.shape == target.shape == one_x_start.shape
                terms["mse"] = mean_flat((target - model_output) ** 2)
                if "vb" in terms:
                    terms["loss"] = terms["mse"] + terms["vb"]
                else:
                    terms["loss"] = terms["mse"]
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