import torch
import torch.nn as nn
from torchdiffeq import odeint_adjoint as odeint


ADAPTIVE_SOLVER = ["dopri5", "dopri8", "adaptive_heun", "bosh3"]


class NFECount(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.register_buffer("nfe", torch.tensor(0.0))

    def __call__(self, t, x, *args, **kwargs):
        self.nfe += 1.0
        return self.model(t, x, *args, **kwargs)


def sample_from_model(model, x_0, model_kwargs, args):
    if args.method in ADAPTIVE_SOLVER:
        options = {
            "dtype": torch.float64,
        }
    else:
        options = {"step_size": args.step_size, "perturb": args.perturb}
    if args.compute_nfe:
        # model.count_nfe = True
        model = NFECount(model).to(x_0.device)  # count wrapper

    t = torch.tensor([1.0, 0.0], device="cuda")

    def denoiser(t, x_0):
        if args.cfg_scale > 1.0:
            return model.forward_with_cfg(t, x_0, **model_kwargs)
        else:
            return model(t, x_0, **model_kwargs)

    fake_image = odeint(
        denoiser,
        x_0,
        t,
        method=args.method,
        atol=args.atol,
        rtol=args.rtol,
        adjoint_method=args.method,
        adjoint_atol=args.atol,
        adjoint_rtol=args.rtol,
        options=options,
        adjoint_params=model.parameters(),
    )
    if args.compute_nfe:
        return fake_image, model.nfe
    return fake_image


def lfm_run_sampling(model, first_stage_model, num_samples, generator, args, device, cls_index=None,):
    x = generator.randn(num_samples, args.num_in_channels, args.image_size // args.f, args.image_size // args.f).to(device)
    if args.num_classes in [None, 1]:
        model_kwargs = {}
    else:
        if cls_index is None:
            y = generator.randint(0, args.num_classes, (num_samples,), device=device)
        else:
            y = torch.ones(num_samples, device=device, dtype=torch.long) * cls_index
            y = y.long()

        # Setup classifier-free guidance:
        if args.cfg_scale > 1.0:
            x = torch.cat([x, x], 0)
            y_null = (
                torch.tensor([args.num_classes - 1] * num_samples, device=device)
                if "DiT" in args.model_type
                else torch.zeros_like(y)
            )
            y = torch.cat([y, y_null], 0)
            model_kwargs = dict(y=y, cfg_scale=args.cfg_scale)
        else:
            model_kwargs = dict(y=y)

    if not args.use_karras_samplers:
        fake_sample = sample_from_model(model, x, model_kwargs, args)[-1]
    else:
        fake_sample = sample_from_model_with_fixed_step_solve(model, x, model_kwargs, generator, args)

    if args.cfg_scale > 1.0:
        fake_sample, _ = fake_sample.chunk(2, dim=0)  # Remove null class samples

    if args.image_space:
        fake_image = fake_sample
    else:
        fake_image = first_stage_model.decode(fake_sample / args.scale_factor).sample
    return fake_image
