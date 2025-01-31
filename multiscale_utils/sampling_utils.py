import torch.nn.functional as F
import torch
import numpy as np
from torchdiffeq import odeint_adjoint as odeint

def down(x, factor):
    x_height, x_width = x.shape[-2], x.shape[-1]
    return F.interpolate(x, size=(x_height // factor, x_width // factor), mode='bilinear')


def up(x, factor):
    x_height, x_width = x.shape[-2], x.shape[-1]
    return F.interpolate(x, size=(x_height * factor, x_width * factor), mode='nearest')

class DataSampler():
    def __init__(self, num_stages, scale_factor, start_times, image_size, num_channels):
        self.num_stages = num_stages
        self.scale_factor = scale_factor
        self.start_times = start_times[::-1]
        self.end_times = (start_times[1:] + [1.])[::-1]
        self.noise_dim = image_size
        self.num_channels = num_channels

        assert len(start_times) == num_stages, "len(start_times) != num_stages"
    
    @torch.no_grad()
    def add_pyramid_noise(self, X, stage):
        B = X.shape[0]
        # 1. Get noise
        noise = torch.randn_like(X) # Max res, standard normal
        noise = down(noise, self.scale_factor ** stage) # downsample to required size

        # 2. Get time
        t_s = self.start_times[stage]
        t_e = self.end_times[stage]
        t = torch.rand(B, device=X.device) * (t_e - t_s) + t_s # U[s, e)

        x_s = up(down(X, self.scale_factor**(stage+1)), self.scale_factor) * t_s + noise * (1 - t_s)
        x_e = down(X, self.scale_factor**(stage)) * t_e + noise * (1 - t_e)
        x_t = ((t_e - t) / (t_e - t_s))[:, None, None, None] * x_s + ((t - t_s) / (t_e - t_s))[:, None, None, None] * x_e
        u_t = (x_e - x_s) / (t_e - t_s)

        return x_t, u_t, t
    
    @torch.no_grad()
    def generate(self, flow_model, noise=None, batch_size=1, device='cuda', odeint_method='dopri5'):
        if noise is None:
            noise = self.prior(batch_size).to(device)
        
        x = down(noise, self.scale_factor**(self.num_stages - 1))
        for i in range(self.num_stages):
            stage = self.num_stages - i - 1
            t_s = self.start_times[stage]
            t_e = self.end_times[stage]

            def denoiser(t, x_0):
                return flow_model(t, x_0, scale_selector=stage)

            # Flow
            x = odeint(
                denoiser,
                x,
                torch.tensor([t_s, t_e], device=device),
                method=odeint_method,
                atol=1e-5,
                rtol=1e-5,
                adjoint_method=odeint_method,
                adjoint_atol=1e-5,
                adjoint_rtol=1e-5,
                adjoint_params=flow_model.parameters(),
            )[-1]
            if i + 1 < self.num_stages:
                # Upsample
                x = up(x, self.scale_factor)
                # Renoise
                renoising = (1 - t_e) * (down(noise, self.scale_factor**(stage-1)) - up(down(noise, self.scale_factor**(stage)), self.scale_factor))
                x = x + renoising
        
        return x
    
    def prior(self, batch_size):
        return torch.randn((batch_size, self.num_channels, self.noise_dim, self.noise_dim))

