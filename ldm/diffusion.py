"""Gaussian diffusion in latent space, with epsilon- or v-prediction, DDIM sampling
and classifier-free guidance."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def cosine_alphas_bar(T: int, s: float = 0.008) -> torch.Tensor:
    t = torch.arange(T + 1, dtype=torch.float64) / T
    f = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
    betas = (1 - f[1:] / f[:-1]).clamp(max=0.999)
    return torch.cumprod(1 - betas, 0)


def linear_alphas_bar(T: int) -> torch.Tensor:
    # "scaled linear" schedule used by Stable Diffusion
    betas = torch.linspace(0.00085**0.5, 0.012**0.5, T, dtype=torch.float64) ** 2
    return torch.cumprod(1 - betas, 0)


def _bc(v: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    return v.gather(0, t)[:, None, None, None]


class LatentDiffusion(nn.Module):
    def __init__(self, unet: nn.Module, timesteps: int = 1000, schedule: str = "cosine",
                 prediction: str = "v", min_snr_gamma: float = 5.0):
        super().__init__()
        assert prediction in ("eps", "v")
        self.unet = unet
        self.T = timesteps
        self.prediction = prediction
        self.min_snr_gamma = min_snr_gamma
        a_bar = cosine_alphas_bar(timesteps) if schedule == "cosine" else linear_alphas_bar(timesteps)
        self.register_buffer("a_bar", a_bar.float(), persistent=False)
        self.register_buffer("sqrt_a", a_bar.sqrt().float(), persistent=False)
        self.register_buffer("sqrt_1ma", (1 - a_bar).sqrt().float(), persistent=False)

    # -------------------------------------------------------------- training
    def loss(self, z0, context, mask=None):
        b = z0.shape[0]
        t = torch.randint(0, self.T, (b,), device=z0.device)
        noise = torch.randn_like(z0)
        sa, s1 = _bc(self.sqrt_a, t), _bc(self.sqrt_1ma, t)
        zt = sa * z0 + s1 * noise
        target = noise if self.prediction == "eps" else sa * noise - s1 * z0
        pred = self.unet(zt, t, context, mask)
        mse = F.mse_loss(pred, target, reduction="none").mean(dim=[1, 2, 3])

        # Min-SNR weighting (Hang et al. 2023): stops easy, low-noise steps from dominating.
        if self.min_snr_gamma:
            snr = self.a_bar[t] / (1 - self.a_bar[t])
            w = snr.clamp(max=self.min_snr_gamma)
            w = w / snr if self.prediction == "eps" else w / (snr + 1)
            mse = mse * w
        return mse.mean()

    # ------------------------------------------------------------- sampling
    def _model_out_to_eps_x0(self, out, zt, t):
        sa, s1 = _bc(self.sqrt_a, t), _bc(self.sqrt_1ma, t)
        if self.prediction == "eps":
            eps = out
            x0 = (zt - s1 * eps) / sa
        else:
            x0 = sa * zt - s1 * out
            eps = s1 * zt + sa * out
        return eps, x0

    @torch.no_grad()
    def sample(self, shape, context, mask, null_context, null_mask, steps: int = 50,
               guidance: float = 5.0, eta: float = 0.0, generator=None, callback=None):
        """DDIM sampling with classifier-free guidance.

        context / mask:            text embeddings for the prompts       [B, L, D] / [B, L]
        null_context / null_mask:  embeddings of the empty prompt ""      [B, L, D] / [B, L]
        """
        device = self.a_bar.device
        z = torch.randn(shape, device=device, generator=generator)
        times = torch.linspace(self.T - 1, 0, steps, device=device).round().long()
        use_cfg = guidance != 1.0

        for i, ti in enumerate(times):
            t = ti.expand(shape[0])
            if use_cfg:
                out = self.unet(torch.cat([z, z]), torch.cat([t, t]),
                                torch.cat([context, null_context]), torch.cat([mask, null_mask]))
                out_c, out_u = out.chunk(2)
                out = out_u + guidance * (out_c - out_u)
            else:
                out = self.unet(z, t, context, mask)
            eps, x0 = self._model_out_to_eps_x0(out, z, t)

            a_t = self.a_bar[ti]
            a_prev = self.a_bar[times[i + 1]] if i + 1 < steps else torch.tensor(1.0, device=device)
            sigma = eta * ((1 - a_prev) / (1 - a_t) * (1 - a_t / a_prev)).sqrt()
            noise = torch.randn(shape, device=device, generator=generator) if eta > 0 else 0.0
            z = a_prev.sqrt() * x0 + (1 - a_prev - sigma**2).clamp(min=0).sqrt() * eps + sigma * noise
            if callback is not None:
                callback(i, x0)
        return z
