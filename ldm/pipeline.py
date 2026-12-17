"""Loads the trained pieces (VAE + U-Net + CLIP) and turns prompts into images."""
import torch

from .diffusion import LatentDiffusion
from .text_encoder import CLIPTextEncoder
from .unet import ConditionalUNet
from .utils import to_01
from .vae import AutoencoderKL


def load_vae(path: str, device) -> AutoencoderKL:
    ckpt = torch.load(path, map_location="cpu")
    vae = AutoencoderKL(**ckpt["config"])
    vae.load_state_dict(ckpt["state_dict"])
    return vae.to(device).eval().requires_grad_(False)


class TextToImagePipeline:
    def __init__(self, vae, diffusion, text_encoder, image_size: int):
        self.vae, self.diffusion, self.text_encoder = vae, diffusion, text_encoder
        self.image_size = image_size

    @classmethod
    def from_checkpoint(cls, ldm_path: str, device, use_ema: bool = True, vae_path: str = None):
        ckpt = torch.load(ldm_path, map_location="cpu")
        unet = ConditionalUNet(**ckpt["unet_config"])
        unet.load_state_dict(ckpt["ema" if use_ema else "model"])
        diffusion = LatentDiffusion(unet, **ckpt["diffusion_config"]).to(device).eval()
        vae = load_vae(vae_path or ckpt["vae_path"], device)
        text = CLIPTextEncoder(ckpt["text_encoder"]).to(device)
        return cls(vae, diffusion, text, ckpt["image_size"])

    @torch.no_grad()
    def __call__(self, prompts, steps: int = 50, guidance: float = 5.0, eta: float = 0.0,
                 seed: int = None, negative_prompt: str = "", return_intermediates: bool = False):
        if isinstance(prompts, str):
            prompts = [prompts]
        device = self.diffusion.a_bar.device
        ctx, mask = self.text_encoder(prompts)
        nctx, nmask = self.text_encoder([negative_prompt] * len(prompts))

        f = self.vae.downsample_factor
        shape = (len(prompts), self.vae.config["z_ch"], self.image_size // f, self.image_size // f)
        gen = torch.Generator(device=device).manual_seed(seed) if seed is not None else None

        inter = []
        cb = None
        if return_intermediates:
            every = max(1, steps // 8)
            cb = lambda i, x0: inter.append(x0) if (i % every == 0) else None  # noqa: E731

        z = self.diffusion.sample(shape, ctx, mask, nctx, nmask, steps=steps,
                                  guidance=guidance, eta=eta, generator=gen, callback=cb)
        images = to_01(self.vae.from_latent(z))
        if return_intermediates:
            inter = [to_01(self.vae.from_latent(x)) for x in inter] + [images]
            return images, inter
        return images
