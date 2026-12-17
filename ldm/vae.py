"""KL-regularised autoencoder (stage 1 of Latent Diffusion, Rombach et al. 2022).

Compresses a 3x64x64 image into a 4x16x16 latent (downsampling factor 4,
12x fewer numbers). Diffusion then runs in this small latent space, which is
much cheaper than running it on pixels.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from .modules import AttnBlock, Downsample, ResBlock, Upsample, norm


class DiagonalGaussian:
    def __init__(self, params: torch.Tensor):
        self.mean, logvar = params.chunk(2, dim=1)
        self.logvar = logvar.clamp(-30.0, 20.0)
        self.std = torch.exp(0.5 * self.logvar)

    def sample(self):
        return self.mean + self.std * torch.randn_like(self.mean)

    def kl(self):
        return 0.5 * (self.mean**2 + self.logvar.exp() - 1.0 - self.logvar).sum(dim=[1, 2, 3])


class Encoder(nn.Module):
    def __init__(self, in_ch=3, ch=64, mults=(1, 2, 4), z_ch=4, num_res=2):
        super().__init__()
        self.conv_in = nn.Conv2d(in_ch, ch, 3, padding=1)
        layers, cur = [], ch
        for i, m in enumerate(mults):
            for _ in range(num_res):
                layers.append(ResBlock(cur, ch * m))
                cur = ch * m
            if i != len(mults) - 1:
                layers.append(Downsample(cur))
        self.down = nn.Sequential(*layers)
        self.mid = nn.Sequential(ResBlock(cur, cur), AttnBlock(cur), ResBlock(cur, cur))
        self.out = nn.Sequential(norm(cur), nn.SiLU(), nn.Conv2d(cur, 2 * z_ch, 3, padding=1))

    def forward(self, x):
        return self.out(self.mid(self.down(self.conv_in(x))))


class Decoder(nn.Module):
    def __init__(self, out_ch=3, ch=64, mults=(1, 2, 4), z_ch=4, num_res=2):
        super().__init__()
        cur = ch * mults[-1]
        self.conv_in = nn.Conv2d(z_ch, cur, 3, padding=1)
        self.mid = nn.Sequential(ResBlock(cur, cur), AttnBlock(cur), ResBlock(cur, cur))
        layers = []
        for i, m in reversed(list(enumerate(mults))):
            for _ in range(num_res + 1):
                layers.append(ResBlock(cur, ch * m))
                cur = ch * m
            if i != 0:
                layers.append(Upsample(cur))
        self.up = nn.Sequential(*layers)
        self.out = nn.Sequential(norm(cur), nn.SiLU(), nn.Conv2d(cur, out_ch, 3, padding=1))

    def forward(self, z):
        return self.out(self.up(self.mid(self.conv_in(z))))


class AutoencoderKL(nn.Module):
    def __init__(self, ch=64, mults=(1, 2, 4), z_ch=4, num_res=2):
        super().__init__()
        self.config = dict(ch=ch, mults=tuple(mults), z_ch=z_ch, num_res=num_res)
        self.encoder = Encoder(3, ch, mults, z_ch, num_res)
        self.decoder = Decoder(3, ch, mults, z_ch, num_res)
        self.downsample_factor = 2 ** (len(mults) - 1)
        # Set after training so that latents have roughly unit variance (see train_vae.py).
        self.register_buffer("scale_factor", torch.tensor(1.0))

    def encode(self, x) -> DiagonalGaussian:
        return DiagonalGaussian(self.encoder(x))

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x, sample=True):
        post = self.encode(x)
        z = post.sample() if sample else post.mean
        return self.decode(z), post

    # Helpers used by the diffusion model: work with *scaled* latents.
    @torch.no_grad()
    def to_latent(self, x, sample=False):
        post = self.encode(x)
        return (post.sample() if sample else post.mean) * self.scale_factor

    @torch.no_grad()
    def from_latent(self, z):
        return self.decode(z / self.scale_factor)


# --------------------------------------------------------------------- losses
class PatchDiscriminator(nn.Module):
    """PatchGAN discriminator: judges realism of local patches, which sharpens textures."""

    def __init__(self, ch=64, n_layers=3):
        super().__init__()
        layers = [nn.Conv2d(3, ch, 4, 2, 1), nn.LeakyReLU(0.2, True)]
        cur = ch
        for i in range(1, n_layers):
            nxt = ch * min(2**i, 8)
            layers += [nn.Conv2d(cur, nxt, 4, 2, 1, bias=False), nn.BatchNorm2d(nxt), nn.LeakyReLU(0.2, True)]
            cur = nxt
        layers += [nn.Conv2d(cur, 1, 4, 1, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class VGGPerceptual(nn.Module):
    """Feature-space distance using a frozen ImageNet VGG16 (a light LPIPS stand-in)."""

    def __init__(self):
        super().__init__()
        vgg = torchvision.models.vgg16(weights=torchvision.models.VGG16_Weights.IMAGENET1K_V1).features[:23]
        self.slices = nn.ModuleList([vgg[:4], vgg[4:9], vgg[9:16], vgg[16:23]])
        for p in self.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def forward(self, x, y):
        x = ((x + 1) / 2 - self.mean) / self.std
        y = ((y + 1) / 2 - self.mean) / self.std
        loss = 0.0
        for s in self.slices:
            x, y = s(x), s(y)
            loss = loss + F.l1_loss(x, y)
        return loss


def hinge_d_loss(real_logits, fake_logits):
    return 0.5 * (F.relu(1.0 - real_logits).mean() + F.relu(1.0 + fake_logits).mean())
