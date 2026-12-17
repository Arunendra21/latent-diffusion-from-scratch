"""Stage 1: train the autoencoder that maps images <-> latents.

    python train_vae.py --dataset flowers --steps 30000
"""
import argparse
import os

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm

from ldm.data import build_dataset, collate
from ldm.utils import count_params, cosine_lr, get_device, seed_everything, to_01
from ldm.vae import AutoencoderKL, PatchDiscriminator, VGGPerceptual, hinge_d_loss


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="flowers", help="'flowers' or a folder with captions.jsonl")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out", default="checkpoints/vae.pt")
    p.add_argument("--image-size", type=int, default=64)
    p.add_argument("--ch", type=int, default=64)
    p.add_argument("--mults", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--z-ch", type=int, default=4)
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--kl-weight", type=float, default=1e-6)
    p.add_argument("--perceptual-weight", type=float, default=0.5, help="0 disables the VGG loss")
    p.add_argument("--gan-weight", type=float, default=0.1, help="0 disables the discriminator")
    p.add_argument("--gan-start", type=int, default=10000, help="step at which the GAN loss turns on")
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--sample-every", type=int, default=2000)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def save(vae, path):
    torch.save({"config": vae.config, "state_dict": vae.state_dict()}, path)


@torch.no_grad()
def compute_scale_factor(vae, loader, device, batches=20):
    """1 / std of the latents, so the diffusion model sees roughly unit-variance inputs."""
    zs = []
    for i, (x, _) in enumerate(loader):
        if i >= batches:
            break
        zs.append(vae.encode(x.to(device)).mean)
    return 1.0 / torch.cat(zs).flatten().std()


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = get_device(args.device)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    sample_dir = os.path.join(os.path.dirname(args.out) or ".", "vae_samples")
    os.makedirs(sample_dir, exist_ok=True)

    ds = build_dataset(args.dataset, args.data_dir, args.image_size)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
                        num_workers=args.num_workers, collate_fn=collate, persistent_workers=args.num_workers > 0)

    vae = AutoencoderKL(args.ch, args.mults, args.z_ch).to(device)
    print(f"VAE {count_params(vae):.1f}M params | {len(ds)} images | latent "
          f"{args.z_ch}x{args.image_size // vae.downsample_factor}x{args.image_size // vae.downsample_factor}")
    opt = torch.optim.AdamW(vae.parameters(), lr=args.lr, betas=(0.5, 0.9))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: cosine_lr(s, 500, args.steps))

    perceptual = VGGPerceptual().to(device) if args.perceptual_weight > 0 else None
    disc = PatchDiscriminator().to(device) if args.gan_weight > 0 else None
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr, betas=(0.5, 0.9)) if disc else None

    step, it = 0, iter(loader)
    pbar = tqdm(total=args.steps, desc="VAE")
    while step < args.steps:
        try:
            x, _ = next(it)
        except StopIteration:
            it = iter(loader)
            x, _ = next(it)
        x = x.to(device)
        recon, post = vae(x)

        rec = F.l1_loss(recon, x)
        kl = post.kl().mean()  # summed over latent dims, averaged over the batch
        loss = rec + args.kl_weight * kl
        p_loss = perceptual(recon, x) if perceptual else torch.zeros((), device=device)
        loss = loss + args.perceptual_weight * p_loss

        use_gan = disc is not None and step >= args.gan_start
        g_loss = torch.zeros((), device=device)
        if use_gan:
            g_loss = -disc(recon).mean()
            loss = loss + args.gan_weight * g_loss

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(vae.parameters(), 1.0)
        opt.step()
        sched.step()

        d_loss = torch.zeros((), device=device)
        if use_gan:
            d_loss = hinge_d_loss(disc(x), disc(recon.detach()))
            opt_d.zero_grad(set_to_none=True)
            d_loss.backward()
            opt_d.step()

        step += 1
        pbar.update(1)
        if step % args.log_every == 0:
            pbar.set_postfix(l1=f"{rec.item():.4f}", kl=f"{kl.item():.0f}", lpips=f"{p_loss.item():.3f}",
                             g=f"{g_loss.item():.3f}", d=f"{d_loss.item():.3f}")
        if step % args.sample_every == 0 or step == args.steps:
            vae.eval()
            with torch.no_grad():
                r, _ = vae(x[:8], sample=False)
            save_image(to_01(torch.cat([x[:8], r])), os.path.join(sample_dir, f"step_{step:06d}.png"), nrow=8)
            vae.train()
            save(vae, args.out)
    pbar.close()

    vae.eval()
    sf = compute_scale_factor(vae, loader, device)
    vae.scale_factor.fill_(sf)
    save(vae, args.out)
    print(f"saved {args.out}  (latent scale factor = {sf:.4f})")


if __name__ == "__main__":
    main()
