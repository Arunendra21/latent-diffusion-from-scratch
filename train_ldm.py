"""Stage 2: train the text-conditioned diffusion U-Net in the VAE's latent space.

    python train_ldm.py --vae checkpoints/vae.pt --steps 100000
"""
import argparse
import os
import random

import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm

from ldm.data import build_dataset, collate
from ldm.diffusion import LatentDiffusion
from ldm.pipeline import TextToImagePipeline, load_vae
from ldm.text_encoder import CLIPTextEncoder
from ldm.unet import ConditionalUNet
from ldm.utils import EMA, count_params, cosine_lr, get_device, seed_everything

PREVIEW_PROMPTS = [
    "a photo of a sunflower", "a photo of a rose", "a photo of a pink primrose",
    "a photo of a tiger lily", "a photo of an oxeye daisy", "a photo of a water lily",
    "a photo of a bird of paradise", "a photo of a passion flower",
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--vae", default="checkpoints/vae.pt")
    p.add_argument("--dataset", default="flowers")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out", default="checkpoints/ldm.pt")
    p.add_argument("--image-size", type=int, default=64)
    p.add_argument("--text-encoder", default="openai/clip-vit-base-patch32")
    # model
    p.add_argument("--ch", type=int, default=128)
    p.add_argument("--mults", type=int, nargs="+", default=[1, 2, 2])
    p.add_argument("--attn-levels", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    # diffusion
    p.add_argument("--timesteps", type=int, default=1000)
    p.add_argument("--schedule", choices=["cosine", "linear"], default="cosine")
    p.add_argument("--prediction", choices=["v", "eps"], default="v")
    p.add_argument("--min-snr-gamma", type=float, default=5.0, help="0 disables Min-SNR weighting")
    p.add_argument("--p-uncond", type=float, default=0.1, help="caption dropout for classifier-free guidance")
    # optimisation
    p.add_argument("--steps", type=int, default=100000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--ema-decay", type=float, default=0.9999)
    p.add_argument("--amp", action="store_true", help="bfloat16 autocast on CUDA")
    p.add_argument("--resume", default="")
    # logging
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--sample-every", type=int, default=5000)
    p.add_argument("--save-every", type=int, default=5000)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def checkpoint(args, unet, ema, opt, step):
    return {
        "unet_config": unet.config,
        "diffusion_config": dict(timesteps=args.timesteps, schedule=args.schedule,
                                 prediction=args.prediction, min_snr_gamma=args.min_snr_gamma),
        "model": unet.state_dict(),
        "ema": ema.shadow.state_dict(),
        "opt": opt.state_dict(),
        "step": step,
        "vae_path": args.vae,
        "text_encoder": args.text_encoder,
        "image_size": args.image_size,
    }


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = get_device(args.device)
    out_dir = os.path.dirname(args.out) or "."
    sample_dir = os.path.join(out_dir, "ldm_samples")
    os.makedirs(sample_dir, exist_ok=True)

    vae = load_vae(args.vae, device)
    text = CLIPTextEncoder(args.text_encoder).to(device)
    ds = build_dataset(args.dataset, args.data_dir, args.image_size)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
                        num_workers=args.num_workers, collate_fn=collate, persistent_workers=args.num_workers > 0)

    unet = ConditionalUNet(in_ch=vae.config["z_ch"], ch=args.ch, mults=args.mults,
                           attn_levels=args.attn_levels, context_dim=text.dim,
                           heads=args.heads, dropout=args.dropout)
    diffusion = LatentDiffusion(unet, args.timesteps, args.schedule, args.prediction, args.min_snr_gamma).to(device)
    ema = EMA(unet, args.ema_decay)
    opt = torch.optim.AdamW(unet.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: cosine_lr(s, args.warmup, args.steps))

    step = 0
    if args.resume:
        ck = torch.load(args.resume, map_location=device)
        unet.load_state_dict(ck["model"])
        ema.shadow.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        step = ema.num_updates = ck["step"]
        for _ in range(step):
            sched.step()
        print(f"resumed at step {step}")

    print(f"U-Net {count_params(unet):.1f}M params | {len(ds)} images | device {device}")
    use_amp = args.amp and device.type == "cuda"

    it = iter(loader)
    pbar = tqdm(total=args.steps, initial=step, desc="LDM")
    running = 0.0
    while step < args.steps:
        try:
            x, captions = next(it)
        except StopIteration:
            it = iter(loader)
            x, captions = next(it)
        # Caption dropout teaches the same network the unconditional model (for CFG).
        captions = ["" if random.random() < args.p_uncond else c for c in captions]

        with torch.no_grad():
            z0 = vae.to_latent(x.to(device), sample=True)
            ctx, mask = text(captions)

        unet.train()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            loss = diffusion.loss(z0, ctx, mask)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
        opt.step()
        sched.step()
        ema.update(unet)

        step += 1
        running += loss.item()
        pbar.update(1)
        if step % args.log_every == 0:
            pbar.set_postfix(loss=f"{running / args.log_every:.4f}", lr=f"{sched.get_last_lr()[0]:.2e}")
            running = 0.0

        if step % args.save_every == 0 or step == args.steps:
            torch.save(checkpoint(args, unet, ema, opt, step), args.out)

        if step % args.sample_every == 0 or step == args.steps:
            ema_diff = LatentDiffusion(ema.shadow, args.timesteps, args.schedule, args.prediction).to(device)
            pipe = TextToImagePipeline(vae, ema_diff, text, args.image_size)
            imgs = pipe(PREVIEW_PROMPTS, steps=50, guidance=5.0, seed=0)
            save_image(imgs, os.path.join(sample_dir, f"step_{step:06d}.png"), nrow=len(PREVIEW_PROMPTS))
    pbar.close()
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
