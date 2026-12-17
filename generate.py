"""Generate images from text.

    python generate.py "a photo of a sunflower" "a photo of a red rose" --n 4
    python generate.py "a photo of a tiger lily" --guidance-sweep
    python generate.py "a photo of a water lily" --show-process
    python generate.py --interpolate "a photo of a sunflower" "a photo of a rose"
"""
import argparse
import os

import torch
from torchvision.utils import save_image

from ldm.pipeline import TextToImagePipeline
from ldm.utils import get_device


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("prompts", nargs="*")
    p.add_argument("--ckpt", default="checkpoints/ldm.pt")
    p.add_argument("--vae", default=None, help="override the VAE path stored in the checkpoint")
    p.add_argument("--out", default="outputs")
    p.add_argument("--n", type=int, default=4, help="images per prompt")
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--guidance", type=float, default=5.0)
    p.add_argument("--negative", default="", help="negative prompt")
    p.add_argument("--eta", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--guidance-sweep", action="store_true")
    p.add_argument("--show-process", action="store_true", help="save predicted images during denoising")
    p.add_argument("--interpolate", nargs=2, metavar=("PROMPT_A", "PROMPT_B"))
    p.add_argument("--no-ema", action="store_true")
    p.add_argument("--device", default="auto")
    return p.parse_args()


def slug(text: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in text.lower())[:50].strip("_")


@torch.no_grad()
def interpolate(pipe, a, b, frames, steps, guidance, seed):
    """Blend the two prompts' text embeddings with the same starting noise."""
    ea, ma = pipe.text_encoder([a])
    eb, mb = pipe.text_encoder([b])
    nctx, nmask = pipe.text_encoder([""])
    mask = ma | mb
    out = []
    device = pipe.diffusion.a_bar.device
    f = pipe.vae.downsample_factor
    shape = (1, pipe.vae.config["z_ch"], pipe.image_size // f, pipe.image_size // f)
    for w in torch.linspace(0, 1, frames):
        ctx = (1 - w) * ea + w * eb
        gen = torch.Generator(device=device).manual_seed(seed)
        z = pipe.diffusion.sample(shape, ctx, mask, nctx, nmask, steps=steps, guidance=guidance, generator=gen)
        out.append(((pipe.vae.from_latent(z) + 1) / 2).clamp(0, 1))
    return torch.cat(out)


def main():
    args = parse_args()
    device = get_device(args.device)
    os.makedirs(args.out, exist_ok=True)
    pipe = TextToImagePipeline.from_checkpoint(args.ckpt, device, use_ema=not args.no_ema, vae_path=args.vae)

    if args.interpolate:
        imgs = interpolate(pipe, *args.interpolate, frames=8, steps=args.steps,
                           guidance=args.guidance, seed=args.seed)
        path = os.path.join(args.out, f"interp_{slug(args.interpolate[0])}__{slug(args.interpolate[1])}.png")
        save_image(imgs, path, nrow=8)
        print(f"saved {path}")
        return

    if not args.prompts:
        raise SystemExit("give at least one prompt, e.g. python generate.py \"a photo of a sunflower\"")

    for prompt in args.prompts:
        if args.guidance_sweep:
            scales = [1.0, 2.0, 3.0, 5.0, 7.5, 10.0]
            rows = [pipe([prompt] * args.n, steps=args.steps, guidance=g, seed=args.seed,
                         negative_prompt=args.negative) for g in scales]
            path = os.path.join(args.out, f"{slug(prompt)}_guidance_sweep.png")
            save_image(torch.cat(rows), path, nrow=args.n)
            print(f"saved {path}  (rows = guidance {scales})")
        elif args.show_process:
            _, inter = pipe([prompt] * args.n, steps=args.steps, guidance=args.guidance, seed=args.seed,
                            negative_prompt=args.negative, return_intermediates=True)
            frames = torch.stack(inter, dim=1).flatten(0, 1)  # each row = one image over time
            path = os.path.join(args.out, f"{slug(prompt)}_process.png")
            save_image(frames, path, nrow=len(inter))
            print(f"saved {path}")
        else:
            imgs = pipe([prompt] * args.n, steps=args.steps, guidance=args.guidance, seed=args.seed,
                        negative_prompt=args.negative, eta=args.eta)
            path = os.path.join(args.out, f"{slug(prompt)}.png")
            save_image(imgs, path, nrow=args.n)
            print(f"saved {path}")


if __name__ == "__main__":
    main()
