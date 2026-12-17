"""Gradio web demo.

    python app.py --ckpt checkpoints/ldm.pt          # then open http://127.0.0.1:7860
    python app.py --ckpt checkpoints/ldm.pt --share  # public link (e.g. from Colab)
"""
import argparse

import gradio as gr
import torch
from torchvision.utils import make_grid

from ldm.pipeline import TextToImagePipeline
from ldm.utils import get_device

EXAMPLES = [
    ["a photo of a sunflower", 5.0, 50, 0],
    ["a close-up photo of a red rose", 5.0, 50, 1],
    ["a picture of a tiger lily in bloom", 7.5, 50, 2],
    ["a photo of a water lily", 5.0, 50, 3],
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoints/ldm.pt")
    p.add_argument("--vae", default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--share", action="store_true")
    args = p.parse_args()

    pipe = TextToImagePipeline.from_checkpoint(args.ckpt, get_device(args.device), vae_path=args.vae)

    def to_pil(t, nrow):
        grid = make_grid(t, nrow=nrow, padding=2)
        return (grid.permute(1, 2, 0).cpu().numpy() * 255).astype("uint8")

    def run(prompt, guidance, steps, seed, n, negative, show_process):
        n, steps, seed = int(n), int(steps), int(seed)
        if show_process:
            imgs, inter = pipe([prompt] * n, steps=steps, guidance=guidance, seed=seed,
                               negative_prompt=negative, return_intermediates=True)
            frames = torch.stack(inter, dim=1).flatten(0, 1)
            return to_pil(imgs, n), to_pil(frames, len(inter))
        imgs = pipe([prompt] * n, steps=steps, guidance=guidance, seed=seed, negative_prompt=negative)
        return to_pil(imgs, n), None

    with gr.Blocks(title="Latent Diffusion from Scratch") as demo:
        gr.Markdown("# Latent Diffusion from Scratch\nText-to-image model trained from scratch on Oxford Flowers-102.")
        with gr.Row():
            with gr.Column():
                prompt = gr.Textbox(label="Prompt", value="a photo of a sunflower")
                negative = gr.Textbox(label="Negative prompt", value="")
                guidance = gr.Slider(1.0, 12.0, value=5.0, step=0.5, label="Guidance scale")
                steps = gr.Slider(10, 200, value=50, step=10, label="DDIM steps")
                seed = gr.Number(value=0, label="Seed", precision=0)
                n = gr.Slider(1, 8, value=4, step=1, label="Images")
                show = gr.Checkbox(label="Show denoising process")
                btn = gr.Button("Generate", variant="primary")
            with gr.Column():
                out = gr.Image(label="Result")
                proc = gr.Image(label="Denoising process (rows = images, columns = steps)")
        btn.click(run, [prompt, guidance, steps, seed, n, negative, show], [out, proc])
        gr.Examples(EXAMPLES, [prompt, guidance, steps, seed])

    demo.launch(share=args.share)


if __name__ == "__main__":
    main()
