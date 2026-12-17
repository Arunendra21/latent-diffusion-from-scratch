# Latent Diffusion from Scratch: Text-to-Image

A compact, readable re-implementation of **Latent Diffusion / Stable Diffusion** (Rombach et al., 2022) in pure PyTorch, trained **from scratch** on Oxford Flowers-102. You type a prompt such as *"a close-up photo of a sunflower"* and the model draws it.

Every trainable part is written by hand: the autoencoder, the cross-attention U-Net, the noise schedule, the training objective and the sampler. The only pretrained part is the frozen CLIP text encoder, the same choice Stable Diffusion makes.

> Follow-up to [ddpm-mnist](https://github.com/Arunendra21/ddpm-mnist), which implements pixel-space DDPM on MNIST. This project moves diffusion into a learned latent space and adds text conditioning.

## Architecture

```
                         ┌──────────────────────────── training ───────────────────────────┐
 image 3×64×64 ──► VAE encoder ──► latent z₀ 4×16×16 ──► add noise (t) ──► z_t
                                                                             │
 "a photo of a rose" ──► CLIP text encoder (frozen) ──► 77×512 tokens ──► U-Net ──► predicted v
                                                                             (cross-attention)
                         └──────────────────────────── sampling ───────────────────────────┘
 noise 4×16×16 ──► 50 DDIM steps with classifier-free guidance ──► z₀ ──► VAE decoder ──► image
```

| Component | Details | Params |
|---|---|---|
| **VAE** (`ldm/vae.py`) | KL-regularised autoencoder, 64×64×3 → 16×16×4 (12× compression). Loss: L1 + VGG perceptual + PatchGAN hinge + small KL | 13.9M |
| **U-Net** (`ldm/unet.py`) | ResBlocks with timestep scale/shift, **SpatialTransformer** blocks (self-attention → cross-attention to text → GEGLU feed-forward) at every resolution, pooled-text global conditioning | 46M |
| **Text encoder** (`ldm/text_encoder.py`) | Frozen `openai/clip-vit-base-patch32` text transformer with attention masks and an embedding cache | frozen |
| **Diffusion** (`ldm/diffusion.py`) | Cosine schedule, **v-prediction**, **Min-SNR-γ** loss weighting, DDIM sampler, classifier-free guidance, negative prompts | n/a |

### Key ideas

- **Why latent space?** A 64×64×3 image has 12,288 numbers; the latent has 1,024. The U-Net runs on 16×16 maps instead of 64×64, which makes training and sampling far cheaper. The VAE handles fine pixel detail.
- **Latent scaling.** After the VAE is trained, latents are rescaled to unit variance (`scale_factor`, computed automatically), as in Stable Diffusion's `0.18215`.
- **Cross-attention.** Image tokens are the queries; CLIP text tokens are the keys and values. This is how each spatial location "reads" the prompt.
- **v-prediction.** The network predicts `v = √ᾱ·ε − √(1−ᾱ)·x₀` instead of the noise `ε`. This is more stable at high noise levels, especially with the cosine schedule.
- **Min-SNR weighting.** Caps the loss weight of easy, low-noise timesteps so training converges faster (Hang et al., 2023).
- **Classifier-free guidance.** 10% of captions are replaced with `""` during training. At sampling time: `out = out_uncond + w · (out_cond − out_uncond)`. A negative prompt simply replaces `""`.

## Project structure

```
latent-diffusion-from-scratch/
├── ldm/
│   ├── modules.py        # ResBlock, attention, SpatialTransformer, GEGLU, timestep embedding
│   ├── vae.py            # AutoencoderKL, PatchGAN discriminator, VGG perceptual loss
│   ├── unet.py           # text-conditioned U-Net
│   ├── text_encoder.py   # frozen CLIP text encoder
│   ├── diffusion.py      # schedules, v/eps objectives, Min-SNR, DDIM + CFG sampler
│   ├── data.py           # Flowers-102 with captions, or any captioned image folder
│   ├── pipeline.py       # prompt → image
│   └── utils.py          # EMA, LR schedule, helpers
├── train_vae.py          # stage 1
├── train_ldm.py          # stage 2
├── generate.py           # CLI: generate, guidance sweep, denoising process, prompt interpolation
├── app.py                # Gradio web demo
└── notebooks/train_colab.ipynb
```

## Quick start

```bash
git clone https://github.com/Arunendra21/latent-diffusion-from-scratch.git
cd latent-diffusion-from-scratch
pip install -r requirements.txt
```

No local GPU? Open [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb) in Google Colab. It runs the whole pipeline on a free T4.

### 1. Train the autoencoder

```bash
python train_vae.py --dataset flowers --steps 30000
```

Reconstructions (top row real, bottom row reconstructed) are saved to `checkpoints/vae_samples/`. The GAN loss turns on at step 10k (`--gan-start`) once reconstructions are already decent.

### 2. Train the diffusion model

```bash
python train_ldm.py --vae checkpoints/vae.pt --steps 100000 --amp
# resume after a disconnect:
python train_ldm.py --vae checkpoints/vae.pt --steps 100000 --amp --resume checkpoints/ldm.pt
```

Preview grids for 8 fixed prompts are saved to `checkpoints/ldm_samples/` every 5k steps.

### 3. Generate

```bash
python generate.py "a photo of a sunflower" "a close-up photo of a rose" --n 8
python generate.py "a photo of a tiger lily" --guidance-sweep         # rows: guidance 1 → 10
python generate.py "a photo of a water lily" --show-process          # watch the image form
python generate.py --interpolate "a photo of a sunflower" "a photo of a rose"
python generate.py "a photo of a rose" --negative "a blurry photo"   # negative prompt
```

### 4. Web demo

```bash
python app.py --ckpt checkpoints/ldm.pt          # http://127.0.0.1:7860
python app.py --ckpt checkpoints/ldm.pt --share  # public link from Colab
```

## Train on your own data

Put images in a folder with a `captions.jsonl` file:

```json
{"file": "0001.jpg", "text": "a red vintage car on a street"}
{"file": "0002.jpg", "text": ["a cat on a sofa", "a sleepy orange cat"]}
```

Then pass the folder path as the dataset:

```bash
python train_vae.py --dataset path/to/folder
python train_ldm.py --dataset path/to/folder --vae checkpoints/vae.pt
```

Any captioned set works, such as CelebA with attribute captions or a BLIP-captioned photo collection. For 128×128 images, add `--image-size 128 --mults 1 2 4 4` to the VAE so the latent stays 16×16.

## Default hyperparameters

| | VAE | LDM U-Net |
|---|---|---|
| Batch size | 32 | 64 |
| Learning rate | 2e-4 (AdamW β=(0.5, 0.9), cosine) | 1e-4 (AdamW, 1k warmup, cosine) |
| Steps | 30k | 100k |
| Other | KL 1e-6, perceptual 0.5, GAN 0.1 from 10k | EMA 0.9999, caption dropout 0.1, Min-SNR γ = 5, bf16 |

## Results

<!-- Add after training: checkpoints/vae_samples/*.png, checkpoints/ldm_samples/*.png, outputs/*.png -->

Training checkpoints write sample grids automatically:

- `checkpoints/vae_samples/`: reconstruction quality
- `checkpoints/ldm_samples/`: 8 fixed prompts (sunflower, rose, pink primrose, tiger lily, oxeye daisy, water lily, bird of paradise, passion flower) as training goes on
- `outputs/`: guidance sweeps, denoising process and prompt interpolations from `generate.py`

## Ideas to extend

- Add a FID / CLIP-score evaluation script
- Swap DDIM for DPM-Solver++ to get good samples in about 15 steps
- Train at 128×128 on CelebA-HQ with attribute captions
- Fine-tune with LoRA on the attention layers
- Replace the U-Net with a DiT (Diffusion Transformer)

## References

- Rombach et al. *High-Resolution Image Synthesis with Latent Diffusion Models.* CVPR 2022. [arXiv:2112.10752](https://arxiv.org/abs/2112.10752)
- Ho, Jain, Abbeel. *Denoising Diffusion Probabilistic Models.* 2020. [arXiv:2006.11239](https://arxiv.org/abs/2006.11239)
- Song, Meng, Ermon. *Denoising Diffusion Implicit Models.* 2021. [arXiv:2010.02502](https://arxiv.org/abs/2010.02502)
- Ho, Salimans. *Classifier-Free Diffusion Guidance.* 2022. [arXiv:2207.12598](https://arxiv.org/abs/2207.12598)
- Salimans, Ho. *Progressive Distillation for Fast Sampling of Diffusion Models* (v-prediction). 2022. [arXiv:2202.00512](https://arxiv.org/abs/2202.00512)
- Hang et al. *Efficient Diffusion Training via Min-SNR Weighting Strategy.* 2023. [arXiv:2303.09556](https://arxiv.org/abs/2303.09556)
- Radford et al. *Learning Transferable Visual Models From Natural Language Supervision* (CLIP). 2021. [arXiv:2103.00020](https://arxiv.org/abs/2103.00020)
- Nilsback, Zisserman. *Automated Flower Classification over a Large Number of Classes* (Oxford Flowers-102). 2008.

## License

MIT
