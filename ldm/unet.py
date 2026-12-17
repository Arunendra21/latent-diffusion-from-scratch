"""Text-conditioned U-Net that predicts noise in latent space.

Each resolution level has ResBlocks (conditioned on the timestep through
scale/shift) followed by SpatialTransformers (self-attention + cross-attention
to the CLIP text tokens). Same design as Stable Diffusion, just much smaller.
"""
import torch
import torch.nn as nn

from .modules import Downsample, ResBlock, SpatialTransformer, TimestepEmbedding, Upsample, norm


class ConditionalUNet(nn.Module):
    def __init__(
        self,
        in_ch: int = 4,
        ch: int = 128,
        mults=(1, 2, 2),
        num_res: int = 2,
        attn_levels=(0, 1, 2),
        context_dim: int = 512,
        heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.config = dict(in_ch=in_ch, ch=ch, mults=tuple(mults), num_res=num_res,
                           attn_levels=tuple(attn_levels), context_dim=context_dim,
                           heads=heads, dropout=dropout)
        emb_dim = ch * 4
        self.time_embed = TimestepEmbedding(ch, emb_dim)
        # The pooled text embedding also nudges the timestep embedding (global conditioning).
        self.pool_proj = nn.Linear(context_dim, emb_dim)
        self.conv_in = nn.Conv2d(in_ch, ch, 3, padding=1)

        def level_block(cin, cout, level):
            layers = [ResBlock(cin, cout, emb_dim, dropout)]
            if level in attn_levels:
                layers.append(SpatialTransformer(cout, context_dim, heads))
            return nn.ModuleList(layers)

        self.down, skips, cur = nn.ModuleList(), [ch], ch
        for lvl, m in enumerate(mults):
            for _ in range(num_res):
                self.down.append(level_block(cur, ch * m, lvl))
                cur = ch * m
                skips.append(cur)
            if lvl != len(mults) - 1:
                self.down.append(nn.ModuleList([Downsample(cur)]))
                skips.append(cur)

        self.mid = nn.ModuleList([
            ResBlock(cur, cur, emb_dim, dropout),
            SpatialTransformer(cur, context_dim, heads),
            ResBlock(cur, cur, emb_dim, dropout),
        ])

        self.up = nn.ModuleList()
        for lvl, m in reversed(list(enumerate(mults))):
            for _ in range(num_res + 1):
                self.up.append(level_block(cur + skips.pop(), ch * m, lvl))
                cur = ch * m
            if lvl != 0:
                self.up.append(nn.ModuleList([Upsample(cur)]))

        self.out = nn.Sequential(norm(cur), nn.SiLU(), nn.Conv2d(cur, in_ch, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    @staticmethod
    def _run(block, h, emb, context, mask):
        for layer in block:
            if isinstance(layer, ResBlock):
                h = layer(h, emb)
            elif isinstance(layer, SpatialTransformer):
                h = layer(h, context, mask)
            else:
                h = layer(h)
        return h

    def forward(self, x, t, context, mask=None):
        # Mean-pool the valid text tokens for a global summary of the prompt.
        if mask is not None:
            m = mask.unsqueeze(-1).to(context.dtype)
            pooled = (context * m).sum(1) / m.sum(1).clamp(min=1)
        else:
            pooled = context.mean(1)
        emb = self.time_embed(t) + self.pool_proj(pooled)

        h = self.conv_in(x)
        hs = [h]
        for block in self.down:
            h = self._run(block, h, emb, context, mask)
            hs.append(h)
        h = self._run(self.mid, h, emb, context, mask)
        for block in self.up:
            if isinstance(block[0], Upsample):
                h = block[0](h)
            else:
                h = self._run(block, torch.cat([h, hs.pop()], dim=1), emb, context, mask)
        return self.out(h)
