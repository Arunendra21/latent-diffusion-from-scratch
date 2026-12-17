"""Frozen CLIP text encoder. Turns a prompt into a sequence of token embeddings
that the U-Net attends to through cross-attention."""
import torch
import torch.nn as nn


class CLIPTextEncoder(nn.Module):
    def __init__(self, name: str = "openai/clip-vit-base-patch32", max_length: int = 77, cache_size: int = 4096):
        super().__init__()
        from transformers import CLIPTextModel, CLIPTokenizer

        self.tokenizer = CLIPTokenizer.from_pretrained(name)
        self.model = CLIPTextModel.from_pretrained(name).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.max_length = max_length
        self.dim = self.model.config.hidden_size
        # Datasets with template captions repeat the same strings a lot, so cache them.
        self.cache_size = cache_size
        self._cache = {}

    @property
    def device(self):
        return next(self.model.parameters()).device

    @torch.no_grad()
    def _encode(self, texts):
        tok = self.tokenizer(texts, padding="max_length", max_length=self.max_length,
                             truncation=True, return_tensors="pt").to(self.device)
        out = self.model(input_ids=tok.input_ids, attention_mask=tok.attention_mask)
        return out.last_hidden_state, tok.attention_mask.bool()

    @torch.no_grad()
    def forward(self, texts):
        """Returns (embeddings [B, L, D], mask [B, L])."""
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if missing:
            emb, mask = self._encode(missing)
            if len(self._cache) + len(missing) > self.cache_size:
                self._cache.clear()
            for t, e, m in zip(missing, emb, mask):
                self._cache[t] = (e, m)
        if any(t not in self._cache for t in texts):  # batch larger than the cache
            return self._encode(list(texts))
        embs, masks = zip(*(self._cache[t] for t in texts))
        return torch.stack(embs), torch.stack(masks)

    def to(self, *args, **kwargs):
        self._cache.clear()
        return super().to(*args, **kwargs)
