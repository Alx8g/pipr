"""Small byte-level transformer for neural compression. No dependencies beyond torch."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return self.weight * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps))


def build_rope_cache(seq_len, head_dim, base=10000.0, device="cpu"):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    angles = torch.outer(torch.arange(seq_len, device=device).float(), inv_freq)
    emb = torch.cat((angles, angles), dim=-1)
    return emb.cos(), emb.sin()


def apply_rope(x, cos, sin):
    # x: [batch, n_head, seq, head_dim]
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    rot = torch.cat((-x2, x1), dim=-1)
    return x * cos + rot * sin


class Block(nn.Module):
    def __init__(self, d_model, n_head, d_inner):
        super().__init__()
        self.n_head = n_head
        self.d_head = d_model // n_head
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_inner, bias=False),
            nn.SiLU(),
            nn.Linear(d_inner, d_model, bias=False),
        )

    def forward(self, x, cos, sin):
        b, s, d = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).split(d, dim=2)
        q = q.view(b, s, self.n_head, self.d_head).transpose(1, 2)
        k = k.view(b, s, self.n_head, self.d_head).transpose(1, 2)
        v = v.view(b, s, self.n_head, self.d_head).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        a = a.transpose(1, 2).contiguous().view(b, s, d)
        x = x + self.proj(a)
        x = x + self.mlp(self.norm2(x))
        return x


class ByteTransformer(nn.Module):
    def __init__(self, vocab_size=256, n_layer=4, d_model=256, n_head=4, d_inner=None, ctx_len=512):
        super().__init__()
        d_inner = d_inner or d_model * 4
        self.ctx_len = ctx_len
        self.embed = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(Block(d_model, n_head, d_inner) for _ in range(n_layer))
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.embed.weight  # weight tying
        cos, sin = build_rope_cache(ctx_len, d_model // n_head)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx):
        # idx: [batch, seq] of byte values; returns logits [batch, seq, vocab]
        # Embedding lookup as a one-hot matmul: the forward result is bitwise
        # identical to a gather (1.0 * row + exact zeros), but the backward is a
        # deterministic matmul.  F.embedding's backward on MPS accumulates with
        # nonatomic-order-sensitive scatter-adds and is NOT run-to-run bitwise
        # reproducible, which desynchronises encoder/decoder weight updates.
        x = F.one_hot(idx, self.embed.num_embeddings).to(self.embed.weight.dtype) @ self.embed.weight
        cos = self.cos[: idx.shape[1]][None, None, :, :]
        sin = self.sin[: idx.shape[1]][None, None, :, :]
        for blk in self.blocks:
            x = blk(x, cos, sin)
        return self.head(self.norm(x))


def param_count(model):
    return sum(p.numel() for p in model.parameters())
