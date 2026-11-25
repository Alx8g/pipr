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
        # Fused RMSNorm uses the same mathematical operation as the explicit
        # pow/mean/rsqrt chain but avoids several large activation-sized
        # intermediate kernels in both forward and backward.  Encode/decode
        # always use the same implementation, so the numeric contract remains
        # symmetric even though the kernel sequence differs.
        return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)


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


def apply_rope_signed(x, cos, signed_sin):
    """RoPE using a pre-signed sine table, reducing coding-path kernel count.

    If ``signed_sin`` is [-sin(half), +sin(half)] then this is exactly the
    same rotation as apply_rope.  It is used only in the no-grad KV-cache
    coding path, where encode and decode run the same fused operations.
    """
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    rot = torch.cat((x2, x1), dim=-1)
    return torch.addcmul(x * cos, rot, signed_sin)


def rms_norm_fast(norm, x):
    """Fused RMSNorm for the no-grad coding path (same math, fewer kernels)."""
    return F.rms_norm(x, (x.shape[-1],), norm.weight, norm.eps)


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
        q = apply_rope_signed(q, cos, sin)
        k = apply_rope_signed(k, cos, sin)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        a = a.transpose(1, 2).contiguous().view(b, s, d)
        x = x + self.proj(a)
        x = x + self.mlp(self.norm2(x))
        return x

    def forward_prefill(self, x, cos, sin, cache, start_pos=0):
        """Parallel causal forward over a prompt, recording keys/values.

        The cache is positional rather than append-oriented: positions are
        absolute within the codec's current window, so callers can prefill
        positions 0..s-1 and then step at exactly position s.  Only the coding
        path uses this routine; it is always run under torch.no_grad().
        """
        b, s, d = x.shape
        h = rms_norm_fast(self.norm1, x)
        q, k, v = self.qkv(h).split(d, dim=2)
        q = q.view(b, s, self.n_head, self.d_head).transpose(1, 2)
        k = k.view(b, s, self.n_head, self.d_head).transpose(1, 2)
        v = v.view(b, s, self.n_head, self.d_head).transpose(1, 2)
        q = apply_rope_signed(q, cos, sin)
        k = apply_rope_signed(k, cos, sin)
        end_pos = start_pos + s
        cache["k"][:, :, start_pos:end_pos].copy_(k)
        cache["v"][:, :, start_pos:end_pos].copy_(v)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        a = a.transpose(1, 2).contiguous().view(b, s, d)
        x = x + self.proj(a)
        x = x + self.mlp(rms_norm_fast(self.norm2, x))
        return x

    def forward_step(self, x, cos, sin, cache, pos):
        """Advance one token at absolute-in-window position ``pos``.

        The new key/value are written before attention, so the single query
        attends to positions 0..pos inclusive.  Since the valid cache prefix
        contains no future positions, no causal mask is needed here.
        """
        b, s, d = x.shape
        if s != 1:
            raise ValueError("forward_step expects a single position")
        h = rms_norm_fast(self.norm1, x)
        q, k, v = self.qkv(h).split(d, dim=2)
        q = q.view(b, s, self.n_head, self.d_head).transpose(1, 2)
        k = k.view(b, s, self.n_head, self.d_head).transpose(1, 2)
        v = v.view(b, s, self.n_head, self.d_head).transpose(1, 2)
        q = apply_rope_signed(q, cos, sin)
        k = apply_rope_signed(k, cos, sin)
        cache["k"][:, :, pos:pos + 1].copy_(k)
        cache["v"][:, :, pos:pos + 1].copy_(v)
        ck = cache["k"][:, :, :pos + 1]
        cv = cache["v"][:, :, :pos + 1]
        a = F.scaled_dot_product_attention(q, ck, cv, is_causal=False)
        # For seq_len=1 the transposed view is already contiguous-compatible,
        # so view() avoids an extra device copy that contiguous() would cause.
        a = a.transpose(1, 2).view(b, s, d)
        x = x + self.proj(a)
        x = x + self.mlp(rms_norm_fast(self.norm2, x))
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
        half = sin.shape[-1] // 2
        sin_signed = torch.cat((-sin[:, :half], sin[:, half:]), dim=-1)
        self.register_buffer("sin_signed", sin_signed, persistent=False)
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
        sin = self.sin_signed[: idx.shape[1]][None, None, :, :]
        for blk in self.blocks:
            x = blk(x, cos, sin)
        return self.head(self.norm(x))

    def init_cache(self, batch_size, max_len, device=None, dtype=None):
        """Allocate reusable per-layer K/V cache tensors.

        Tensors are deliberately allocated once per segment batch rather than
        once per byte.  Only prefixes written in the current window are ever
        read, so stale entries beyond that prefix do not need clearing.
        """
        if device is None:
            device = self.embed.weight.device
        if dtype is None:
            dtype = self.embed.weight.dtype
        cache = []
        for blk in self.blocks:
            shape = (batch_size, blk.n_head, max_len, blk.d_head)
            cache.append({
                "k": torch.empty(shape, device=device, dtype=dtype),
                "v": torch.empty(shape, device=device, dtype=dtype),
            })
        return cache

    def prefill(self, idx, cache, start_pos=0):
        """Run a causal prompt through all layers and fill ``cache``.

        The final language-model head is intentionally not evaluated: prompt
        positions are needed only as context for later coding steps, and their
        logits are never consumed by the codec.
        """
        seq_len = idx.shape[1]
        if seq_len == 0:
            return None
        # Keep the required one-hot matmul, but flatten batch/time so MPS uses
        # its cheaper 2-D mm path rather than a degenerate 3-D batched matmul.
        oh = F.one_hot(idx, self.embed.num_embeddings).to(self.embed.weight.dtype)
        x = torch.mm(oh.reshape(-1, self.embed.num_embeddings),
                     self.embed.weight).view(idx.shape[0], seq_len, -1)
        end_pos = start_pos + seq_len
        cos = self.cos[start_pos:end_pos][None, None, :, :]
        sin = self.sin_signed[start_pos:end_pos][None, None, :, :]
        for blk, blk_cache in zip(self.blocks, cache):
            x = blk.forward_prefill(x, cos, sin, blk_cache, start_pos)
        return x

    def step(self, idx, cache, pos):
        """Run one input token at absolute-in-window position ``pos``.

        ``idx`` has shape [batch, 1].  The returned logits occupy the same
        position index as in the full forward: they predict the next byte in
        the codec's window coordinate system.
        """
        # Same required one-hot matmul as training, expressed as a 2-D mm for
        # the single-position coding path (bitwise-identical row selection).
        oh = F.one_hot(idx, self.embed.num_embeddings).to(self.embed.weight.dtype)
        x = torch.mm(oh.reshape(-1, self.embed.num_embeddings),
                     self.embed.weight).view(idx.shape[0], 1, -1)
        cos = self.cos[pos:pos + 1][None, None, :, :]
        sin = self.sin_signed[pos:pos + 1][None, None, :, :]
        for blk, blk_cache in zip(self.blocks, cache):
            x = blk.forward_step(x, cos, sin, blk_cache, pos)
        return self.head(rms_norm_fast(self.norm, x))


def param_count(model):
    return sum(p.numel() for p in model.parameters())
