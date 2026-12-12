"""TF-1.0.2: a small character-level Transformer language model.

Self-contained PyTorch implementation (no dependency on the research code base).

Architecture (per block, pre-norm residual):
    h = RMSNorm(x)
    q, k, v = DepthwiseCausalConv4(h W_qkv)          # width-4 depthwise causal conv on the q/k/v channels
    q, k = RMSNorm(q), RMSNorm(k)                    # QK-norm (no weight), per head
    q, k = RoPE(q), RoPE(k)                          # rotary position embedding, half-split form
    x = x + W_o CausalSDPA(q, k, v)
    x = x + W_down (SiLU(h2 W_gate) * h2 W_up),  h2 = RMSNorm(x)      # SwiGLU MLP
Embedding: x0 = rms_norm(E[token]); output head: logits = RMSNorm(x_L) H^T (untied).
Init ("mng", modded-nanogpt style): H ~ N(0, 0.005), E = copy of H at init, attention / MLP-up
matrices U(+-sqrt(3) * 0.5 / sqrt(d)), MLP-down zero. No biases except the depthwise conv.

Parameter names match the research implementation so that weights load one-to-one.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TFConfig:
    vocab_size: int = 65
    d_model: int = 62
    n_layer: int = 4
    head_dim: int = 32            # nominal; n_head = max(1, d_model // head_dim) unless n_head is set
    n_head: Optional[int] = None  # TF-1.0.2: d_model 62 -> a single head of width 62
    conv_width: int = 4
    rope_base: float = 10000.0
    norm_eps: float = 1e-6
    block_size: int = 128         # training context length (used to crop the context during generation)

    @property
    def heads(self) -> int:
        return self.n_head or max(1, self.d_model // self.head_dim)

    @property
    def ffn_hidden(self) -> int:
        return int(round(8 * self.d_model / 3 / 8)) * 8

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w


def rope(x, base=10000.0):
    """rotary position embedding, half-split form. x: (B, H, L, hd)"""
    L, hd = x.shape[-2], x.shape[-1]
    h = hd // 2
    inv = base ** (-torch.arange(h, device=x.device, dtype=torch.float32) / h)
    ang = torch.arange(L, device=x.device, dtype=torch.float32)[:, None] * inv[None]
    cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    x1, x2 = x[..., :h], x[..., h:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)


class Block(nn.Module):
    def __init__(self, cfg: TFConfig):
        super().__init__()
        d, k = cfg.d_model, cfg.conv_width
        self.nh, self.rope_base = cfg.heads, cfg.rope_base
        self.n1 = RMSNorm(d, cfg.norm_eps)
        self.n2 = RMSNorm(d, cfg.norm_eps)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.conv = nn.Conv1d(3 * d, 3 * d, k, groups=3 * d, padding=k - 1)   # depthwise; output cropped to be causal
        self.gu = nn.Linear(d, 2 * cfg.ffn_hidden, bias=False)
        self.dn = nn.Linear(cfg.ffn_hidden, d, bias=False)

    def attn(self, x):
        B, L, d = x.shape
        z = self.qkv(self.n1(x))
        z = self.conv(z.mT)[..., :L].mT
        q, k, v = z.view(B, L, 3, self.nh, d // self.nh).permute(2, 0, 3, 1, 4)
        q, k = F.rms_norm(q, (q.shape[-1],)), F.rms_norm(k, (k.shape[-1],))
        q, k = rope(q, self.rope_base), rope(k, self.rope_base)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(a.transpose(1, 2).reshape(B, L, d))

    def mlp(self, x):
        g, u = self.gu(self.n2(x)).chunk(2, -1)
        return self.dn(F.silu(g) * u)

    def forward(self, x):
        x = x + self.attn(x)
        return x + self.mlp(x)


class TF102(nn.Module):
    def __init__(self, cfg: TFConfig):
        super().__init__()
        self.cfg = cfg
        V, d = cfg.vocab_size, cfg.d_model
        # creation order (and therefore RNG consumption) matches the research implementation
        self.E = nn.Parameter(torch.randn(V, d) * 0.02)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.nf = RMSNorm(d, cfg.norm_eps)
        self.H = nn.Parameter(torch.randn(V, d) * 0.005)
        with torch.no_grad():
            self.E.copy_(self.H)
        b = 3 ** 0.5 * 0.5 * d ** -0.5
        for n, p in self.blocks.named_parameters():
            if p.ndim != 2:
                continue
            if n.split('.')[-2] == 'dn':
                nn.init.zeros_(p)
            else:
                nn.init.uniform_(p, -b, b)

    def forward(self, idx):
        """idx: (B, L) int64 -> logits (B, L, V)"""
        x = F.rms_norm(self.E[idx], (self.cfg.d_model,))
        for blk in self.blocks:
            x = blk(x)
        return self.nf(x) @ self.H.t()

    def num_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, generator=None):
        for _ in range(max_new_tokens):
            ctx = idx[:, -self.cfg.block_size:]
            logits = self(ctx)[:, -1].float() / max(temperature, 1e-6)
            if top_k:
                v, _ = torch.topk(logits, min(top_k, logits.shape[-1]))
                logits[logits < v[:, [-1]]] = -float('inf')
            nxt = torch.multinomial(torch.softmax(logits, -1), 1, generator=generator)
            idx = torch.cat([idx, nxt], 1)
        return idx

    # ---------------- save / load (safetensors) ----------------
    def save_pretrained(self, path):
        from safetensors.torch import save_file
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        save_file({k: v.detach().contiguous().cpu() for k, v in self.state_dict().items()}, str(path / 'model.safetensors'),
                  metadata={'format': 'pt', 'model': 'tf-1.0.2'})
        cfg = dict(model_type='tf-1.0.2', **self.cfg.to_dict())
        (path / 'config.json').write_text(json.dumps(cfg, indent=2) + '\n')

    @classmethod
    def from_pretrained(cls, path, map_location='cpu'):
        from safetensors.torch import load_file
        path = Path(path)
        cfg = TFConfig.from_dict(json.loads((path / 'config.json').read_text()))
        m = cls(cfg)
        m.load_state_dict(load_file(str(path / 'model.safetensors'), device=str(map_location)))
        return m


def config_for_vocab(vocab_size: int, target_params: int = 200_000, n_layer: int = 4, head_dim: int = 32, conv_width: int = 4) -> TFConfig:
    """Pick the width (even, divisible into heads of even width) whose parameter count is closest to the target,
    as in the research protocol (Shakespeare V=65 -> d 62, 198,834 params)."""
    def heads(w): return max(1, w // head_dim)
    def hf(w): return int(round(8 * w / 3 / 8)) * 8
    def pc(w): return 2 * vocab_size * w + w + n_layer * (2 * w + 4 * w * w + 3 * w * hf(w) + 3 * w * (conv_width + 1))
    ws = [w for w in range(16, 2049, 2) if w % heads(w) == 0 and (w // heads(w)) % 2 == 0]
    best = min(ws, key=lambda w: abs(pc(w) - target_params))
    return TFConfig(vocab_size=vocab_size, d_model=best, n_layer=n_layer, head_dim=head_dim, conv_width=conv_width)
