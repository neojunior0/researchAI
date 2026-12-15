"""Spacemodel 0.5: a small character-level language model built from causal convolutions, multiplicative binding,
linear recurrences (parallel scans) and an associative delta-rule memory with top-k chunk attention.

Self-contained PyTorch implementation (no dependency on the research code base). Mathematically identical to the
research core (dfm133_core.py, "clean" configuration); parameter names match so weights load one-to-one.

Forward pass (one representation space R^d, d = 128 for Shakespeare):
  x  = rms(E[w])                                                   tied embedding table E (V x d)
  c  = rms(conv8(x) + wb0*x*x_{-1} + wb1*x*x_{-2} + wb2*x*x_{-1}*x_{-2})          local rule: depthwise causal conv + binding
  3 x Layer (dilations 2, 4, 8), each pre-rms residual:
       c <- c + dilconv8(rms c) + bind(rms c) + h
       h  = one parallel Jacobi sweep of h_t = f(rms(c_t + fb*h_{t-1})) with diagonal quasi-Newton coupling tanh(qa)
            (a linear recurrence solved with a log-depth parallel scan), f = SwiGLU "knowledge" map (m = 2d)
          + wr2 * selective decay s_t = a_t s_{t-1} + (1-a_t) c_t, a_t = sigmoid(wa*c_t + ba)   (parallel scan)
  c  = rms(c)
  memory (delta rule, chunkwise-parallel WY form): key DPFP2(c_{t-1}) (2*2*d dims), value x_t, write gate sigmoid(wb.x_t + b0),
         read with DPFP2(c_t)
  top-k: exact softmax over the 8 best earlier chunks (16 tokens each, selected by mean key) + own chunk; keys c_{t-1}, values x_t
  u  = kap*c + read_mem + tkw*read_topk + (sx * gelu(Xi rms(c) + bx)) Xi
  logits = exp(sc) * rms(u) rms(E)^T / d + bV

Constraint: the sequence length must be a multiple of 32 (memory chunk) and 16 (top-k chunk); `forward` right-pads
automatically (the model is causal, so padding on the right does not change earlier positions).
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class SpacemodelConfig:
    vocab_size: int = 65
    d_model: int = 128
    d_knowledge: int = 256      # m = 2 * d
    conv_width: int = 8
    n_layer: int = 3
    mem_chunk: int = 32
    topk: int = 8
    topk_chunk: int = 16
    dpfp_nu: int = 2
    block_size: int = 128       # training context length (used to crop the context during generation)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def rms(x, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def l2n(x, eps=1e-6):
    return x / (x.norm(dim=-1, keepdim=True) + eps)


def sh(x, k):
    """causal shift by k along time (zeros in front)"""
    return torch.cat([x.new_zeros(x.shape[0], k, x.shape[2]), x[:, :-k]], 1)


def lin_scan(a, b):
    """parallel prefix (Hillis-Steele, log2 L steps) of s_t = a_t s_{t-1} + b_t, s_0 = 0. a, b: (B, L, d)"""
    L = a.shape[1]
    sft = 1
    while sft < L:
        a2 = torch.cat([torch.ones_like(a[:, :sft]), a[:, :-sft]], 1)
        b2 = torch.cat([torch.zeros_like(b[:, :sft]), b[:, :-sft]], 1)
        b = a * b2 + b
        a = a * a2
        sft *= 2
    return b


def dpfp(x, nu):
    """DPFP feature map (Schlag et al. 2021): parameter-free expansion d -> 2*nu*d"""
    r = torch.cat([F.relu(x), F.relu(-x)], -1)
    return torch.cat([r * r.roll(i, -1) for i in range(1, nu + 1)], -1)


def delta_prepare(K, V, b, C):
    """chunkwise-parallel delta rule (DeltaNet, WY form): S_t = S_{t-1} + b_t k_t (v_t - k_t^T S_{t-1})^T"""
    if K.is_cuda and torch.is_autocast_enabled('cuda'):   # triangular solve and state recursion stay in fp32
        with torch.autocast('cuda', enabled=False):
            return delta_prepare(K.float(), V.float(), b.float(), C)
    B, L, d = K.shape
    nc = L // C
    K = K.view(B, nc, C, d)
    V = V.view(B, nc, C, -1)
    b = b.view(B, nc, C)
    A = torch.tril((b[..., None] * K) @ K.transpose(-1, -2), -1)
    I = torch.eye(C, dtype=K.dtype, device=K.device)
    Tm = torch.linalg.solve_triangular(I + A, torch.diag_embed(b), upper=False, unitriangular=True)
    W, U = Tm @ K, Tm @ V
    S = K.new_zeros(B, d, V.shape[-1])
    Ss, Ds = [], []
    for c in range(nc):
        D = U[:, c] - W[:, c] @ S
        Ss.append(S)
        Ds.append(D)
        S = S + K[:, c].transpose(-1, -2) @ D
    return torch.stack(Ss, 1), torch.stack(Ds, 1), K


def delta_read(Q, prep):
    """inclusive read o_t = q_t^T S_t"""
    Ss, Ds, K = prep
    Q = Q.to(K.dtype)
    B, nc, C, d = K.shape
    Q = Q.view(B, nc, C, d)
    o = Q @ Ss + torch.tril(Q @ K.transpose(-1, -2)) @ Ds
    return o.reshape(B, nc * C, -1)


def topk_read(Q, K, Vv, kc, C, tau):
    """per chunk of C queries, pick the kc earlier chunks whose mean key best matches the chunk's first query, then exact
    causal softmax attention over the selected chunks + own chunk"""
    B, L, d = Q.shape
    n = L // C
    kc = min(kc, n)
    Qc, Kc, Vc = Q.view(B, n, C, d), K.view(B, n, C, d), Vv.view(B, n, C, -1)
    summ = l2n(Kc.mean(2))
    sc = Qc[:, :, 0] @ summ.transpose(-1, -2)
    past = torch.tril(torch.ones(n, n, dtype=torch.bool, device=Q.device), -1)
    sc = sc.masked_fill(~past, -1e4)
    top = sc.topk(kc, -1)
    idx, ok = top.indices, top.values > -1e3
    bi = torch.arange(B, device=Q.device)[:, None, None]
    Ks = torch.cat([Kc[bi, idx].reshape(B, n, kc * C, d), Kc], 2)
    Vs = torch.cat([Vc[bi, idx].reshape(B, n, kc * C, -1), Vc], 2)
    att = tau * (Qc @ Ks.transpose(-1, -2))
    loc = torch.tril(torch.ones(C, C, dtype=torch.bool, device=Q.device))
    m = torch.cat([ok.repeat_interleave(C, -1)[:, :, None, :].expand(B, n, C, kc * C), loc.expand(B, n, C, C)], -1)
    att = torch.softmax(att.masked_fill(~m, -1e4), -1)
    return (att @ Vs).reshape(B, L, -1)


class Layer(nn.Module):
    def __init__(self, d, m, K, dil):
        super().__init__()
        self.d, self.K, self.dil, self.m2 = d, K, dil, m // 2
        self.wa = nn.Parameter(torch.zeros(d))
        self.ba = nn.Parameter(torch.full((d,), 2.0))
        self.wr2 = nn.Parameter(torch.zeros(d))
        self.qa = nn.Parameter(torch.zeros(d))
        self.fb = nn.Parameter(torch.zeros(d))
        self.a = nn.Parameter(torch.zeros(d, K))
        self.wb = nn.Parameter(torch.zeros(3, d))
        self.Xi = nn.Parameter(torch.randn(m, d) / math.sqrt(d))
        self.sx = nn.Parameter(torch.ones(m // 2) / math.sqrt(m) * 0.1)
        self.bx = nn.Parameter(torch.zeros(m))
        self.Wd = nn.Parameter(torch.randn(m // 2, d) / math.sqrt(d))

    def know(self, u):
        z = u @ self.Xi.t() + self.bx
        return (self.sx * F.silu(z[..., :self.m2]) * z[..., self.m2:2 * self.m2]) @ self.Wd

    def forward(self, r):
        B, L, d = r.shape
        c = rms(r)
        mix = F.conv1d(F.pad(c.transpose(1, 2), ((self.K - 1) * self.dil, 0)), self.a.flip(-1)[:, None, :], groups=d,
                       dilation=self.dil).transpose(1, 2)
        c1 = sh(c, 1)
        c2 = sh(c, 2)
        bnd = self.wb[0] * c * c1 + self.wb[1] * c * c2 + self.wb[2] * c * c1 * c2
        h0 = self.know(c)
        hp = sh(h0, 1)
        hn = self.know(rms(c + self.fb * hp))
        A = torch.tanh(self.qa).expand_as(hn)
        h = lin_scan(A, hn - A * hp)
        a = torch.sigmoid(self.wa * c + self.ba)
        h = h + self.wr2 * lin_scan(a, (1 - a) * c)
        return r + (mix + bnd + h)


class Spacemodel(nn.Module):
    def __init__(self, cfg: SpacemodelConfig):
        super().__init__()
        self.cfg = cfg
        V, d, m, K = cfg.vocab_size, cfg.d_model, cfg.d_knowledge, cfg.conv_width
        # creation order (and therefore RNG consumption) matches the research implementation
        self.tkw = nn.Parameter(torch.full((d,), 0.1))
        self.tkt = nn.Parameter(torch.tensor(math.log(8.0)))
        self.lays = nn.ModuleList([Layer(d, m, K, 2 ** (i + 1)) for i in range(cfg.n_layer)])
        self.wbind = nn.Parameter(torch.zeros(3, d))
        self.E = nn.Parameter(torch.randn(V, d))
        a = torch.zeros(d, K)
        a[:, 0] = 1.0
        for k in range(1, K):
            a[:, k] = 0.5 ** k
        self.a = nn.Parameter(a)
        self.wb = nn.Parameter(torch.zeros(d))
        self.b0 = nn.Parameter(torch.tensor(0.0))
        self.Xi = nn.Parameter(torch.randn(m, d) / math.sqrt(d))
        self.sx = nn.Parameter(torch.ones(m) / math.sqrt(m))
        self.bx = nn.Parameter(torch.zeros(m))
        self.kap = nn.Parameter(torch.ones(d))
        self.sc = nn.Parameter(torch.tensor(math.log(10.0)))
        self.bV = nn.Parameter(torch.zeros(V))

    @property
    def multiple(self):
        a, b = self.cfg.mem_chunk, self.cfg.topk_chunk
        return a * b // math.gcd(a, b)

    def forward(self, X):
        """X: (B, L) int64 -> logits (B, L, V). L that is not a multiple of 32/16 is right-padded internally."""
        L0 = X.shape[1]
        pad = (-L0) % self.multiple
        if pad:
            X = F.pad(X, (0, pad))
        o = self._forward(X)
        return o[:, :L0] if pad else o

    def _forward(self, X):
        cfg = self.cfg
        Er = rms(self.E)
        x = Er[X]
        c = F.conv1d(F.pad(x.transpose(1, 2), (cfg.conv_width - 1, 0)), self.a.flip(-1)[:, None, :], groups=cfg.d_model).transpose(1, 2)
        x1 = sh(x, 1)
        x2 = sh(x, 2)
        c = rms(c + self.wbind[0] * x * x1 + self.wbind[1] * x * x2 + self.wbind[2] * x * x1 * x2)
        for ly in self.lays:
            c = ly(c)
        c = rms(c)
        kprev = sh(c, 1)
        b = torch.sigmoid(x @ self.wb + self.b0)
        prep = delta_prepare(l2n(dpfp(kprev, cfg.dpfp_nu)), x, b, cfg.mem_chunk)
        ktk = l2n(sh(c, 1))
        u = self.kap * c
        u = u + delta_read(l2n(dpfp(c, cfg.dpfp_nu)), prep)
        u = u + self.tkw * topk_read(l2n(c), ktk, x, cfg.topk, cfg.topk_chunk, torch.exp(self.tkt))
        u = u + (self.sx * F.gelu(rms(c) @ self.Xi.t() + self.bx)) @ self.Xi
        return torch.exp(self.sc) * (rms(u) @ Er.t()) / cfg.d_model + self.bV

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
                  metadata={'format': 'pt', 'model': 'spacemodel-0.5'})
        cfg = dict(model_type='spacemodel-0.5', **self.cfg.to_dict())
        (path / 'config.json').write_text(json.dumps(cfg, indent=2) + '\n')

    @classmethod
    def from_pretrained(cls, path, map_location='cpu'):
        from safetensors.torch import load_file
        path = Path(path)
        cfg = SpacemodelConfig.from_dict(json.loads((path / 'config.json').read_text()))
        m = cls(cfg)
        m.load_state_dict(load_file(str(path / 'model.safetensors'), device=str(map_location)))
        return m


def _nparams(V, d, mr=2, K=8, nlay=3):
    return sum(p.numel() for p in Spacemodel(SpacemodelConfig(vocab_size=V, d_model=d, d_knowledge=mr * d, conv_width=K, n_layer=nlay)).parameters())


def build_like_research(vocab_size: int, target_params: int = 200_000, mr: int = 2) -> Spacemodel:
    """Width search exactly as the research build(): a binary search over even widths that instantiates candidate models.
    Those instantiations consume the global RNG, so calling this right after torch.manual_seed(seed) reproduces the
    research run's initial weights for that seed (Shakespeare V=65 -> d 128, 198,212 params)."""
    pc = lambda w: _nparams(vocab_size, w, mr)  # noqa: E731
    lo, hi = 4, 800
    while hi - lo > 2:
        mid = (lo + hi) // 4 * 2
        if pc(mid) < target_params:
            lo = mid
        else:
            hi = mid
    w = lo if abs(pc(lo) - target_params) <= abs(pc(hi) - target_params) else hi
    return Spacemodel(SpacemodelConfig(vocab_size=vocab_size, d_model=w, d_knowledge=mr * w))
