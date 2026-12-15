"""Tests for model.py, and its numerical equivalence with the original research implementation (dfm133_core.py).

The research implementation is not part of this repository. The parameter-count and causality tests always run;
the equivalence tests run only when RESEARCH_CORE_DIR points at a directory holding dfm133_core.py and are skipped otherwise.

Checks:
  1. same weights + same input -> same logits (max abs diff < 1e-5, float32 CPU), Shakespeare (V=65) and pycode (V=96) shapes;
  2. same seed -> identical initial weights (build_like_research consumes the RNG exactly like the research build());
  3. parameter count 198,212 for V=65 (d 128, m 256);
  4. right-padding for lengths that are not a multiple of 32 leaves the logits unchanged (causality).
Run: python -m pytest -q test_equivalence.py   (optionally RESEARCH_CORE_DIR=/path/to/core)
"""
import importlib
import os
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from model import Spacemodel, SpacemodelConfig, build_like_research  # noqa: E402

CORE = Path(os.environ.get('RESEARCH_CORE_DIR', '/nonexistent'))
needs_core = pytest.mark.skipif(not (CORE / 'dfm133_core.py').exists(), reason='research core not available (set RESEARCH_CORE_DIR)')


def _core():
    if str(CORE) not in sys.path:
        sys.path.insert(0, str(CORE))
    return importlib.import_module('dfm133_core')


@needs_core
@pytest.mark.parametrize('V', [65, 96])
def test_logits_match(V):
    dc = _core()
    torch.manual_seed(0)
    ref = dc.build('dfm', V, 200000, mr=2).eval()
    mine = Spacemodel(SpacemodelConfig(vocab_size=V, d_model=ref.d, d_knowledge=ref.m)).eval()
    mine.load_state_dict(ref.state_dict(), strict=True)
    with torch.no_grad():
        for p in mine.parameters():          # perturb so zero-init gates/branches are exercised
            p.add_(0.05 * torch.randn_like(p))
        ref.load_state_dict(mine.state_dict(), strict=True)
        X = torch.randint(0, V, (4, 128), generator=torch.Generator().manual_seed(1))
        d = (mine(X) - ref(X, 1)).abs().max().item()
    print(f'V={V} d={ref.d} max|dlogits|={d:.3e}')
    assert d < 1e-5


@needs_core
def test_same_seed_same_init():
    dc = _core()
    torch.manual_seed(0); ref = dc.build('dfm', 65, 200000, mr=2)
    torch.manual_seed(0); mine = build_like_research(65)
    rs = ref.state_dict()
    assert set(rs) == set(mine.state_dict())
    for k, v in mine.state_dict().items():
        assert torch.equal(v, rs[k]), k


def test_param_count():
    assert build_like_research(65).num_params() == 198_212


def test_right_pad_causal():
    torch.manual_seed(0); m = build_like_research(65).eval()
    X = torch.randint(0, 65, (2, 128), generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        full = m(X); part = m(X[:, :77])
    assert (full[:, :77] - part).abs().max().item() < 1e-5


def _train_steps(model, make_opt, batch, data, n, muon_lr, adam_lr, steps=5000):
    import torch.nn.functional as F
    opt = make_opt(model)
    wu, dc = max(1, int(0.05 * steps)), max(1, int(0.2 * steps))
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min((i + 1) / wu, 1.0, (steps - i) / dc))
    g = torch.Generator().manual_seed(0)
    V = model.E.shape[0]
    for _ in range(n):
        X, Y = batch(data, g)
        out = model(X, 1) if type(model).__name__ == 'DFM' else model(X)
        loss = F.cross_entropy(out.reshape(-1, V), Y.reshape(-1))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step()
    return model


@needs_core
def test_train_steps_match():
    """train.py optimizer (Muon + AdamW), WSD schedule and batch sampler reproduce the research loop step for step"""
    dc = _core()
    import train as T
    data = torch.randint(0, 65, (20000,), generator=torch.Generator().manual_seed(3))
    torch.manual_seed(0); ref = dc.build('dfm', 65, 200000, mr=2)
    torch.manual_seed(0); mine = T.build_model(65)
    _train_steps(ref, lambda m: dc.make_opt(m, dict(muon=0.04, lr=1e-2, wd=0.1))[0], lambda d, g: dc.batch(d, 32, 128, g), data, 6, 0, 0)
    _train_steps(mine, lambda m: T.make_optimizer(m, 0.04, 1e-2, 0.1), lambda d, g: T.get_batch(d, 32, 128, g, 'cpu'), data, 6, 0, 0)
    rs = ref.state_dict()
    dmax = max((v - rs[k]).abs().max().item() for k, v in mine.state_dict().items())
    print(f'max|dparam| after 6 steps = {dmax:.3e}')
    assert dmax < 1e-5
