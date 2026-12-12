"""Tests for model.py, and its numerical equivalence with the original research implementation (tf_core.py + dfm133_core.py).

The research implementation is not part of this repository. The parameter-count and causality tests always run;
the equivalence tests run only when RESEARCH_CORE_DIR points at a directory holding tf_core.py and dfm133_core.py
and are skipped otherwise.

Checks:
  1. same weights + same input -> same logits (max abs diff < 1e-5, float32 CPU), Shakespeare (V=65) and pycode (V=96) shapes;
  2. same seed -> identical initial weights (the release model consumes the RNG in the same order as the research build);
  3. parameter count 198,834 for V=65 (d 62, one head of width 62);
  4. causality: logits of a prefix do not depend on later tokens.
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
from model import TF102, config_for_vocab  # noqa: E402

CORE = Path(os.environ.get('RESEARCH_CORE_DIR', '/nonexistent'))
needs_core = pytest.mark.skipif(not (CORE / 'tf_core.py').exists(), reason='research core not available (set RESEARCH_CORE_DIR)')
KW = dict(qkn=True, init='mng', conv=4)   # TF-1.0.2 "base" arm of the research build


def _core():
    if str(CORE) not in sys.path:
        sys.path.insert(0, str(CORE))
    return importlib.import_module('tf_core')


@needs_core
@pytest.mark.parametrize('V', [65, 96])
def test_logits_match(V):
    tc = _core()
    torch.manual_seed(0)
    ref = tc.build('tf0', V, 200000, **KW).float().eval()
    mine = TF102(config_for_vocab(V)).eval()
    assert mine.cfg.d_model == ref.d and mine.cfg.heads == ref.nh
    mine.load_state_dict(ref.state_dict(), strict=True)
    with torch.no_grad():
        for p in mine.parameters():          # make the zero-init MLP-down weights non-trivial for the comparison
            p.add_(0.02 * torch.randn_like(p))
        ref.load_state_dict(mine.state_dict(), strict=True)
        X = torch.randint(0, V, (4, 128), generator=torch.Generator().manual_seed(1))
        d = (mine(X) - ref(X, 1)).abs().max().item()
    print(f'V={V} max|dlogits|={d:.3e}')
    assert d < 1e-5


@needs_core
def test_same_seed_same_init():
    tc = _core()
    torch.manual_seed(0); ref = tc.build('tf0', 65, 200000, **KW)
    torch.manual_seed(0); mine = TF102(config_for_vocab(65))
    rs = ref.state_dict()
    for k, v in mine.state_dict().items():
        assert torch.equal(v, rs[k]), k


def test_param_count():
    assert TF102(config_for_vocab(65)).num_params() == 198_834


def test_causal():
    torch.manual_seed(0); m = TF102(config_for_vocab(65)).eval()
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
        out = model(X) if not hasattr(model, 'nl') else model(X, 1)
        loss = F.cross_entropy(out.reshape(-1, V), Y.reshape(-1))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step()
    return model


@needs_core
def test_train_steps_match():
    """train.py optimizer (Muon + AdamW), WSD schedule and batch sampler reproduce the research loop step for step"""
    tc = _core()
    import train as T
    data = torch.randint(0, 65, (20000,), generator=torch.Generator().manual_seed(3))
    torch.manual_seed(0); ref = tc.build('tf0', 65, 200000, **KW)
    torch.manual_seed(0); mine = T.build_model(65)
    _train_steps(ref, lambda m: tc.make_opt(m, dict(muon=0.02, lr=3e-3, wd=0.1))[0], lambda d, g: tc.batch(d, 32, 128, g), data, 6, 0, 0)
    _train_steps(mine, lambda m: T.make_optimizer(m, 0.02, 3e-3, 0.1), lambda d, g: T.get_batch(d, 32, 128, g, 'cpu'), data, 6, 0, 0)
    rs = ref.state_dict()
    dmax = max((v - rs[k]).abs().max().item() for k, v in mine.state_dict().items())
    print(f'max|dparam| after 6 steps = {dmax:.3e}')
    assert dmax < 1e-5
