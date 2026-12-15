"""Train Spacemodel 0.5 on a character-level dataset with the research recipe.

Recipe (identical to the research runs): batch 32 x 128 characters, 5000 steps, Muon (momentum 0.95, Nesterov,
Newton-Schulz-5, shape-scaled) for hidden 2-D matrices with min side >= 16 (embedding / head excluded) + AdamW for
all other parameters, weight decay 0.1 on both groups, WSD schedule (linear warmup 5%, constant, linear decay over
the last 20%), gradient clipping 1.0, seed 0. Mixed precision (fp16 autocast + GradScaler) only on CUDA.
Muon lr 0.04, AdamW lr 1e-2.

Usage:
  python prepare.py --dataset shakespeare
  python train.py --dataset shakespeare --out .                 # writes model.safetensors, config.json, tokenizer files
  python train.py --dataset pycode --out pycode
Validation bpc is logged every --eval-every steps (fixed 48 random windows of 128 chars, generator seed 4321).
"""
import argparse
import csv
import json
import math
import shutil
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from model import Spacemodel as MODEL_CLS, build_like_research  # noqa: E402


def build_model(vocab_size, target=200_000):
    return build_like_research(vocab_size, target)   # consumes the RNG like the research build (same init per seed)


def load_split(data_dir, dataset):
    d = Path(data_dir) / dataset
    out = []
    for name in ('train.bin', 'val.bin'):
        b = bytearray((d / name).read_bytes())
        t = torch.frombuffer(b, dtype=torch.int16).to(torch.int32) & 0xFFFF   # uint16 little-endian ids
        out.append(t.long())
    vocab = json.loads((d / 'tokenizer.json').read_text(encoding='utf-8'))['chars']
    return out[0], out[1], len(vocab)


_GD = {}


def get_batch(data, B, L, g, device):
    ix = torch.randint(0, len(data) - L - 1, (B,), generator=g)
    key = id(data)
    if key not in _GD or _GD[key][0] is not data:
        _GD[key] = (data, data.to(device))
    off = ix.to(device)[:, None] + torch.arange(L + 1, device=device)[None]
    W = _GD[key][1][off]
    return W[:, :-1], W[:, 1:]


@torch.no_grad()
def evaluate(model, val, V, device, L=128, nb=48, B=32):
    g = torch.Generator().manual_seed(4321)
    tot = 0.0
    for _ in range(nb):
        X, Y = get_batch(val, B, L, g, device)
        tot += F.cross_entropy(model(X).float().reshape(-1, V), Y.reshape(-1)).item()
    return tot / nb / math.log(2)


def _ns5(G, steps=5):
    """Newton-Schulz quintic iteration (Muon, Jordan et al. 2024)"""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    tr = X.shape[-2] > X.shape[-1]
    if tr:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        X = a * X + (b * A + c * A @ A) @ X
    return X.mT if tr else X


class MuonAdamW(torch.optim.Optimizer):
    """Muon for hidden 2-D matrices (momentum 0.95, Nesterov, NS5, scale max(1, rows/cols)^0.5), AdamW for the rest."""
    def __init__(self, groups):
        super().__init__(groups, dict(lr=1e-3, wd=0.0, muon=False, betas=(0.9, 0.999), eps=1e-8, mom=0.95, ns=5))

    @torch.no_grad()
    def step(self):
        for gr in self.param_groups:
            lr, wd = gr['lr'], gr['wd']
            ps = [p for p in gr['params'] if p.grad is not None]
            if gr['muon']:
                byshape = {}
                for p in ps:
                    byshape.setdefault(tuple(p.shape), []).append(p)
                for shp, grp in byshape.items():
                    for p in grp:
                        if 'm' not in self.state[p]:
                            self.state[p]['m'] = torch.zeros_like(p)
                    ms = [self.state[p]['m'] for p in grp]
                    gs = [p.grad for p in grp]
                    torch._foreach_mul_(ms, gr['mom'])
                    torch._foreach_add_(ms, gs)
                    U = torch.stack(gs) + gr['mom'] * torch.stack(ms)
                    O = _ns5(U, gr['ns']) * max(1.0, shp[0] / shp[1]) ** 0.5
                    torch._foreach_mul_(grp, 1 - lr * wd)
                    torch._foreach_add_(grp, list(O.to(grp[0].dtype).unbind(0)), alpha=-lr)
            else:
                for p in ps:
                    st = self.state[p]
                    g = p.grad
                    if 'm' not in st:
                        st['m'] = torch.zeros_like(p); st['v'] = torch.zeros_like(p); st['t'] = 0
                    st['t'] += 1
                    b1, b2 = gr['betas']
                    t = st['t']
                    st['m'].mul_(b1).add_(g, alpha=1 - b1)
                    st['v'].mul_(b2).addcmul_(g, g, value=1 - b2)
                    den = (st['v'] / (1 - b2 ** t)).sqrt_().add_(gr['eps'])
                    p.mul_(1 - lr * wd)
                    p.addcdiv_(st['m'], den, value=-lr / (1 - b1 ** t))


def make_optimizer(model, muon_lr, adam_lr, wd):
    ps = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    mu = [p for n, p in ps if p.ndim == 2 and min(p.shape) >= 16 and n.split('.')[-1] not in ('E', 'H')]
    ids = {id(p) for p in mu}
    ad = [p for _, p in ps if id(p) not in ids]
    print(f'Muon params {sum(p.numel() for p in mu):,}  AdamW params {sum(p.numel() for p in ad):,}', flush=True)
    return MuonAdamW([dict(params=mu, lr=muon_lr, wd=wd, muon=True), dict(params=ad, lr=adam_lr, wd=wd)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='shakespeare')
    ap.add_argument('--data-dir', default=str(HERE / 'data'))
    ap.add_argument('--out', default=str(HERE))
    ap.add_argument('--steps', type=int, default=5000)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--seq', type=int, default=128)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--muon-lr', type=float, default=0.04)
    ap.add_argument('--adam-lr', type=float, default=1e-2)
    ap.add_argument('--wd', type=float, default=0.1)
    ap.add_argument('--eval-every', type=int, default=250)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--threads', type=int, default=0, help='CPU threads (0 = torch default)')
    ap.add_argument('--curve', default=None, help='CSV path for the validation curve (default <out>/curve_<dataset>.csv)')
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    dev = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    amp = dev == 'cuda'
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    tr, va, V = load_split(args.data_dir, args.dataset)
    model = build_model(V).to(dev)
    nparams = model.num_params()
    print(f'Spacemodel 0.5 on {args.dataset}: V={V}, params {nparams:,}, device {dev}, amp {amp}, threads {torch.get_num_threads()}', flush=True)
    steps, B, L = args.steps, args.batch, args.seq
    opt = make_optimizer(model, args.muon_lr, args.adam_lr, args.wd)
    wu, dc = max(1, int(0.05 * steps)), max(1, int(0.2 * steps))
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min((i + 1) / wu, 1.0, (steps - i) / dc))
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    g = torch.Generator().manual_seed(args.seed)
    curve = [(0, evaluate(model, va, V, dev, L), float('nan'), 0.0)]
    print(f'step 0 val_bpc {curve[0][1]:.4f}', flush=True)
    train_s, t_last = 0.0, time.time()
    loss = torch.zeros(())
    for it in range(steps):
        X, Y = get_batch(tr, B, L, g, dev)
        with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
            loss = F.cross_entropy(model(X).float().reshape(-1, V), Y.reshape(-1))
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sch.step()
        if (it + 1) % args.eval_every == 0 or it + 1 == steps:
            if dev == 'cuda':
                torch.cuda.synchronize()
            train_s += time.time() - t_last
            vb = evaluate(model, va, V, dev, L)
            tb = loss.item() / math.log(2)
            curve.append((it + 1, vb, tb, train_s))
            print(f'step {it + 1} val_bpc {vb:.4f} train_bpc {tb:.4f} train_s {train_s:.0f} tok/s {(it + 1) * B * L / train_s:.0f}', flush=True)
            t_last = time.time()
    val_bpc = curve[-1][1]
    cpath = Path(args.curve) if args.curve else out / f'curve_{args.dataset}.csv'
    cpath.parent.mkdir(parents=True, exist_ok=True)
    with open(cpath, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['step', 'val_bpc', 'train_bpc_last_batch', 'train_seconds'])
        for s_, v_, t_, ts_ in curve:
            w.writerow([s_, f'{v_:.4f}', '' if math.isnan(t_) else f'{t_:.4f}', f'{ts_:.1f}'])
    model.cpu().save_pretrained(out)
    shutil.copyfile(Path(args.data_dir) / args.dataset / 'tokenizer.json', out / 'tokenizer.json')
    shutil.copyfile(Path(args.data_dir) / args.dataset / 'tokenizer_config.json', out / 'tokenizer_config.json')
    summary = dict(model='Spacemodel 0.5', dataset=args.dataset, params=nparams, steps=steps, batch=B, seq_len=L, seed=args.seed,
                   muon_lr=args.muon_lr, adam_lr=args.adam_lr, wd=args.wd, device=dev, amp=amp, threads=torch.get_num_threads(),
                   torch=torch.__version__, val_bpc=round(val_bpc, 4), train_bpc_last_batch=round(curve[-1][2], 4),
                   train_seconds=round(train_s, 1), train_tok_per_s=round(steps * B * L / train_s))
    (out / 'train_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('RESULT', json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
