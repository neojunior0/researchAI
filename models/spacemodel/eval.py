"""Evaluate a trained Spacemodel 0.5 checkpoint: validation bits-per-character, optional MQAR, and sample generation.

  python eval.py --ckpt . --dataset shakespeare                 # val bpc (research protocol: 48 fixed windows x 32 x 128)
  python eval.py --ckpt . --dataset shakespeare --full          # also bpc over the whole validation split (non-overlapping 128-char windows)
  python eval.py --ckpt . --sample 500 --prompt "ROMEO:"        # generate text
  python eval.py --mqar                                          # train + test a fresh model on MQAR (see --help)
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from model import Spacemodel as MODEL_CLS, build_like_research  # noqa: E402
from prepare import CharTokenizer  # noqa: E402
from train import build_model, evaluate, load_split, make_optimizer  # noqa: E402


@torch.no_grad()
def full_bpc(model, val, V, device, L=128, B=64):
    n = (len(val) - 1) // L
    tot, cnt = 0.0, 0
    for i in range(0, n, B):
        ix = torch.arange(i, min(i + B, n)) * L
        W = val[ix[:, None] + torch.arange(L + 1)[None]].to(device)
        o = model(W[:, :-1]).float()
        tot += F.cross_entropy(o.reshape(-1, V), W[:, 1:].reshape(-1), reduction='sum').item()
        cnt += W[:, 1:].numel()
    return tot / cnt / math.log(2)


def mqar_batch(B, L, npairs, g, nk=64, nv=64):
    """multi-query associative recall (Zoology): npairs (key, value) pairs, then queried keys; loss/accuracy on query values"""
    X = torch.zeros(B, L + 1, dtype=torch.long)
    M = torch.zeros(B, L, dtype=torch.bool)
    for b in range(B):
        ks = torch.randperm(nk, generator=g)[:npairs]
        vs = torch.randint(nk, nk + nv, (npairs,), generator=g)
        seq = torch.stack([ks, vs], 1).reshape(-1)
        nq = (L + 1 - 2 * npairs) // 2
        qi = torch.randint(0, npairs, (nq,), generator=g)
        q = torch.stack([ks[qi], vs[qi]], 1).reshape(-1)
        full = torch.cat([seq, q])
        X[b, :len(full)] = full
        M[b, 2 * npairs:2 * npairs + 2 * nq:2] = True
    return X[:, :-1], X[:, 1:], M


def run_mqar(args, device):
    nkv = args.mqar_nkv
    torch.manual_seed(args.seed)
    model = build_model(2 * nkv, args.mqar_target).to(device)
    opt = make_optimizer(model, args.muon_lr, args.mqar_lr, 0.1)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, [args.muon_lr, args.mqar_lr], total_steps=args.mqar_steps, pct_start=0.05)
    g = torch.Generator().manual_seed(args.seed)
    t0 = time.time()
    for _ in range(args.mqar_steps):
        X, Y, M = (t.to(device) for t in mqar_batch(args.mqar_batch, args.mqar_len, args.mqar_pairs, g, nkv, nkv))
        loss = F.cross_entropy(model(X)[M], Y[M])
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step()
    g = torch.Generator().manual_seed(777)
    acc = 0.0
    with torch.no_grad():
        for _ in range(16):
            X, Y, M = (t.to(device) for t in mqar_batch(args.mqar_batch, args.mqar_len, args.mqar_pairs, g, nkv, nkv))
            acc += (model(X)[M].argmax(-1) == Y[M]).float().mean().item()
    return dict(task='mqar', L=args.mqar_len, npairs=args.mqar_pairs, nkv=nkv, steps=args.mqar_steps, params=model.num_params(),
                acc=round(acc / 16, 4), train_s=round(time.time() - t0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=str(HERE))
    ap.add_argument('--dataset', default=None, help='evaluate val bpc on this prepared dataset')
    ap.add_argument('--data-dir', default=str(HERE / 'data'))
    ap.add_argument('--full', action='store_true')
    ap.add_argument('--sample', type=int, default=0, help='number of characters to generate')
    ap.add_argument('--prompt', default='\n')
    ap.add_argument('--temperature', type=float, default=0.8)
    ap.add_argument('--top-k', type=int, default=0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--mqar', action='store_true', help='train a fresh model on MQAR and report accuracy (research protocol)')
    ap.add_argument('--mqar-len', type=int, default=512)
    ap.add_argument('--mqar-pairs', type=int, default=128)
    ap.add_argument('--mqar-nkv', type=int, default=256)
    ap.add_argument('--mqar-steps', type=int, default=2000)
    ap.add_argument('--mqar-batch', type=int, default=16)
    ap.add_argument('--mqar-target', type=int, default=100_000, help='parameter target of the MQAR model')
    ap.add_argument('--mqar-lr', type=float, default=3e-3)
    ap.add_argument('--muon-lr', type=float, default=0.04)
    args = ap.parse_args()
    dev = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    res = {}
    if args.dataset or args.sample:
        model = MODEL_CLS.from_pretrained(args.ckpt).to(dev).eval()
        tok = CharTokenizer.from_file(Path(args.ckpt) / 'tokenizer.json')
        if args.dataset:
            _, va, V = load_split(args.data_dir, args.dataset)
            assert V == tok.vocab_size, 'tokenizer of the checkpoint does not match the dataset'
            res['val_bpc'] = round(evaluate(model, va, V, dev), 4)
            if args.full:
                res['val_bpc_full'] = round(full_bpc(model, va, V, dev), 4)
        if args.sample:
            g = torch.Generator(device=dev).manual_seed(args.seed)
            idx = torch.tensor([tok.encode(args.prompt)], device=dev)
            outp = model.generate(idx, args.sample, args.temperature, args.top_k or None, generator=g)
            text = tok.decode(outp[0].tolist())
            res['sample'] = text
            print(text)
    if args.mqar:
        res['mqar'] = run_mqar(args, dev)
    print(json.dumps({k: v for k, v in res.items() if k != 'sample'}, indent=2))


if __name__ == '__main__':
    main()
