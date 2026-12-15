# Spacemodel

A small single-space character language model. Versions in chronological order:

| Version | What changed |
|---|---|
| 0.1 | Synthetic reasoning loop (generate, re-perceive) with delta-rule memory |
| 0.2 | First language version |
| 0.3 | Same-space pre-norm layers, gating, damped-oscillator kernel |
| 0.4 | Learned in-layer recurrent correction |
| 0.5 | Released model (this folder) |

All versions are described in one paper: [`paper/main.pdf`](paper/main.pdf). Only 0.5 has code.

## Spacemodel 0.5

**Weights are not distributed.** Train them yourself with `train.py`: about 75 min on one CPU thread, or minutes on a GPU. The reported numbers are the research runs (Kaggle GPU, 4 seeds). A seed-0 CPU retrain with this package reproduces them.

Spacemodel 0.5 is the final version of the line. All of its computation happens in one representation space R^d. The building blocks are:
- causal depthwise convolutions with multiplicative binding of neighbouring tokens
- three residual "flow" layers with a learned linear-recurrent correction, run as log-depth parallel scans
- a single associative memory at the end, which combines a chunkwise-parallel **delta rule** with DPFP-2 feature keys and **top-k chunk attention**.

The top-k read is softmax attention without projections; at the training length of 128 it covers every earlier position, so the model is not attention-free. `model.py` is a self-contained re-implementation of the research code, and its output is bit-identical to it (see *Equivalence* below).

## Architecture

| | |
|---|---|
| Width `d` / knowledge width `m` | 128 / 256 |
| Embedding | `x = rms(E[w])`; the table `E` is tied with the output |
| Local rule | depthwise causal conv K=8 plus binding `x·x₋₁`, `x·x₋₂`, `x·x₋₁·x₋₂` |
| Flow layers | 3 layers with dilations 2, 4, 8. Each is pre-RMS and residual: `c ← c + dilconv8 + bind + h`. Here `h` is the SwiGLU knowledge map with a learned diagonal recurrent correction `tanh(qa)` (a linear scan), plus a selective decay `s_t = a_t s_{t-1} + (1-a_t) c_t` (a second scan) |
| Memory | Delta rule `S_t = S_{t-1} + b_t k_t (v_t − k_tᵀS_{t-1})ᵀ`. Key = DPFP-2(c_{t−1}) (512 dims), value = x_t, write gate σ(w·x_t + b0), read with DPFP-2(c_t). Computed chunkwise (chunk 32, WY form, triangular solve) |
| Top-k read | per 16-token chunk, the 8 best earlier chunks are picked by mean key, followed by exact causal softmax over them and the own chunk (full causal attention when L ≤ 144) |
| Readout | `u = κ·c + mem + w_tk·topk + (s ⊙ gelu(Ξ rms c + b)) Ξ`; logits = `e^{sc} · rms(u) · rms(E)ᵀ / d + b_V` |
| Parameters | **198,212** (Shakespeare, V=65), 202,211 (pycode, V=96) |
| Constraint | the length must be a multiple of 32. `forward` right-pads automatically, which is exact because the model is causal |

## Training recipe (`train.py`, identical to the research runs)

- Data: character level. The vocabulary is the sorted set of characters. Train is the first 90% of the stream and validation the last 10% (`prepare.py`).
- 5000 steps at batch 32 × 128 characters, seed 0. The initial weights are bit-identical to the research run's for the same seed (`build_like_research`).
- Optimiser: **Muon** (momentum 0.95, Nesterov, NS-5) at lr **0.04** for the 2-D matrices with min side ≥ 16 (Ξ, W_d), plus **AdamW** at lr **1e-2**
  for everything else, including `E`. Weight decay is 0.1 on both groups. Schedule: **WSD** (5% warmup, constant, linear decay over the last 20%). Gradients are clipped at 1.0.
- Precision: fp16 autocast with a GradScaler on CUDA. The triangular solve and the state recursion of the delta rule stay in fp32. Training is fp32 on CPU.
- Metric: validation bits per character over 48 fixed windows of 32 × 128 (generator seed 4321).

```bash
pip install -r requirements.txt
python prepare.py --dataset shakespeare                      # downloads Tiny Shakespeare
python prepare.py --dataset pycode --src /path/to/pycode.txt # Python corpus: not distributed, supply your own file
python train.py --dataset shakespeare --out .              # ~about 75 min on 1 CPU thread; minutes on a GPU
python eval.py --ckpt . --dataset shakespeare --full
python eval.py --ckpt . --sample 400 --prompt "ROMEO:"
python eval.py --mqar --mqar-len 512 --mqar-pairs 128      # research MQAR protocol (fresh ~100k model, 2000 steps)
```

```python
from model import Spacemodel
m = Spacemodel.from_pretrained('.')                   # after train.py: reads config.json + model.safetensors
```

## Data

`prepare.py` builds the character vocabulary and the 90/10 split. **Tiny Shakespeare** (1,115,394 characters, V=65) is downloaded automatically from Karpathy's `char-rnn` repository.
The **Python code corpus** used in the paper (1,204,094 characters, V=96; concatenated `.py` files, mostly the Python standard library plus some third-party modules) is **not distributed**:
pass a local file with `--src`. Its SHA-256 is checked against the research file, and a warning is printed when it differs (results are then not comparable).

## Results

**Primary numbers (Kaggle T4 GPU, fp16 + `torch.compile`, 4 seeds; these are the numbers to cite).** The same code ran in two independent run sets, B and C:

| dataset | params | set C val bpc, seeds 0–3 (mean) | set B val bpc, seeds 0–3 (mean) |
|---|---|---|---|
| Shakespeare | 198,212 | 2.1233 / 2.1493 / 2.1486 / 2.1414 (**2.1406**) | 2.1162 / 2.1426 / 2.1412 / 2.1259 (**2.1315**) |
| pycode | 202,211 | 1.7413 / 1.7526 / 1.7348 / 1.7488 (**1.7444**) | 1.7409 / 1.7518 / 1.7524 / 1.7404 (**1.7464**) |

MQAR (research protocol, 99.8k-parameter variant, 2000 steps): accuracy **1.0** at L=512/128 pairs and at L=1024/192 pairs, across all 4 seeds.

**Package check (CPU retrain with this folder's `train.py`, fp32, seed 0):** Shakespeare **2.1273** (GPU seed 0: 2.1233 in set C, 2.1162 in set B).
It took about 72 min of training on one contended CPU thread (about 4.7k tok/s). The model was not retrained on pycode.

External baselines at the same data, tokenizer, ~200k parameters, batch and 5000 steps (CPU, seed 0): GPT-2-style Transformer (nanoGPT recipe, best lr of {1e-3, 3e-3, 1e-2})
Shakespeare 2.2550 / pycode 1.9642; LSTM 2.1999 / 1.9380. All numbers, ablations and the full-enwik8 scale check are in the [paper](paper/main.pdf).

## Files

`model.py` (model, config, safetensors save/load helpers) · `prepare.py` · `train.py` · `eval.py` (bpc, optional MQAR, sampling) · `config.json` (Shakespeare config; pycode: `vocab_size: 96`) ·
`test_equivalence.py` · `requirements.txt` · `paper/` (LaTeX source, `main.pdf`, figures; `paper/figures/make_figures.py` redraws every figure from `paper/figures/numbers.json`).
Weights and tokenizer files written by `train.py` are git-ignored and not distributed.

## Equivalence with the research implementation

`python -m pytest -q test_equivalence.py` always checks the parameter count (198,212) and that right-padding leaves earlier logits unchanged (causality).
The research implementation itself is not part of this repository. If you have it, set `RESEARCH_CORE_DIR` to the folder holding `dfm133_core.py`; four more tests then check
(1) identical logits for the same weights and input (max |Δ| = **0.0** for V=65 and V=96, threshold 1e-5), (2) bit-identical initial weights for the same seed,
and (3) bit-identical parameters after six optimiser steps. Without it these tests are skipped. All six passed against the research core before it was removed from the repository.

## Limitations

This is a 0.2M-parameter research model trained on about 1 MB of text. It is not a general-purpose language model.
Training on CPU is slow, about 2.5× slower per step than TF 0.1, because of many small element-wise ops and scans.
