# TF-1.0.2: a 199k-parameter character-level Transformer

**Code:** [github.com/neojunior0/researchAI](https://github.com/neojunior0/researchAI) (`models/tf-1.0.2/`) · **Paper:** [`paper/main.pdf`](paper/main.pdf)

**Weights are not distributed.** Train them yourself with `train.py`: about 30 min on one CPU thread, or minutes on a GPU. The reported numbers are the research runs (Kaggle GPU, 4 seeds). A seed-0 CPU retrain with this package reproduces them.

TF-1.0.2 is the baseline of our Transformer research line. It is a small, modern decoder-only Transformer. On top of a Llama-style
block it adds three things: QK-norm, modded-nanogpt initialisation, and a width-4 depthwise causal convolution on the
q/k/v channels before RoPE. Everything here is plain PyTorch in one file (`model.py`), with no dependency on our research code.

## Architecture

| | |
|---|---|
| Layers | 4 pre-norm blocks |
| Width `d` | 62 (Shakespeare, V=65; also 62 for pycode, V=96) |
| Heads | 1 head of width 62 (`n_head = d // 32`) |
| Attention | `RMSNorm → W_qkv → depthwise causal conv (k=4, with bias) on q,k,v → QK-RMSNorm (no weight) → RoPE (base 1e4) → causal SDPA → W_o` |
| MLP | SwiGLU, hidden 168 (`round(8d/3/8)*8`) |
| Embedding / head | `x0 = rms_norm(E[token])`; untied head: `logits = RMSNorm(x_L) Hᵀ` |
| Norms | RMSNorm (eps 1e-6) with a learned scale; final RMSNorm |
| Biases | none, apart from the conv |
| Init | `H ~ N(0, 0.005)`, `E = H` at init, q/k/v/o and MLP-up `U(±√3·0.5/√d)`, MLP-down zero |
| Parameters | **198,834** (Shakespeare), 202,678 (pycode) |
| Context | trained at 128 characters |

## Training recipe (`train.py`, identical to the research runs)

- Data: character level. The vocabulary is the sorted set of characters in the corpus. Train is the first 90% of the stream and validation the last 10% (`prepare.py`).
- 5000 steps at batch 32 × 128 characters (20.5M training tokens), seed 0.
- Optimiser: **Muon** (momentum 0.95, Nesterov, Newton–Schulz-5, scaled by `max(1, rows/cols)^0.5`) at lr **0.02** for the
  hidden 2-D matrices (q/k/v, o, MLP), plus **AdamW** (β 0.9/0.999) at lr **3e-3** for the embedding, head, norms and conv. Weight decay is 0.1 on both groups.
- Schedule: **WSD**, with linear warmup over 5% of steps, then constant, then a linear decay to 0 over the last 20%. Gradients are clipped at 1.0.
- Precision: fp16 autocast with a GradScaler on CUDA, and fp32 on CPU.
- Metric: validation bits per character over 48 fixed random windows of 32 × 128 characters (generator seed 4321).

```bash
pip install -r requirements.txt
python prepare.py --dataset shakespeare                   # downloads tiny-shakespeare
python prepare.py --dataset pycode --src /path/to/pycode.txt   # Python corpus: not distributed, supply your own file
python train.py --dataset shakespeare --out .              # ~about 30 min on 1 CPU thread; minutes on a GPU
python eval.py --ckpt . --dataset shakespeare --full       # val bpc
python eval.py --ckpt . --sample 400 --prompt "ROMEO:"     # text sample
```

Loading the weights:

```python
from model import TF102
from prepare import CharTokenizer
m = TF102.from_pretrained('.')                    # after train.py: reads config.json + model.safetensors
tok = CharTokenizer.from_file('tokenizer.json')
```

## Data

`prepare.py` builds the character vocabulary and the 90/10 split. **Tiny Shakespeare** (1,115,394 characters, V=65) is downloaded automatically from Karpathy's `char-rnn` repository.
The **Python code corpus** used in the paper (1,204,094 characters, V=96; concatenated `.py` files, mostly the Python standard library plus some third-party modules) is **not distributed**:
pass a local file with `--src`. Its SHA-256 is checked against the research file, and a warning is printed when it differs (results are then not comparable).

## Results

**Primary numbers (Kaggle T4 GPU, fp16 + `torch.compile`, 4 seeds; these are the numbers to cite):**

| dataset | params | val bpc, seeds 0–3 | mean |
|---|---|---|---|
| Shakespeare | 198,834 | 2.1351 / 2.1314 / 2.1433 / 2.1435 | **2.1383** |
| pycode | 202,678 | 1.8124 / 1.8018 / 1.7936 / 1.7887 | **1.7991** |

MQAR (Zoology MQAR2 protocol, 2-layer 98.8k-parameter variant, 20,000 steps): accuracy 1.0 at L=512/128 pairs and at L=1024/192 pairs.

**Package check (CPU retrain with this folder's `train.py`, fp32, seed 0):** Shakespeare **2.1328** (GPU seed 0: 2.1351) and pycode **1.8108**
(GPU seed 0: 1.8124). Each took about 28 min of training on one contended CPU thread (about 12k tok/s).

External baselines at the same data, tokenizer, ~200k parameters, batch and 5000 steps (CPU, seed 0): GPT-2-style Transformer (nanoGPT recipe, best lr of {1e-3, 3e-3, 1e-2})
Shakespeare 2.2550 / pycode 1.9642; LSTM 2.1999 / 1.9380. Ablations, efficiency numbers and curves are in the [paper](paper/main.pdf).

## Files

`model.py` (model, config, safetensors save/load helpers) · `prepare.py` (data and char tokenizer) · `train.py` · `eval.py` (bpc, optional MQAR, sampling) ·
`config.json` (Shakespeare config; the pycode config differs only in `vocab_size: 96`) · `test_equivalence.py` · `requirements.txt` ·
`paper/` (LaTeX source, `main.pdf`, figures; `paper/figures/make_figures.py` redraws every figure from `paper/figures/numbers.json`).
`train.py` writes weights and tokenizer files to `--out`; these are git-ignored and not distributed.

## Equivalence with the research implementation

`python -m pytest -q test_equivalence.py` always checks the parameter count (198,834) and that the model is causal (a shorter prefix gives the same logits).
The research implementation itself is not part of this repository. If you have it, set `RESEARCH_CORE_DIR` to the folder holding `dfm133_core.py` and `tf_core.py`; four more tests then check
(1) identical logits for the same weights and input (max |Δ| = **0.0** for V=65 and V=96, threshold 1e-5, fp32 CPU), (2) bit-identical initial weights for the same seed,
and (3) bit-identical parameters after six optimiser steps (Muon + AdamW + WSD + the batch sampler). Without it these tests are skipped. All of them passed against the research core before it was removed from the repository.

## Limitations

This is a 0.2M-parameter research model trained on about 1 MB of text. It produces Shakespeare-like character strings, not coherent text. It has no safety tuning and is not meant for any downstream use.
