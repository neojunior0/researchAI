# researchAI

**Independent Research — Abdullah Yıldız ([andyldzresearcher@gmail.com](mailto:andyldzresearcher@gmail.com))**

## Goal

High capability from few resources: models that need less compute, less memory and fewer
parameters for the same or better quality. Every result here is measured at small scale
(about 200k parameters, character-level), with the costs reported next to the quality.

## Thoughts

A few moments that changed the direction of the work:

- **State must grow with the model.** When I grow the parameters a hundredfold, the state a
  model carries from step to step does not grow with them. That bottleneck is why I kept
  widening the memory and testing it on hard associative recall.
- **Deepen vertically, inside the flow.** Repeating the same layer saturated almost at once.
  What worked was letting a layer read its own previous output, solved in parallel, rather
  than adding more parts side by side.
- **Hardware friction is part of efficiency.** My early "pure flow" models were elegant on
  paper and slow on the chip: hundreds of small kernels per step. Since then I treat kernels
  per step and tokens per second as part of the design, not an afterthought.
- **Memory and logic are intertwined.** In a Transformer the parts that store and the parts
  that reason are nested inside each other, and I think much of its inefficiency lives there.
- **From a new architecture to a better Transformer.** Designing a full alternative turned
  into open-ended trial. The Transformer is inefficient, but it is also the architecture that
  runs best on today's hardware. So I now start from the strongest current research and
  improve it one part at a time, carrying over only what earns its place.

## Tools

- **Compute:** Kaggle notebooks on 2×T4 GPUs (one seed per GPU), a small CPU machine for
  tests and CPU baselines.
- **Training:** PyTorch, `torch.compile` (Inductor), fp16 autocast with GradScaler, fused
  AdamW, and an own Muon implementation for hidden matrices; warmup–stable–decay schedules.
- **Parallel forms:** chunkwise-parallel delta rule (WY form) and Hillis–Steele parallel scans.
- **Quality:** pytest equivalence and causality tests before every GPU run, ruff for linting,
  4 seeds per arm and a written decision rule (better on at least 3 of 4 seeds and on the mean).
- **Papers:** LaTeX, Matplotlib; every figure is regenerated from a `numbers.json` file.

## Models

Validation bits per character (lower is better) on Tiny Shakespeare / a 1.2 MB Python-code
corpus, about 200k parameters, 5,000 steps × 32 × 128 characters. Model rows are 4-seed GPU
means; the baselines are single-seed CPU runs at the same data, tokenizer, parameter budget,
batch and step count.

| Model | What it is | Shakespeare | Python code | Paper | Code |
|---|---|---|---|---|---|
| **tf-1.0.2** | Small Transformer assembled from current research: RoPE, SwiGLU, QK-Norm, short causal conv on q/k/v, Muon + WSD + fp16 | 2.1383 | 1.7991 | [PDF](models/tf-1.0.2/paper/main.pdf) | [`models/tf-1.0.2`](models/tf-1.0.2) |
| **dfm-v1.3.3** | Attention-free single-space model: in-layer recursion as parallel scans, delta-rule memory with DPFP-2 keys, top-k chunk read | **2.1361** | **1.7454** | [PDF](models/dfm-v1.3.3/paper/main.pdf) | [`models/dfm-v1.3.3`](models/dfm-v1.3.3) |
| **dfm-legacy** | Early DFM versions v1.1, v1.2, v1.3 and v2, with the ideas that failed (paper only, no code) | — | — | [PDF](models/dfm-legacy/paper/main.pdf) | [`models/dfm-legacy`](models/dfm-legacy) |
| LSTM (baseline) | Single-layer LSTM | 2.1999 | 1.9380 | | |
| GPT-2-style (baseline) | nanoGPT recipe, learning rate swept | 2.2550 | 1.9642 | | |

Notes:
- dfm-v1.3.3 values are the pooled mean of 8 runs of the released configuration
  (198,212 parameters). It is also slower: 716k multiply–accumulates per token, and on full
  enwik8 at 1M parameters it trailed a Transformer baseline (1.6541 vs 1.6258 test bpc).
- tf-1.0.2 and dfm-v1.3.3 both solve multi-query associative recall at 1024 tokens with
  accuracy 1.0.
- dfm-legacy: at equal compute on 10 MB of enwik8, DFM v1.3 reached 2.0955 bpc against
  2.1362 for a tuned LSTM, with a third of its parameters.

Weights are not distributed; each model folder has `train.py`, `eval.py`, `prepare.py` and
`test_equivalence.py`, and its README explains how to reproduce the numbers.

## License

MIT, see [LICENSE](LICENSE).
