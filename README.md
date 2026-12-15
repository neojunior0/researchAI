# research

Abdullah Yıldız ([andyldzresearcher@gmail.com](mailto:andyldzresearcher@gmail.com))

Small language models that aim for more capability with less compute, memory and parameters.

| Model | What it is | Shakespeare bpc | Python bpc | Paper |
|---|---|---|---|---|
| [TF 0.1](models/tf-0.1) | Small Transformer: RoPE, SwiGLU, QK-Norm, short conv on q/k/v, Muon + WSD | 2.1383 | 1.7991 | [PDF](models/tf-0.1/paper/main.pdf) |
| [Spacemodel 0.5](models/spacemodel) | Single-space model: convolutions, learned recurrent correction, delta-rule memory, top-k read | 2.1361 | 1.7454 | [PDF](models/spacemodel/paper/main.pdf) |

About 200k parameters, character level, 5,000 steps × 32 × 128 characters, GPU validation means over 4 seeds (Spacemodel: 8 runs), lower is better. Each folder has the code to reproduce its numbers; weights are not distributed.

MIT license.
