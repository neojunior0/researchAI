# DFM legacy (v1.1, v1.2, v1.3, v2)

**Paper:** [`paper/main.pdf`](paper/main.pdf) · **Code:** [github.com/neojunior0/researchAI](https://github.com/neojunior0/researchAI)

This folder documents the early versions of the Dimensional Flow Model (DFM): the synthetic-reasoning model **v2** and the language line **v1.1 → v1.2 → v1.3**. It holds a paper only. **No legacy code is included.** The released, runnable successor is [`../dfm-v1.3.3/`](../dfm-v1.3.3/).

What the paper covers:
- **v2**: a generate → re-perceive loop with delta-rule memory that solves 16-hop associative recall from 1–2-hop training, and 9×9 Sudoku with a learned local rule.
- **v1.1**: the first character-level language version, and why test-time "thinking rounds" did not help on language.
- **v1.2**: same-space pre-norm layers, gating and a damped-oscillator kernel, compared against tuned baselines.
- **v1.3**: in-layer recursion solved in parallel by one learned quasi-Newton sweep; at equal compute on 10 MB of enwik8 it reaches 2.0955 bpc against 2.1362 for a tuned LSTM.
- The ideas that failed, with numbers.

`paper/figures/numbers.json` holds the data behind every figure, and `paper/figures/make_figures.py` regenerates them from that file alone.
