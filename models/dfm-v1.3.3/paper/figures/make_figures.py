"""Figures for the DFM v1.3.3 paper.

Reads only numbers.json in this folder (the per-seed results, ablation means, scale-check numbers and the
validation curves behind every figure and table) and writes fig_*.pdf next to it.

Run-set names follow the paper: A = original research implementation, B and C = two runs of the cleaned
re-implementation (models/dfm-v1.3.3), D and E = earlier leave-one-out ablation sets.

    python make_figures.py        # needs numpy + matplotlib
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
plt.rcParams.update({'font.family': 'serif', 'font.size': 8.5, 'axes.titlesize': 9, 'axes.labelsize': 8.5,
                     'legend.fontsize': 7.5, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
                     'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42,
                     'axes.grid': True, 'grid.alpha': 0.25, 'grid.linewidth': 0.5})
C = {'dfm': '#1f4e9a', 'dfm2': '#5b8bd6', 'dfm3': '#9cbbe8', 'gpt2': '#c0392b', 'lstm': '#2e8b57'}


def main():
    N = json.loads((HERE / 'numbers.json').read_text())
    sess, cpu, cur = N['kaggle_sessions'], N['cpu'], N['curves']
    loo, lab, en = N['A_leave_one_out'], N['lab_notebook_only'], N['enwik8_scale_check']

    def curve(name):
        c = cur[name]
        return np.array(c['step']), np.array(c['val_bpc']), np.array(c['train_seconds'])

    # Fig: CPU learning curves on Shakespeare (identical hardware / precision / seed)
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.45))
    for name, lab_, col in (('dfm-v1.3.3_shakespeare', 'DFM v1.3.3 (198,212)', C['dfm']),
                            ('lstm_shakespeare', 'LSTM (200,765)', C['lstm']),
                            ('gpt2_lr1e-2_shakespeare', 'GPT-2-style (197,036)', C['gpt2'])):
        s, v, t = curve(name)
        ax[0].plot(s[1:], v[1:], color=col, lw=1.3, label=lab_)
        ax[1].plot(t[1:] / 60, v[1:], color=col, lw=1.3, label=lab_)
    for a in ax:
        a.set_ylim(2.05, 2.9)
        a.set_ylabel('validation bpc')
    ax[0].set_xlabel('training step (batch 32 x 128)')
    ax[1].set_xlabel('training time, minutes (contended CPU thread)')
    ax[0].set_title('(a) per step')
    ax[1].set_title('(b) per wall-clock minute')
    ax[0].legend(frameon=False, loc='upper right')
    fig.tight_layout()
    fig.savefig(HERE / 'fig_curves.pdf')
    plt.close(fig)

    # Fig: main bar chart, both data sets
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.7), gridspec_kw={'width_ratios': [6, 5]})
    for k, ds in enumerate(('shakespeare', 'pycode')):
        bars = [(f'DFM\nset {t}\nGPU, n=4', sess[t][ds + '_mean'], sess[t][ds + '_std'], col)
                for t, col in (('A', C['dfm']), ('B', C['dfm2']), ('C', C['dfm3']))]
        if ds == 'shakespeare':
            bars.append(('DFM\nretrain\nCPU, n=1', cpu['dfm']['val_bpc'], 0, 'white'))
        bars += [('LSTM\n\nCPU, n=1', cpu['lstm_' + ds[:2]]['val_bpc'], 0, C['lstm']),
                 ('GPT-2-\nstyle\nCPU, n=1', cpu['gpt2_' + ds[:2]]['val_bpc'], 0, C['gpt2'])]
        for i, (lab_, m, sd, col) in enumerate(bars):
            ax[k].bar(i, m, color=col, edgecolor=C['dfm'] if col == 'white' else 'black', lw=0.6,
                      hatch='///' if col == 'white' else None, yerr=sd if sd else None, capsize=2, width=0.7)
            ax[k].text(i, m + 0.004 + sd, f'{m:.4f}', ha='center', va='bottom', fontsize=6.3)
        ax[k].set_xticks(np.arange(len(bars)))
        ax[k].set_xticklabels([b[0] for b in bars], fontsize=6.0)
        lo, hi = min(b[1] for b in bars), max(b[1] for b in bars)
        ax[k].set_ylim(lo - 0.06, hi + 0.04)
        ax[k].set_ylabel('validation bpc (lower is better)')
        ax[k].set_title('(a) Tiny Shakespeare' if k == 0 else '(b) Python code')
    fig.tight_layout()
    fig.savefig(HERE / 'fig_main_bars.pdf')
    plt.close(fig)

    # Fig: per-seed spread across the three run sets of the same architecture
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.3))
    mk = {0: 'o', 1: 's', 2: '^', 3: 'D'}
    for k, ds in enumerate(('shakespeare', 'pycode')):
        for j, t in enumerate(('A', 'B', 'C')):
            vals = sess[t][ds]
            for s, v in enumerate(vals):
                ax[k].scatter(j + (s - 1.5) * 0.08, v, marker=mk[s], s=16, color=[C['dfm'], C['dfm2'], C['dfm3']][j],
                              edgecolor='black', lw=0.4, label=f'seed {s}' if j == 0 else None, zorder=3)
            ax[k].hlines(np.mean(vals), j - 0.25, j + 0.25, color='black', lw=1.0, zorder=4)
        ax[k].set_xticks([0, 1, 2])
        ax[k].set_xticklabels(['set A (research)', 'set B (clean)', 'set C (clean)'])
        ax[k].set_xlim(-0.5, 2.5)
        ax[k].set_ylabel('validation bpc')
        ax[k].set_title('(a) Tiny Shakespeare' if k == 0 else '(b) Python code')
    ax[0].legend(frameon=False, ncol=2, fontsize=6.5, loc='upper left')
    fig.tight_layout()
    fig.savefig(HERE / 'fig_seeds.pdf')
    plt.close(fig)

    # Fig: ablations of DFM's own components (set A from per-seed logs, sets D/E lab-notebook means)
    D, E = lab['D'], lab['E_delta']
    rows = [('$-$WSD schedule', loo['no_wsd']['shakespeare_delta'], loo['no_wsd']['pycode_delta'], 'A'),
            ('$-$DPFP-2 keys', loo['no_dpfp']['shakespeare_delta'], loo['no_dpfp']['pycode_delta'], 'A'),
            ('$-$fp16 autocast', loo['no_fp16']['shakespeare_delta'], loo['no_fp16']['pycode_delta'], 'A')]
    for key, label in (('no_muon', '$-$Muon (AdamW only)'), ('no_tk8', '$-$top-k chunk read'),
                       ('no_selp', '$-$selective decay'), ('no_swi', 'SwiGLU$\\to$GEGLU (wider)')):
        rows.append((label, D[key][0] - D['full'][0], D[key][1] - D['full'][1], 'D'))
    rows += [('$-$in-layer recursion', E['no_nl'][0], E['no_nl'][1], 'E'),
             ('$-$readout knowledge term', E['no_h'][0], E['no_h'][1], 'E')]
    fig, ax = plt.subplots(figsize=(6.6, 2.7))
    y = np.arange(len(rows))[::-1]
    ax.barh(y + 0.18, [r[1] for r in rows], height=0.34, color=C['dfm'], label='Tiny Shakespeare')
    ax.barh(y - 0.18, [r[2] for r in rows], height=0.34, color='#e08e0b', label='Python code')
    ax.axvline(0, color='black', lw=0.7)
    ax.axvspan(-0.02, 0.02, color='grey', alpha=0.15, lw=0, label='single-seed GPU noise ($\\pm$0.02)')
    ax.set_yticks(y)
    ax.set_yticklabels([f'{r[0]}  [set {r[3]}]' for r in rows])
    ax.set_xlabel('$\\Delta$ validation bpc when removed (positive = the component helps)')
    ax.legend(frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3)
    fig.tight_layout()
    fig.savefig(HERE / 'fig_ablation.pdf')
    plt.close(fig)

    # Fig: full-enwik8 scale check (~1M params) + throughput + compute
    fig, ax = plt.subplots(1, 3, figsize=(6.6, 2.2))
    for i, (k, col) in enumerate((('dfm', C['dfm']), ('tf', C['gpt2']))):
        e = en[k]
        ax[0].bar(i, e['test_mean'], color=col, width=0.6)
        ax[0].scatter([i - 0.1, i + 0.1], e['test'], color='black', s=10, zorder=3)
        ax[0].text(i, max(e['test']) + 0.004, f"mean {e['test_mean']:.4f}", ha='center', fontsize=6.5)
        ax[1].bar(i, np.mean(e['tok_s']) / 1e3, color=col, width=0.6)
        ax[1].text(i, np.mean(e['tok_s']) / 1e3 + 8, f"{np.mean(e['tok_s'])/1e3:.0f}k", ha='center', fontsize=6.5)
        ax[2].bar(i, e['mac_tok'] / 1e6, color=col, width=0.6)
        ax[2].text(i, e['mac_tok'] / 1e6 + 0.05, f"{e['mac_tok']/1e6:.2f}M", ha='center', fontsize=6.5)
    for a in ax:
        a.set_xticks([0, 1])
        a.set_xticklabels(['DFM', 'GPT-style\nTransformer'], fontsize=7)
    ax[0].set_ylim(1.58, 1.68)
    ax[0].set_ylabel('enwik8 test bpc')
    ax[1].set_ylabel('train tokens/s (thousands)')
    ax[2].set_ylabel('MAC per token (analytic)')
    ax[0].set_title('(a) quality, n=2')
    ax[1].set_title('(b) throughput, T4')
    ax[2].set_title('(c) compute')
    fig.tight_layout()
    fig.savefig(HERE / 'fig_enwik8.pdf')
    plt.close(fig)

    # Fig: baseline fairness: GPT-2-style lr sweep on Shakespeare (CPU) + baseline curves on Python code
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.3))
    for tag, col in (('1e-3', '#f1948a'), ('3e-3', '#e74c3c'), ('1e-2', '#922b21')):
        s, v, _ = curve(f'gpt2_lr{tag}_shakespeare')
        ax[0].plot(s[1:], v[1:], color=col, lw=1.2, label=f'lr {tag}: final {v[-1]:.4f}')
    ax[0].set_ylim(2.2, 3.0)
    ax[0].set_xlabel('training step')
    ax[0].set_ylabel('validation bpc')
    ax[0].set_title('(a) GPT-2-style lr sweep, Shakespeare')
    ax[0].legend(frameon=False)
    for name, lab_, col in (('lstm_pycode', 'LSTM (199,824)', C['lstm']), ('gpt2_lr1e-2_pycode', 'GPT-2-style (198,958)', C['gpt2'])):
        s, v, _ = curve(name)
        ax[1].plot(s[1:], v[1:], color=col, lw=1.2, label=f'{lab_}: {v[-1]:.4f}')
    ax[1].set_ylim(1.85, 2.8)
    ax[1].set_xlabel('training step')
    ax[1].set_title('(b) external baselines, Python code')
    ax[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(HERE / 'fig_baselines.pdf')
    plt.close(fig)


if __name__ == '__main__':
    main()
