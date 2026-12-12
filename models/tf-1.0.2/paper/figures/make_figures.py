"""Figures for the TF-1.0.2 paper.

Reads only numbers.json in this folder (per-seed results of the four GPU seeds, MQAR and gradient-norm curves,
the single-change ablation deltas and the CPU validation curves of TF-1.0.2 and the external baselines) and
writes fig_*.pdf next to it. Ablation sets S1-S5 are named as in the paper.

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
C = {'tf': '#6c3483', 'gpt2': '#c0392b', 'lstm': '#2e8b57', 'py': '#e08e0b'}


def main():
    num = json.loads((HERE / 'numbers.json').read_text())
    cpu, cur, base = num['cpu'], num['curves'], num['kaggle_base']

    def curve(name):
        c = cur[name]
        return np.array(c['step']), np.array(c['val_bpc'])

    # Fig: CPU learning curves (identical hardware / precision / seed), both data sets
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.45))
    for k, ds in enumerate(('shakespeare', 'pycode')):
        for name, lab, col in ((f'tf-1.0.2_{ds}', 'TF-1.0.2', C['tf']), (f'lstm_{ds}', 'LSTM', C['lstm']),
                               (f'gpt2_lr1e-2_{ds}', 'GPT-2-style', C['gpt2'])):
            s, v = curve(name)
            ax[k].plot(s[1:], v[1:], color=col, lw=1.3, label=f'{lab}: {v[-1]:.4f}')
        ax[k].set_xlabel('training step (batch 32 x 128)')
        ax[k].set_ylabel('validation bpc')
        ax[k].legend(frameon=False, loc='upper right')
    ax[0].set_ylim(2.05, 2.9)
    ax[1].set_ylim(1.7, 2.6)
    ax[0].set_title('(a) Tiny Shakespeare (CPU, seed 0)')
    ax[1].set_title('(b) Python code (CPU, seed 0)')
    fig.tight_layout()
    fig.savefig(HERE / 'fig_curves.pdf')
    plt.close(fig)

    # Fig: main bars
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.6))
    for k, ds in enumerate(('shakespeare', 'pycode')):
        sh = ds[:2]
        bars = [('TF-1.0.2\nGPU, n=4', num[f'{ds}_mean'], num[f'{ds}_std'], C['tf']),
                ('TF-1.0.2\nCPU, n=1', cpu[f'tf_{sh}']['val_bpc'], 0, 'white'),
                ('LSTM\nCPU, n=1', cpu[f'lstm_{sh}']['val_bpc'], 0, C['lstm']),
                ('GPT-2-style\nCPU, n=1', cpu[f'gpt2_{sh}']['val_bpc'], 0, C['gpt2'])]
        for i, (lab, m, sd, col) in enumerate(bars):
            ax[k].bar(i, m, color=col, edgecolor=C['tf'] if col == 'white' else 'black', lw=0.6,
                      hatch='///' if col == 'white' else None, yerr=sd if sd else None, capsize=2, width=0.68)
            ax[k].text(i, m + 0.004 + sd, f'{m:.4f}', ha='center', va='bottom', fontsize=6.5)
        ax[k].set_xticks(range(len(bars)))
        ax[k].set_xticklabels([b[0] for b in bars], fontsize=6.5)
        lo, hi = min(b[1] for b in bars), max(b[1] for b in bars)
        ax[k].set_ylim(lo - 0.06, hi + 0.04)
        ax[k].set_ylabel('validation bpc (lower is better)')
        ax[k].set_title('(a) Tiny Shakespeare' if k == 0 else '(b) Python code')
    fig.tight_layout()
    fig.savefig(HERE / 'fig_main_bars.pdf')
    plt.close(fig)

    # Fig: per-seed results and per-seed throughput (GPU)
    fig, ax = plt.subplots(1, 3, figsize=(6.6, 2.2))
    mk = ['o', 's', '^', 'D']
    for k, ds in enumerate(('shakespeare', 'pycode')):
        for s, r in enumerate(base[ds]):
            ax[k].scatter(s, r['bpc'], marker=mk[s], s=22, color=C['tf'] if k == 0 else C['py'], edgecolor='black', lw=0.4, zorder=3)
            ax[k].text(s, r['bpc'] + (0.0009 if k == 0 else 0.0012), f"{r['bpc']:.4f}", ha='center', fontsize=6)
        ax[k].axhline(num[f'{ds}_mean'], color='black', lw=0.8, ls='--')
        ax[k].set_xticks(range(4))
        ax[k].set_xlabel('seed')
        ax[k].set_xlim(-0.6, 3.6)
        ax[k].set_ylabel('validation bpc')
    ax[0].set_ylim(2.128, 2.148)
    ax[1].set_ylim(1.784, 1.817)
    ax[0].set_title('(a) Shakespeare')
    ax[1].set_title('(b) Python code')
    w = 0.38
    for k, ds in enumerate(('shakespeare', 'pycode')):
        ax[2].bar(np.arange(4) + (k - 0.5) * w, [r['train_tok_s'] / 1e3 for r in base[ds]], width=w,
                  color=C['tf'] if k == 0 else C['py'], label='Shakespeare' if k == 0 else 'Python code')
    ax[2].set_xticks(range(4))
    ax[2].set_xlabel('seed')
    ax[2].set_ylabel('train tokens/s (thousands)')
    ax[2].set_title('(c) throughput, T4')
    ax[2].set_ylim(0, 360)
    ax[2].legend(frameon=False, fontsize=6.3, loc='upper center', ncol=2)
    fig.tight_layout()
    fig.savefig(HERE / 'fig_seeds.pdf')
    plt.close(fig)

    # Fig: MQAR accuracy curves (Zoology protocol, 2-layer variant)
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.3))
    style = {'base': (C['tf'], '-', 2.0), 'shift': ('#7f8c8d', '--', 1.0), 'k_shift': ('#16a085', ':', 1.2)}
    for d in num['mqar2_curves']:
        arm = d['name'].split('_lr')[0].split('_m02')[0]
        opt = 'Muon 0.02 + AdamW 3e-3' if d['muon'] else f"AdamW {d['lr']:.2e}"
        col, ls, lw = style[arm]
        c = np.array(d['curve'])
        a = ax[0] if d['L'] == 512 else ax[1]
        a.plot(np.r_[0, c[:, 0]], np.r_[0, c[:, 1]], color=col, ls=ls, lw=lw, zorder=5 if arm == 'base' else 3,
               marker='o' if arm == 'base' else None, ms=3,
               label=f"{'TF-1.0.2' if arm == 'base' else 'ablation: ' + arm}, {opt}")
    for a, t in zip(ax, ('(a) L = 512, 128 pairs', '(b) L = 1024, 192 pairs')):
        a.set_xlabel('training step (batch 16)')
        a.set_ylabel('query accuracy')
        a.set_title(t)
        a.set_ylim(-0.03, 1.05)
        a.legend(frameon=False, fontsize=6.0, loc='lower right')
    fig.tight_layout()
    fig.savefig(HERE / 'fig_mqar.pdf')
    plt.close(fig)

    # Fig: ablation deltas
    rows = num['ablations']
    fig, ax = plt.subplots(figsize=(6.6, 2.5))
    y = np.arange(len(rows))[::-1]
    ax.barh(y + 0.18, [r['shakespeare']['delta'] for r in rows], height=0.34, color=C['tf'], label='Tiny Shakespeare')
    ax.barh(y - 0.18, [r['pycode']['delta'] for r in rows], height=0.34, color=C['py'], label='Python code')
    ax.axvline(0, color='black', lw=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r['label']}  [{r['session'].split(' ')[0]}]" for r in rows])
    ax.set_xlabel('$\\Delta$ validation bpc vs. the same-set reference (positive = change hurts)')
    ax.legend(frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout()
    fig.savefig(HERE / 'fig_ablation.pdf')
    plt.close(fig)

    # Fig: gradient-norm trajectories, all seeds
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.1))
    for k, ds in enumerate(('shakespeare', 'pycode')):
        for s, g in enumerate(num['gnorm_curves'][ds]):
            g = np.array(g)
            ax[k].plot(g[:, 0], g[:, 1], marker=mk[s], ms=3, lw=0.9, label=f'seed {s}')
        ax[k].set_xlabel('training step')
        ax[k].set_ylabel('gradient norm (pre-clip)')
        ax[k].set_title('(a) Shakespeare' if k == 0 else '(b) Python code')
    ax[0].legend(frameon=False, ncol=2, fontsize=6.5)
    fig.tight_layout()
    fig.savefig(HERE / 'fig_gnorm.pdf')
    plt.close(fig)

    # Fig: baseline lr sweep
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for tag, col in (('1e-3', '#f1948a'), ('3e-3', '#e74c3c'), ('1e-2', '#922b21')):
        s, v = curve(f'gpt2_lr{tag}_shakespeare')
        ax.plot(s[1:], v[1:], color=col, lw=1.2, label=f'lr {tag}: {v[-1]:.4f}')
    ax.set_ylim(2.2, 3.0)
    ax.set_xlabel('training step')
    ax.set_ylabel('validation bpc')
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(HERE / 'fig_lr_sweep.pdf')
    plt.close(fig)


if __name__ == '__main__':
    main()
