"""Figures for the TF 0.1 report.

Reads only numbers.json in this folder (per-seed results of the four GPU seeds, MQAR and gradient-norm curves,
the single-change ablation deltas and the CPU validation curves of TF 0.1 and the reference baselines) and
writes fig_*.pdf next to it. Ablation sets S1-S5 are named as in the report.
Uses Inter from ../fonts when it is there (falls back to the matplotlib default otherwise).

    python make_figures.py        # needs numpy + matplotlib
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

HERE = Path(__file__).resolve().parent
FONTS = HERE.parent / 'fonts'
family = 'sans-serif'
for f in ('Inter-Regular.ttf', 'Inter-SemiBold.ttf', 'Inter-Medium.ttf'):
    if (FONTS / f).exists():
        font_manager.fontManager.addfont(str(FONTS / f))
        family = 'Inter'

INK, MUTED, HAIR = '#1d1d1f', '#6e6e73', '#d2d2d7'
W = 5.9  # inches, equals the text width of the report
plt.rcParams.update({
    'font.family': family, 'font.size': 7.6, 'axes.titlesize': 8, 'axes.titleweight': 'semibold',
    'axes.labelsize': 7.6, 'legend.fontsize': 6.8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'text.color': INK, 'axes.labelcolor': INK, 'axes.edgecolor': HAIR, 'xtick.color': MUTED, 'ytick.color': MUTED,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6,
    'xtick.major.size': 0, 'ytick.major.size': 0, 'xtick.minor.size': 0, 'ytick.minor.size': 0,
    'axes.grid': True, 'grid.color': HAIR, 'grid.alpha': 0.6, 'grid.linewidth': 0.4,
    'axes.titlelocation': 'left', 'axes.titlepad': 6, 'legend.frameon': False,
    'pdf.fonttype': 42, 'mathtext.fontset': 'custom', 'mathtext.rm': family, 'mathtext.it': family,
    'mathtext.bf': family})
C = {'tf': '#0071e3', 'gpt2': INK, 'lstm': '#8e8e93', 'py': '#9cc6f6'}


def main():
    num = json.loads((HERE / 'numbers.json').read_text())
    cpu, cur, base = num['cpu'], num['curves'], num['kaggle_base']

    def curve(name):
        c = cur[name]
        return np.array(c['step']), np.array(c['val_bpc'])

    # Fig: CPU learning curves (identical hardware / precision / seed), both data sets
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.45))
    for k, ds in enumerate(('shakespeare', 'pycode')):
        for name, lab, col in ((f'tf-0.1_{ds}', 'TF 0.1', C['tf']), (f'lstm_{ds}', 'LSTM', C['lstm']),
                               (f'gpt2_lr1e-2_{ds}', 'GPT-2-style', C['gpt2'])):
            s, v = curve(name)
            ax[k].plot(s[1:], v[1:], color=col, lw=1.3, ls='--' if 'gpt2' in name else '-', label=f'{lab}: {v[-1]:.4f}')
        ax[k].set_xlabel('training step (batch 32 x 128)')
        ax[k].set_ylabel('validation bpc')
        ax[k].legend(loc='upper right')
    ax[0].set_ylim(2.05, 2.9)
    ax[1].set_ylim(1.7, 2.6)
    ax[0].set_title('a  Tiny Shakespeare (CPU, seed 0)')
    ax[1].set_title('b  Python code (CPU, seed 0)')
    fig.tight_layout()
    fig.savefig(HERE / 'fig_curves.pdf')
    plt.close(fig)

    # Fig: main bars
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.6))
    for k, ds in enumerate(('shakespeare', 'pycode')):
        sh = ds[:2]
        bars = [('TF 0.1\nGPU, n=4', num[f'{ds}_mean'], num[f'{ds}_std'], C['tf']),
                ('TF 0.1\nCPU, n=1', cpu[f'tf_{sh}']['val_bpc'], 0, 'white'),
                ('LSTM\nCPU, n=1', cpu[f'lstm_{sh}']['val_bpc'], 0, C['lstm']),
                ('GPT-2-style\nCPU, n=1', cpu[f'gpt2_{sh}']['val_bpc'], 0, HAIR)]
        for i, (lab, m, sd, col) in enumerate(bars):
            ax[k].bar(i, m, color=col, edgecolor=C['tf'] if col == 'white' else 'none', lw=0.7,
                      hatch='////' if col == 'white' else None, yerr=sd if sd else None,
                      error_kw=dict(ecolor=MUTED, elinewidth=0.7, capsize=1.8), width=0.68)
            ax[k].text(i, m + 0.004 + sd, f'{m:.4f}', ha='center', va='bottom', fontsize=6.2, color=INK)
        ax[k].set_xticks(range(len(bars)))
        ax[k].set_xticklabels([b[0] for b in bars], fontsize=6.5)
        ax[k].grid(axis='x', visible=False)
        lo, hi = min(b[1] for b in bars), max(b[1] for b in bars)
        ax[k].set_ylim(lo - 0.06, hi + 0.04)
        ax[k].set_ylabel('validation bpc (lower is better)')
        ax[k].set_title('a  Tiny Shakespeare' if k == 0 else 'b  Python code')
    fig.tight_layout()
    fig.savefig(HERE / 'fig_main_bars.pdf')
    plt.close(fig)

    # Fig: per-seed results and per-seed throughput (GPU)
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.2))
    mk = ['o', 's', '^', 'D']
    for k, ds in enumerate(('shakespeare', 'pycode')):
        for s, r in enumerate(base[ds]):
            ax[k].scatter(s, r['bpc'], marker=mk[s], s=22, color=C['tf'] if k == 0 else C['py'], edgecolor=INK, lw=0.3, zorder=3)
            ax[k].text(s, r['bpc'] + (0.0009 if k == 0 else 0.0012), f"{r['bpc']:.4f}", ha='center', fontsize=6)
        ax[k].axhline(num[f'{ds}_mean'], color=INK, lw=0.8, ls='--')
        ax[k].set_xticks(range(4))
        ax[k].set_xlabel('seed')
        ax[k].set_xlim(-0.6, 3.6)
        ax[k].set_ylabel('validation bpc')
    ax[0].set_ylim(2.128, 2.148)
    ax[1].set_ylim(1.784, 1.817)
    ax[0].set_title('a  Shakespeare')
    ax[1].set_title('b  Python code')
    w = 0.38
    for k, ds in enumerate(('shakespeare', 'pycode')):
        ax[2].bar(np.arange(4) + (k - 0.5) * w, [r['train_tok_s'] / 1e3 for r in base[ds]], width=w,
                  color=C['tf'] if k == 0 else C['py'], label='Shakespeare' if k == 0 else 'Python code')
    ax[2].set_xticks(range(4))
    ax[2].set_xlabel('seed')
    ax[2].set_ylabel('train tokens/s (thousands)')
    ax[2].set_title('c  throughput, T4')
    ax[2].set_ylim(0, 360)
    ax[2].legend(fontsize=6.3, loc='upper center', ncol=2)
    fig.tight_layout()
    fig.savefig(HERE / 'fig_seeds.pdf')
    plt.close(fig)

    # Fig: MQAR accuracy curves (Zoology protocol, 2-layer variant)
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.3))
    style = {'base': (C['tf'], '-', 2.0), 'shift': (MUTED, '--', 1.0), 'k_shift': (INK, ':', 1.2)}
    for d in num['mqar2_curves']:
        arm = d['name'].split('_lr')[0].split('_m02')[0]
        opt = 'Muon 0.02 + AdamW 3e-3' if d['muon'] else f"AdamW {d['lr']:.2e}"
        col, ls, lw = style[arm]
        c = np.array(d['curve'])
        a = ax[0] if d['L'] == 512 else ax[1]
        a.plot(np.r_[0, c[:, 0]], np.r_[0, c[:, 1]], color=col, ls=ls, lw=lw, zorder=5 if arm == 'base' else 3,
               marker='o' if arm == 'base' else None, ms=3,
               label=f"{'TF 0.1' if arm == 'base' else 'ablation: ' + arm}, {opt}")
    for a, t in zip(ax, ('a  L = 512, 128 pairs', 'b  L = 1024, 192 pairs')):
        a.set_xlabel('training step (batch 16)')
        a.set_ylabel('query accuracy')
        a.set_title(t)
        a.set_ylim(-0.03, 1.05)
        a.legend(fontsize=6.0, loc='lower right')
    fig.tight_layout()
    fig.savefig(HERE / 'fig_mqar.pdf')
    plt.close(fig)

    # Fig: ablation deltas
    rows = num['ablations']
    fig, ax = plt.subplots(figsize=(W, 2.5))
    y = np.arange(len(rows))[::-1]
    ax.barh(y + 0.18, [r['shakespeare']['delta'] for r in rows], height=0.34, color=C['tf'], label='Tiny Shakespeare')
    ax.barh(y - 0.18, [r['pycode']['delta'] for r in rows], height=0.34, color=C['py'], label='Python code')
    ax.axvline(0, color=INK, lw=0.6)
    ax.grid(axis='y', visible=False)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r['label']}  [{r['session'].split(' ')[0]}]" for r in rows])
    ax.set_xlabel('$\\Delta$ validation bpc vs. the same-set reference (positive = change hurts)')
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout()
    fig.savefig(HERE / 'fig_ablation.pdf')
    plt.close(fig)

    # Fig: gradient-norm trajectories, all seeds
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.1))
    for k, ds in enumerate(('shakespeare', 'pycode')):
        for s, g in enumerate(num['gnorm_curves'][ds]):
            g = np.array(g)
            ax[k].plot(g[:, 0], g[:, 1], marker=mk[s], ms=3, lw=0.9, color=[C['tf'], '#4c9bef', C['lstm'], INK][s], label=f'seed {s}')
        ax[k].set_xlabel('training step')
        ax[k].set_ylabel('gradient norm (pre-clip)')
        ax[k].set_title('a  Shakespeare' if k == 0 else 'b  Python code')
    ax[0].legend(ncol=2, fontsize=6.5)
    fig.tight_layout()
    fig.savefig(HERE / 'fig_gnorm.pdf')
    plt.close(fig)

    # Fig: baseline lr sweep
    fig, ax = plt.subplots(figsize=(3.3, 2.2))
    for tag, col in (('1e-3', HAIR), ('3e-3', C['lstm']), ('1e-2', INK)):
        s, v = curve(f'gpt2_lr{tag}_shakespeare')
        ax.plot(s[1:], v[1:], color=col, lw=1.2, label=f'lr {tag}: {v[-1]:.4f}')
    ax.set_ylim(2.2, 3.0)
    ax.set_xlabel('training step')
    ax.set_ylabel('validation bpc')
    ax.legend()
    fig.tight_layout()
    fig.savefig(HERE / 'fig_lr_sweep.pdf')
    plt.close(fig)


if __name__ == '__main__':
    main()
