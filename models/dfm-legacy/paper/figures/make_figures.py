"""Figures for the DFM v1.1-v2 paper. Reads only numbers.json in this folder and writes fig_*.pdf next to it.

    python make_figures.py        # needs numpy + matplotlib
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter  # noqa: E402

HERE = Path(__file__).resolve().parent
plt.rcParams.update({'font.family': 'serif', 'font.size': 8.5, 'axes.titlesize': 9, 'axes.labelsize': 8.5,
                     'legend.fontsize': 7.2, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
                     'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42,
                     'axes.grid': True, 'grid.alpha': 0.25, 'grid.linewidth': 0.5})
ST = {'Transformer': dict(color='#c0392b', marker='s'), 'LSTM': dict(color='#2e8b57', marker='^'),
      'DFM v2': dict(color='#9cbbe8', marker='o'), 'DFM v1.1': dict(color='#1f4e9a', marker='D', ls='none'),
      'DFM v1.1 (4 layers)': dict(color='#9cbbe8', marker='o', ls='--'), 'DFM v1.2': dict(color='#5b8bd6', marker='o'),
      'DFM v1.3': dict(color='#1f4e9a', marker='o', lw=2.2)}


def sty(name):
    d = {'lw': 1.3, 'ms': 4}
    d.update(ST[name])
    return d


def size_axis(a, ticks=(1e4, 5e4, 2e5, 1e6), labels=('10k', '50k', '200k', '1M')):
    a.set_xscale('log')
    a.xaxis.set_major_locator(FixedLocator(list(ticks)))
    a.xaxis.set_major_formatter(FixedFormatter(list(labels)))
    a.xaxis.set_minor_formatter(NullFormatter())
    a.set_xlabel('parameters')


def main():
    N = json.loads((HERE / 'numbers.json').read_text())

    # Fig 1: synthetic tasks, trained parameters (log) with accuracy labels
    T = N['v2_params']['tasks']
    fig, ax = plt.subplots(figsize=(6.6, 2.5))
    y = np.arange(len(T))[::-1]
    ax.barh(y + 0.18, [t['tf_params'] for t in T], height=0.34, color='#c0392b', label='Transformer (smallest tried)')
    ax.barh(y - 0.18, [t['dfm_params'] for t in T], height=0.34, color='#1f4e9a', label='DFM v2')
    for yi, t in zip(y, T):
        ax.text(t['tf_params'] * 1.15, yi + 0.18, f"{t['tf_params']:,} params, {t['tf_acc']:g}%", va='center', fontsize=6.5)
        ax.text(t['dfm_params'] * 1.15, yi - 0.18, f"{t['dfm_params']:,} params, {t['dfm_acc']:g}%", va='center', fontsize=6.5)
    ax.set_xscale('log')
    ax.set_xlim(10, 3e7)
    ax.set_yticks(y)
    ax.set_yticklabels([t['task'] for t in T])
    ax.set_xlabel('trained parameters (log scale); label: parameters and accuracy')
    ax.legend(frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout()
    fig.savefig(HERE / 'fig_v2_synthetic.pdf')
    plt.close(fig)

    # Fig 2: v1.1 size curves (CPU, 8.19M tokens)
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.5))
    for k, (ds, title) in enumerate((('shakespeare', '(a) Tiny Shakespeare'), ('pycode', '(b) Python code'))):
        for name, pts in N['v11_size'][ds].items():
            ax[k].plot([p[0] for p in pts], [p[1] for p in pts], label=name, **sty(name))
        size_axis(ax[k])
        ax[k].set_ylabel('validation bpc')
        ax[k].set_title(title)
    ax[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(HERE / 'fig_v11_size.pdf')
    plt.close(fig)

    # Fig 3: test-time rounds on language (v2, 200k, Shakespeare)
    R = N['v11_rounds']
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.2))
    for key, lab, col in (('trained_T1_to_3', 'trained with 1-3 rounds', '#1f4e9a'), ('trained_T1', 'trained with 1 round', '#9cbbe8')):
        ax[0].plot(R[key]['T'], R[key]['bpc'], marker='o', ms=3.5, color=col, label=lab)
    ax[0].set_xscale('log', base=2)
    ax[0].set_xticks([1, 2, 4, 8, 16])
    ax[0].set_xticklabels(['1', '2', '4', '8', '16'])
    ax[0].set_ylim(2.44, 2.47)
    ax[0].set_xlabel('thinking rounds T at evaluation')
    ax[0].set_ylabel('validation bpc')
    ax[0].set_title('(a) quality')
    ax[0].legend(frameon=False)
    r = R['trained_T1_to_3']
    ax[1].plot(r['T'], np.array(r['mac_tok']) / 1e6, marker='o', ms=3.5, color='#1f4e9a')
    ax[1].set_xscale('log', base=2)
    ax[1].set_xticks([1, 2, 4, 8, 16])
    ax[1].set_xticklabels(['1', '2', '4', '8', '16'])
    ax[1].set_xlabel('thinking rounds T at evaluation')
    ax[1].set_ylabel('MAC per token (millions)')
    ax[1].set_title('(b) compute')
    fig.tight_layout()
    fig.savefig(HERE / 'fig_v11_rounds.pdf')
    plt.close(fig)

    # Fig 4: v1.2 size curves against tuned rivals (T4)
    V = N['v12_size']
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.5))
    for k, (ds, title) in enumerate((('shakespeare', '(a) Tiny Shakespeare'), ('pycode', '(b) Python code'))):
        for name, ys in V[ds].items():
            xs = [s for s, yv in zip(V['sizes'], ys) if yv is not None]
            ax[k].plot(xs, [yv for yv in ys if yv is not None], label=name, **sty(name))
        size_axis(ax[k], (5e4, 2e5, 1e6), ('50k', '200k', '1M'))
        ax[k].set_ylabel('validation bpc')
        ax[k].set_title(title)
    ax[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(HERE / 'fig_v12_size.pdf')
    plt.close(fig)

    # Fig 5: v1.3 size curves, enwik8 and equal compute
    V = N['v13_size']
    fig, ax = plt.subplots(2, 2, figsize=(6.6, 4.8))
    for k, (ds, title) in enumerate((('shakespeare', '(a) Tiny Shakespeare'), ('pycode', '(b) Python code'))):
        for name, ys in V[ds].items():
            ax[0][k].plot(V['sizes'], ys, label=name, **sty(name))
        size_axis(ax[0][k], (5e4, 2e5, 1e6), ('50k', '200k', '1M'))
        ax[0][k].set_title(title)
    E = V['enwik8_params']
    for name in ('Transformer', 'LSTM', 'DFM v1.2', 'DFM v1.3'):
        ax[1][0].plot(E['sizes'], E[name], label=name, **sty(name))
    size_axis(ax[1][0], (2e5, 5e5, 1e6), ('200k', '500k', '1M'))
    ax[1][0].set_title('(c) enwik8 (10 MB), equal parameters')
    M = V['enwik8_mac']
    for name in ('Transformer', 'LSTM', 'DFM v1.2', 'DFM v1.3'):
        ax[1][1].plot(M[name][0], M[name][1], label=name, **sty(name))
    ax[1][1].set_xscale('log')
    ax[1][1].xaxis.set_major_locator(FixedLocator([0.2, 0.5, 1, 2, 3]))
    ax[1][1].xaxis.set_major_formatter(FixedFormatter(['0.2', '0.5', '1', '2', '3']))
    ax[1][1].xaxis.set_minor_formatter(NullFormatter())
    ax[1][1].set_xlabel('MAC per token (millions, analytic)')
    ax[1][1].set_title('(d) enwik8 (10 MB), equal compute')
    ax[1][1].annotate('v1.3, 329k params: 2.096\nLSTM, 995k params: 2.136', (0.922, 2.0955), (1.05, 2.33),
                      arrowprops=dict(arrowstyle='->', lw=0.8), fontsize=6.8)
    for a in ax.flat:
        a.set_ylabel('validation bpc')
    ax[0][0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(HERE / 'fig_v13_size.pdf')
    plt.close(fig)


if __name__ == '__main__':
    main()
