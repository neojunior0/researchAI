"""Figures for the Spacemodel report (versions 0.1 to 0.5).

Reads only numbers.json in this folder and writes fig_*.pdf next to it.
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
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter  # noqa: E402

HERE = Path(__file__).resolve().parent
FONTS = HERE.parent / 'fonts'
family = 'sans-serif'
for f in ('Inter-Regular.ttf', 'Inter-SemiBold.ttf', 'Inter-Medium.ttf'):
    if (FONTS / f).exists():
        font_manager.fontManager.addfont(str(FONTS / f))
        family = 'Inter'

INK, MUTED, HAIR = '#1d1d1f', '#6e6e73', '#d2d2d7'
ACCENT = '#0071e3'
BLUES = ['#0071e3', '#4c9bef', '#9cc6f6']          # Spacemodel (newest = strongest)
GREYS = {'Transformer': '#1d1d1f', 'LSTM': '#8e8e93', 'TF 0.1': '#1d1d1f', 'GPT-2-style': '#8e8e93'}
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

ST = {'Transformer': dict(color=GREYS['Transformer'], marker='s'),
      'LSTM': dict(color=GREYS['LSTM'], marker='^'),
      'Spacemodel 0.1 (language core)': dict(color=BLUES[2], marker='o'),
      'Spacemodel 0.2': dict(color=BLUES[0], marker='D', ls='none'),
      'Spacemodel 0.2 (4 layers)': dict(color=BLUES[2], marker='o', ls='--'),
      'Spacemodel 0.3': dict(color=BLUES[1], marker='o'),
      'Spacemodel 0.4': dict(color=BLUES[0], marker='o', lw=2.0)}
SHORT = {'Spacemodel 0.1 (language core)': '0.1 core', 'Spacemodel 0.2': '0.2', 'Spacemodel 0.2 (4 layers)': '0.2 (4 layers)',
         'Spacemodel 0.3': '0.3', 'Spacemodel 0.4': '0.4'}


def sty(name):
    d = {'lw': 1.3, 'ms': 3.6}
    d.update(ST[name])
    return d


def lab(name):
    return 'Spacemodel ' + SHORT[name] if name in SHORT else name


def size_axis(a, ticks=(1e4, 5e4, 2e5, 1e6), labels=('10k', '50k', '200k', '1M')):
    a.set_xscale('log')
    a.xaxis.set_major_locator(FixedLocator(list(ticks)))
    a.xaxis.set_major_formatter(FixedFormatter(list(labels)))
    a.xaxis.set_minor_formatter(NullFormatter())
    a.set_xlabel('parameters')


def save(fig, name):
    fig.tight_layout()
    fig.savefig(HERE / name)
    plt.close(fig)


def early(N):
    # 0.1: synthetic tasks, trained parameters (log) with accuracy labels
    T = N['sm01_synthetic']['tasks']
    fig, ax = plt.subplots(figsize=(W, 2.3))
    y = np.arange(len(T))[::-1]
    ax.barh(y + 0.18, [t['tf_params'] for t in T], height=0.34, color=GREYS['LSTM'], label='Transformer (configuration compared)')
    ax.barh(y - 0.18, [t['sm_params'] for t in T], height=0.34, color=ACCENT, label='Spacemodel 0.1')
    for yi, t in zip(y, T):
        ax.text(t['tf_params'] * 1.15, yi + 0.18, f"{t['tf_params']:,} params, {t['tf_acc']:g}%", va='center', fontsize=6.3, color=MUTED)
        ax.text(t['sm_params'] * 1.15, yi - 0.18, f"{t['sm_params']:,} params, {t['sm_acc']:g}%", va='center', fontsize=6.3, color=INK)
    ax.set_xscale('log')
    ax.set_xlim(10, 3e7)
    ax.set_yticks(y)
    ax.set_yticklabels([t['task'] for t in T])
    ax.grid(axis='y', visible=False)
    ax.set_xlabel('trained parameters (log scale); label: parameters and accuracy')
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2)
    save(fig, 'fig_sm01_synthetic.pdf')

    # 0.2: size curves (CPU, 8.19M tokens)
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.35))
    for k, (ds, title) in enumerate((('shakespeare', 'a  Tiny Shakespeare'), ('pycode', 'b  Python code'))):
        for name, pts in N['sm02_size'][ds].items():
            ax[k].plot([p[0] for p in pts], [p[1] for p in pts], label=lab(name), **sty(name))
        size_axis(ax[k])
        ax[k].set_ylabel('validation bpc')
        ax[k].set_title(title)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=len(l), loc='upper center', bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(HERE / 'fig_sm02_size.pdf')
    plt.close(fig)

    # 0.2: test-time rounds on language (0.1 language core, 200k, Shakespeare)
    R = N['sm02_rounds']
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.1))
    for key, lb, col in (('trained_T1_to_3', 'trained with 1-3 rounds', BLUES[0]), ('trained_T1', 'trained with 1 round', BLUES[2])):
        ax[0].plot(R[key]['T'], R[key]['bpc'], marker='o', ms=3.2, color=col, label=lb, lw=1.3)
    r = R['trained_T1_to_3']
    ax[1].plot(r['T'], np.array(r['mac_tok']) / 1e6, marker='o', ms=3.2, color=BLUES[0], lw=1.3)
    for a in ax:
        a.set_xscale('log', base=2)
        a.set_xticks([1, 2, 4, 8, 16])
        a.set_xticklabels(['1', '2', '4', '8', '16'])
        a.xaxis.set_minor_formatter(NullFormatter())
        a.set_xlabel('thinking rounds T at evaluation')
    ax[0].set_ylim(2.44, 2.47)
    ax[0].set_ylabel('validation bpc')
    ax[0].set_title('a  quality')
    ax[0].legend()
    ax[1].set_ylabel('MAC per token (millions)')
    ax[1].set_title('b  compute')
    save(fig, 'fig_sm02_rounds.pdf')

    # 0.3: size curves against tuned baselines (T4)
    V = N['sm03_size']
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.35))
    for k, (ds, title) in enumerate((('shakespeare', 'a  Tiny Shakespeare'), ('pycode', 'b  Python code'))):
        for name, ys in V[ds].items():
            xs = [s for s, yv in zip(V['sizes'], ys) if yv is not None]
            ax[k].plot(xs, [yv for yv in ys if yv is not None], label=lab(name), **sty(name))
        size_axis(ax[k], (5e4, 2e5, 1e6), ('50k', '200k', '1M'))
        ax[k].set_ylabel('validation bpc')
        ax[k].set_title(title)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=len(l), loc='upper center', bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(HERE / 'fig_sm03_size.pdf')
    plt.close(fig)

    # 0.4: size curves, enwik8 and equal compute
    V = N['sm04_size']
    fig, ax = plt.subplots(2, 2, figsize=(W, 4.4))
    for k, (ds, title) in enumerate((('shakespeare', 'a  Tiny Shakespeare'), ('pycode', 'b  Python code'))):
        for name, ys in V[ds].items():
            ax[0][k].plot(V['sizes'], ys, label=lab(name), **sty(name))
        size_axis(ax[0][k], (5e4, 2e5, 1e6), ('50k', '200k', '1M'))
        ax[0][k].set_title(title)
    E = V['enwik8_params']
    for name in ('Transformer', 'LSTM', 'Spacemodel 0.3', 'Spacemodel 0.4'):
        ax[1][0].plot(E['sizes'], E[name], label=lab(name), **sty(name))
    size_axis(ax[1][0], (2e5, 5e5, 1e6), ('200k', '500k', '1M'))
    ax[1][0].set_title('c  enwik8 (10 MB), equal parameters')
    M = V['enwik8_mac']
    for name in ('Transformer', 'LSTM', 'Spacemodel 0.3', 'Spacemodel 0.4'):
        ax[1][1].plot(M[name][0], M[name][1], label=lab(name), **sty(name))
    ax[1][1].set_xscale('log')
    ax[1][1].xaxis.set_major_locator(FixedLocator([0.2, 0.5, 1, 2, 3]))
    ax[1][1].xaxis.set_major_formatter(FixedFormatter(['0.2', '0.5', '1', '2', '3']))
    ax[1][1].xaxis.set_minor_formatter(NullFormatter())
    ax[1][1].set_xlabel('MAC per token (millions, analytic)')
    ax[1][1].set_title('d  enwik8 (10 MB), equal compute')
    ax[1][1].annotate('Spacemodel 0.4, 329k params: 2.096\nLSTM, 995k params: 2.136', (0.922, 2.0955), (0.75, 2.37),
                      arrowprops=dict(arrowstyle='->', lw=0.7, color=MUTED), fontsize=6.4, color=INK)
    for a in ax.flat:
        a.set_ylabel('validation bpc')
    h, l = ax[0][0].get_legend_handles_labels()
    fig.legend(h, l, ncol=len(l), loc='upper center', bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(HERE / 'fig_sm04_size.pdf')
    plt.close(fig)


def v05(N, TF):
    sess, cpu, cur = N['kaggle_sessions'], N['cpu'], N['curves']
    loo, labn, en = N['A_leave_one_out'], N['lab_notebook_only'], N['enwik8_scale_check']

    def curve(name):
        c = cur[name]
        return np.array(c['step']), np.array(c['val_bpc']), np.array(c['train_seconds'])

    # CPU learning curves on Shakespeare (identical hardware / precision / seed)
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.3))
    for name, lb, col, ls in (('spacemodel-0.5_shakespeare', 'Spacemodel 0.5 (198,212)', ACCENT, '-'),
                              ('lstm_shakespeare', 'LSTM (200,765)', GREYS['LSTM'], '-'),
                              ('gpt2_lr1e-2_shakespeare', 'GPT-2-style (197,036)', INK, '--')):
        s, v, t = curve(name)
        ax[0].plot(s[1:], v[1:], color=col, lw=1.3, ls=ls, label=lb)
        ax[1].plot(t[1:] / 60, v[1:], color=col, lw=1.3, ls=ls, label=lb)
    for a in ax:
        a.set_ylim(2.05, 2.9)
        a.set_ylabel('validation bpc')
    ax[0].set_xlabel('training step (batch 32 x 128)')
    ax[1].set_xlabel('training time, minutes (contended CPU thread)')
    ax[0].set_title('a  per step')
    ax[1].set_title('b  per wall-clock minute')
    ax[0].legend(loc='upper right')
    save(fig, 'fig_sm05_curves.pdf')

    # main bar chart, both data sets, with TF 0.1 as the like-for-like baseline
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.75), gridspec_kw={'width_ratios': [7, 6]})
    for k, ds in enumerate(('shakespeare', 'pycode')):
        bars = [(f'set {t}\nn=4', sess[t][ds + '_mean'], sess[t][ds + '_std'], col)
                for t, col in (('A', BLUES[0]), ('B', BLUES[1]), ('C', BLUES[2]))]
        if ds == 'shakespeare':
            bars.append(('CPU\nretrain', cpu['spacemodel']['val_bpc'], 0, 'white'))
        bars.append(('TF 0.1\nn=4', TF[ds + '_mean'], TF[ds + '_std'], INK))
        bars += [('LSTM\nn=1', cpu['lstm_' + ds[:2]]['val_bpc'], 0, GREYS['LSTM']),
                 ('GPT-2\nstyle', cpu['gpt2_' + ds[:2]]['val_bpc'], 0, HAIR)]
        for i, (lb, m, sd, col) in enumerate(bars):
            ax[k].bar(i, m, color=col, edgecolor=ACCENT if col == 'white' else 'none', lw=0.7,
                      hatch='////' if col == 'white' else None, yerr=sd if sd else None,
                      error_kw=dict(ecolor=MUTED, elinewidth=0.7, capsize=1.8), width=0.68)
            ax[k].text(i, m + 0.004 + sd, f'{m:.4f}', ha='center', va='bottom', fontsize=5.6, color=INK)
        ax[k].set_xticks(np.arange(len(bars)))
        ax[k].set_xticklabels([b[0] for b in bars], fontsize=6.0)
        ax[k].grid(axis='x', visible=False)
        lo, hi = min(b[1] for b in bars), max(b[1] for b in bars)
        ax[k].set_ylim(lo - 0.06, hi + 0.04)
        ax[k].set_ylabel('validation bpc (lower is better)')
        ax[k].set_title('a  Tiny Shakespeare' if k == 0 else 'b  Python code')
    fig.text(0.01, 0.005, 'Blue: Spacemodel 0.5 run sets A, B, C and the CPU retrain (hatched). Black: TF 0.1. Grey: reference baselines.',
             fontsize=5.8, color=MUTED)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(HERE / 'fig_sm05_main_bars.pdf')
    plt.close(fig)

    # per-seed spread across the three run sets of the same architecture
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.2))
    mk = {0: 'o', 1: 's', 2: '^', 3: 'D'}
    for k, ds in enumerate(('shakespeare', 'pycode')):
        for j, t in enumerate(('A', 'B', 'C')):
            vals = sess[t][ds]
            for s, v in enumerate(vals):
                ax[k].scatter(j + (s - 1.5) * 0.08, v, marker=mk[s], s=14, color=BLUES[j],
                              edgecolor=INK, lw=0.3, label=f'seed {s}' if j == 0 else None, zorder=3)
            ax[k].hlines(np.mean(vals), j - 0.25, j + 0.25, color=INK, lw=0.9, zorder=4)
        ax[k].set_xticks([0, 1, 2])
        ax[k].set_xticklabels(['set A (research)', 'set B (clean)', 'set C (clean)'])
        ax[k].set_xlim(-0.5, 2.5)
        ax[k].set_ylabel('validation bpc')
        ax[k].set_title('a  Tiny Shakespeare' if k == 0 else 'b  Python code')
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=4, fontsize=6.4, loc='upper center', bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(HERE / 'fig_sm05_seeds.pdf')
    plt.close(fig)

    # ablations of Spacemodel 0.5's own components
    D, E = labn['D'], labn['E_delta']
    rows = [('\u2212 WSD schedule', loo['no_wsd']['shakespeare_delta'], loo['no_wsd']['pycode_delta'], 'A'),
            ('\u2212 DPFP-2 keys', loo['no_dpfp']['shakespeare_delta'], loo['no_dpfp']['pycode_delta'], 'A'),
            ('\u2212 fp16 autocast', loo['no_fp16']['shakespeare_delta'], loo['no_fp16']['pycode_delta'], 'A')]
    for key, label in (('no_muon', '\u2212 Muon (AdamW only)'), ('no_tk8', '\u2212 top-k chunk read'),
                       ('no_selp', '\u2212 selective decay'), ('no_swi', 'SwiGLU \u2192 GEGLU (wider)')):
        rows.append((label, D[key][0] - D['full'][0], D[key][1] - D['full'][1], 'D'))
    rows += [('\u2212 recurrent correction', E['no_nl'][0], E['no_nl'][1], 'E'),
             ('\u2212 readout knowledge term', E['no_h'][0], E['no_h'][1], 'E')]
    fig, ax = plt.subplots(figsize=(W, 2.6))
    y = np.arange(len(rows))[::-1]
    ax.axvspan(-0.02, 0.02, color=HAIR, alpha=0.45, lw=0, label='single-seed GPU noise (\u00b10.02)')
    ax.barh(y + 0.18, [r[1] for r in rows], height=0.34, color=ACCENT, label='Tiny Shakespeare')
    ax.barh(y - 0.18, [r[2] for r in rows], height=0.34, color=GREYS['LSTM'], label='Python code')
    ax.axvline(0, color=INK, lw=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels([f'{r[0]}  [set {r[3]}]' for r in rows])
    ax.grid(axis='y', visible=False)
    ax.set_xlabel('\u0394 validation bpc when removed (positive = the component helps)')
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3)
    save(fig, 'fig_sm05_ablation.pdf')

    # full-enwik8 scale check (~1M params) + throughput + compute
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.1))
    for i, (k, col) in enumerate((('spacemodel', ACCENT), ('tf', GREYS['LSTM']))):
        e = en[k]
        ax[0].bar(i, e['test_mean'], color=col, width=0.6)
        ax[0].scatter([i - 0.1, i + 0.1], e['test'], color=INK, s=8, zorder=3)
        ax[0].text(i, max(e['test']) + 0.004, f"mean {e['test_mean']:.4f}", ha='center', fontsize=6.2)
        ax[1].bar(i, np.mean(e['tok_s']) / 1e3, color=col, width=0.6)
        ax[1].text(i, np.mean(e['tok_s']) / 1e3 + 8, f"{np.mean(e['tok_s'])/1e3:.0f}k", ha='center', fontsize=6.2)
        ax[2].bar(i, e['mac_tok'] / 1e6, color=col, width=0.6)
        ax[2].text(i, e['mac_tok'] / 1e6 + 0.05, f"{e['mac_tok']/1e6:.2f}M", ha='center', fontsize=6.2)
    for a in ax:
        a.set_xticks([0, 1])
        a.set_xticklabels(['Spacemodel\n0.5', 'GPT-style\nTransformer'], fontsize=6.6)
        a.grid(axis='x', visible=False)
    ax[0].set_ylim(1.58, 1.68)
    ax[0].set_ylabel('enwik8 test bpc')
    ax[1].set_ylabel('train tokens/s (thousands)')
    ax[2].set_ylabel('MAC per token (analytic)')
    ax[0].set_title('a  quality, n=2')
    ax[1].set_title('b  throughput, T4')
    ax[2].set_title('c  compute')
    save(fig, 'fig_sm05_enwik8.pdf')

    # baseline tuning: GPT-2-style lr sweep on Shakespeare (CPU) + baseline curves on Python code
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.2))
    for tag, col in (('1e-3', HAIR), ('3e-3', GREYS['LSTM']), ('1e-2', INK)):
        s, v, _ = curve(f'gpt2_lr{tag}_shakespeare')
        ax[0].plot(s[1:], v[1:], color=col, lw=1.2, label=f'lr {tag}: final {v[-1]:.4f}')
    ax[0].set_ylim(2.2, 3.0)
    ax[0].set_xlabel('training step')
    ax[0].set_ylabel('validation bpc')
    ax[0].set_title('a  GPT-2-style lr sweep, Shakespeare')
    ax[0].legend()
    for name, lb, col, ls in (('lstm_pycode', 'LSTM (199,824)', GREYS['LSTM'], '-'), ('gpt2_lr1e-2_pycode', 'GPT-2-style (198,958)', INK, '--')):
        s, v, _ = curve(name)
        ax[1].plot(s[1:], v[1:], color=col, lw=1.2, ls=ls, label=f'{lb}: {v[-1]:.4f}')
    ax[1].set_ylim(1.85, 2.8)
    ax[1].set_xlabel('training step')
    ax[1].set_title('b  reference baselines, Python code')
    ax[1].legend()
    save(fig, 'fig_sm05_baselines.pdf')


def main():
    N = json.loads((HERE / 'numbers.json').read_text())
    early(N['early_versions'])
    v05(N['v0_5'], N['tf_0_1'])


if __name__ == '__main__':
    main()
