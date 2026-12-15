"""
Draws the paper's figures from saved test results and training logs, with the paper's
reported values next to ours (added by the BI project team). No training or testing is run here.

Usage
  python plot_figures.py all                 # every figure whose inputs exist
  python plot_figures.py fig4b fig5          # selected figures
  python plot_figures.py curves --accum ref=4 exp=4   # override accumulation per run

Figures (written to ./results/figures/):
  repro_gaps.png   Tables 2-3: gap of the main model vs the paper, SD1 sizes and benchmarks
  fig4b.png        trajectory entropy and unique-solution ratio, PGMPO vs DAN (PPO + entropy bonus)
  fig4c.png        training curves, BT vs Exp preference model
  fig5.png         ablation: PGMPO-ref, w/o BcB, w/o BR, single policy, per benchmark
  table4.png       effect of C (16/32/64/128) on benchmark gaps
  training_all.png training curves of every reduced-budget run (sanity check)
Missing result files are reported and skipped, so this can be rerun as runs finish.
"""
import argparse
import ast
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from evaluate import (SD1_SIZES, BENCH, BENCH_LABEL, PREFIX,
                      result_path, bench_reference, gap)

OUT = './results/figures'
MAIN = '10x5'                       # the authors' fully trained model (C = 128, 4000 epochs)

# ---- values reported in the paper (read from Tables 2-4 and Figs. 4-5) ----
PAPER_T2_GAP = {'10x5': 2.81, '20x5': 0.70, '15x10': 4.59, '20x10': -3.20, '30x10': -0.24, '40x10': -0.56}
PAPER_T3_GAP = {'Brandimarte': 6.40, 'Hurink_rdata': 4.36, 'Hurink_edata': 6.85, 'Hurink_vdata': 0.42}
PAPER_4B = {'PGMPO': {'entropy': 16.6, 'unique': 100.0}, 'DAN (PPO)': {'entropy': 12.9, 'unique': 91.6}}
# Fig. 5 bar labels (gap %), order: PGMPO, w/o BcB, w/o BR, BOPO
PAPER_F5 = {'Brandimarte': [6.40, 7.12, 7.04, 6.77], 'Hurink_rdata': [4.36, 4.81, 4.58, 4.66],
            'Hurink_edata': [6.85, 7.54, 7.11, 7.15], 'Hurink_vdata': [0.42, 0.48, 0.51, 0.57]}
# Table 4 (gap %), C = 16, 32, 64, 128
PAPER_T4 = {'Brandimarte': [7.11, 6.75, 6.54, 6.40], 'Hurink_rdata': [5.12, 4.97, 4.82, 4.36],
            'Hurink_edata': [7.80, 7.59, 7.20, 6.85], 'Hurink_vdata': [0.60, 0.52, 0.47, 0.42]}

ABLATION = [('ref', 'PGMPO'), ('wobcb', 'w/o BcB'), ('wobr', 'w/o BR'), ('bopo', 'Single policy\n(paper: BOPO)')]
C_RUNS = [(16, 'c16'), (32, 'c32'), (64, 'c64'), (128, 'ref')]
# gradient accumulation used for each run (epoch = update / accumulation)
ACCUM = {'ref': 4, 'wobcb': 4, 'wobr': 4, 'exp': 4, 'c64': 4, 'bopo': 4, 'c16': 2, 'c32': 2}

OURS, PAPER = '#1f77b4', '#bbbbbb'
missing = []


def model_name(run):
    return f'{MAIN}+{run}'


def try_load(path):
    if os.path.exists(path):
        return np.load(path)
    missing.append(path)
    return None


def bench_gap(model, bench):
    r = try_load(result_path('BenchData', bench, model))
    return None if r is None else gap(r[:, 0], bench_reference(bench))


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=150)
    plt.close(fig)
    print(f'saved {OUT}/{name}')


def paired_bars(ax, labels, ours, paper, ylabel):
    x = np.arange(len(labels))
    w = 0.38
    o = [np.nan if v is None else v for v in ours]
    b1 = ax.bar(x - w / 2, o, w, color=OURS, label='Ours')
    b2 = ax.bar(x + w / 2, paper, w, color=PAPER, label='Paper')
    for bars in (b1, b2):
        for b in bars:
            if not np.isnan(b.get_height()):
                ax.annotate(f'{b.get_height():.2f}', (b.get_x() + b.get_width() / 2, b.get_height()),
                            ha='center', va='bottom' if b.get_height() >= 0 else 'top', fontsize=7)
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel(ylabel)
    ax.axhline(0, color='black', linewidth=0.6)
    ax.margins(y=0.18)


def repro_gaps(args):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={'width_ratios': [6, 4]})
    ours = []
    for size in SD1_SIZES:
        r = try_load(result_path('SD1', size, MAIN))
        ref = try_load(f'./baselines/or_solution/SD1/solution_{size}.npy')
        ours.append(None if r is None or ref is None else gap(r[:, 0], ref[:, 0]))
    paired_bars(axes[0], SD1_SIZES, ours, [PAPER_T2_GAP[s] for s in SD1_SIZES], 'Gap to OR-Tools (%)')
    axes[0].set_title('Table 2: SD1 synthetic datasets')
    axes[0].legend(loc='upper left', ncol=2, fontsize=8)
    paired_bars(axes[1], [BENCH_LABEL[b] for b in BENCH], [bench_gap(MAIN, b) for b in BENCH],
                [PAPER_T3_GAP[b] for b in BENCH], 'Gap to best-known (%)')
    axes[1].set_title('Table 3: benchmarks')
    save(fig, 'repro_gaps.png')


def fig4b(args):
    files = {'DAN (PPO)': 'DAN_10x5', 'PGMPO': MAIN}
    ent, uni = [], []
    for label, m in files.items():
        d = try_load(f'./test_results/SD1/10x5/Diversity_{PREFIX}+{m}_10x5.npy')
        ent.append(None if d is None else d[:, 0].mean())
        uni.append(None if d is None else 100 * d[:, 1].mean())
    labels = list(files)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    paired_bars(axes[0], labels, ent, [PAPER_4B[l]['entropy'] for l in labels], 'Trajectory entropy')
    axes[0].set_title('Trajectory entropy')
    axes[0].legend(loc='upper left', ncol=2, fontsize=8)
    paired_bars(axes[1], labels, uni, [PAPER_4B[l]['unique'] for l in labels], 'Unique solutions (%)')
    axes[1].set_title('Solution diversity')
    axes[1].set_ylim(80, 104)
    fig.suptitle('Fig. 4b: exploration on SD1 10x5 (100 samples per instance)', fontsize=10)
    save(fig, 'fig4b.png')


def load_curve(run, smooth):
    path = f'./train_log/SD1/reward_{model_name(run)}.txt'
    if not os.path.exists(path):
        missing.append(path)
        return None
    with open(path) as f:
        log = np.array(ast.literal_eval(f.read()), dtype=float)
    epoch = (log[:, 0] + 1) / ACCUM[run]
    w = max(1, min(smooth, len(log)))
    ms = np.convolve(log[:, 1], np.ones(w) / w, mode='valid')
    return epoch[w - 1:], ms


def plot_curves(runs, title, name, smooth):
    fig, ax = plt.subplots(figsize=(6, 4))
    drawn = False
    for run, label in runs:
        c = load_curve(run, smooth)
        if c is not None:
            ax.plot(*c, label=label)
            drawn = True
    if not drawn:
        plt.close(fig)
        return
    ax.set_xlabel('Epochs')
    ax.set_ylabel(f'Best makespan on training batch\n(moving average, {smooth} updates)')
    ax.set_title(title, fontsize=10)
    ax.legend()
    save(fig, name)


def fig4c(args):
    plot_curves([('ref', 'BT (paper default)'), ('exp', 'Exp')],
                'Fig. 4c: training curves, preference model', 'fig4c.png', args.smooth)


def training_all(args):
    plot_curves([(r, r) for r in ACCUM], 'All reduced-budget training runs', 'training_all.png', args.smooth)


def fig5(args):
    fig, axes = plt.subplots(1, 4, figsize=(15, 4))
    for ax, b in zip(axes, BENCH):
        ours = [bench_gap(model_name(run), b) for run, _ in ABLATION]
        paired_bars(ax, [l for _, l in ABLATION], ours, PAPER_F5[b], 'Gap (%)')
        ax.set_title(BENCH_LABEL[b])
    axes[0].legend(loc='upper left', ncol=2, fontsize=8)
    fig.suptitle('Fig. 5: ablation (ours: reduced training budget; paper: 4000 epochs)', fontsize=10)
    save(fig, 'fig5.png')


def table4(args):
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    cs = [c for c, _ in C_RUNS]
    for ax, b in zip(axes, BENCH):
        ours = [bench_gap(model_name(run), b) for _, run in C_RUNS]
        ax.plot(cs, [np.nan if v is None else v for v in ours], 'o-', color=OURS, label='Ours')
        ax.plot(cs, PAPER_T4[b], 's--', color='gray', label='Paper')
        ax.set_xscale('log', base=2)
        ax.set_xticks(cs, [str(c) for c in cs])
        ax.set_xlabel('C (number of policies)')
        ax.set_ylabel('Gap (%)')
        ax.set_title(BENCH_LABEL[b])
    axes[0].legend(loc='best', fontsize=8)
    fig.suptitle('Table 4: effect of C', fontsize=10)
    save(fig, 'table4.png')


FIGS = {'repro': repro_gaps, 'fig4b': fig4b, 'fig4c': fig4c, 'fig5': fig5, 'table4': table4,
        'training': training_all}

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('figs', nargs='+', choices=list(FIGS) + ['all'])
    ap.add_argument('--smooth', type=int, default=50, help='moving-average window (updates) for curves')
    ap.add_argument('--accum', nargs='*', default=[], help='override accumulation, e.g. ref=4 c16=2')
    a = ap.parse_args()
    for spec in a.accum:
        k, v = spec.split('=')
        ACCUM[k] = int(v)
    for f in (list(FIGS) if 'all' in a.figs else a.figs):
        FIGS[f](a)
    if missing:
        print('\nskipped (not produced yet):')
        for p in sorted(set(missing)):
            print('  ' + p)
