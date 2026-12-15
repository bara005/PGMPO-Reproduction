"""
Builds the paper's tables and figures from saved test results (added by the BI project team).

Reference values reused from published sources, not recomputed (as in the paper):
  baselines/or_solution/SD1/*        OR-Tools CP-SAT results (1800 s), from the DAN repo (wrqccc/fjsp-drl)
  data/BenchData/BenchDataSolution.csv  best-known solutions ('ub' column) used by Wang et al. (2023)
  baselines/DAN_results/*            DAN per-instance sampling results, from the DAN repo (the paper's DAN* column)

Usage examples
  python evaluate.py table2 --model 10x5                       # Table 2 (+ Wilcoxon vs DAN)
  python evaluate.py bench  --models 10x5                      # Table 3
  python evaluate.py bench  --models 10x5+c16 10x5+c32 10x5+c64 10x5+ref   # Table 4
  python evaluate.py bench  --models 10x5+ref 10x5+wobcb 10x5+wobr 10x5+bopo  # Fig. 5
  python evaluate.py diversity --models 10x5 DAN_10x5          # Fig. 4b
  python evaluate.py tardiness --models 10x5+tard [10x5+tard_ppo]   # Fig. 4a
  python evaluate.py curves --logs 10x5+ref:2 10x5+exp:2       # Fig. 4c  (name:accumulation_step)
Everything is printed as markdown and also written to ./results/.
"""
import argparse
import ast
import os
import re
import numpy as np
import pandas as pd

SD1_SIZES = ['10x5', '20x5', '15x10', '20x10', '30x10', '40x10']
BENCH = ['Brandimarte', 'Hurink_rdata', 'Hurink_edata', 'Hurink_vdata']
BENCH_LABEL = {'Brandimarte': 'MK', 'Hurink_rdata': 'rdata', 'Hurink_edata': 'edata', 'Hurink_vdata': 'vdata'}
# DAN models used for each SD1 test size in the DAN paper / PGMPO Table 2
DAN_MODEL_FOR = {'10x5': '10x5', '20x5': '20x5', '15x10': '15x10', '20x10': '20x10',
                 '30x10': '10x5', '40x10': '10x5'}
PREFIX = 'DANIELS'
OUT = './results'


def result_path(source, data, model, tag=''):
    return f'./test_results/{source}/{data}/Result_{PREFIX}+{model}_{data}{tag}.npy'


def load(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f'missing result file: {path}  (run test_trained_model.py first)')
    return np.load(path)


def sorted_files(directory):
    # same ordering as data_utils.load_data_from_files
    files = os.listdir(directory)
    files.sort(key=lambda s: int(re.findall(r"\d+", s)[0]))
    files.sort(key=lambda s: int(re.findall(r"\d+", s)[-1]))
    return files


def bench_reference(bench):
    csv = pd.read_csv('./data/BenchData/BenchDataSolution.csv', encoding='utf-8-sig')
    ub = dict(zip(csv['filename'], csv['ub']))
    files = sorted_files(f'./data/BenchData/{bench}')
    return np.array([ub[os.path.splitext(f)[0]] for f in files], dtype=float)


def gap(ms, ref):
    # per-instance gap, then averaged (as in the DAN / PGMPO evaluation code)
    return float(np.mean((ms / ref - 1) * 100))


def emit(name, text):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), 'w') as f:
        f.write(text + '\n')
    print(text)
    print(f'\n(saved to {OUT}/{name})')


def table2(args):
    from scipy.stats import wilcoxon
    rows = []
    for size in SD1_SIZES:
        orr = load(f'./baselines/or_solution/SD1/solution_{size}.npy')
        ref = orr[:, 0]
        dan = load(f'./baselines/DAN_results/SD1/Result_{PREFIX}+{DAN_MODEL_FOR[size]}_{size}.npy')
        ours = load(result_path('SD1', size, args.model))
        # one-sided Wilcoxon signed-rank test: is PGMPO's makespan lower than DAN's?
        p = wilcoxon(ours[:, 0], dan[:, 0], alternative='less').pvalue
        rows.append({'Size': size,
                     'DAN MS': dan[:, 0].mean(), 'DAN Gap %': gap(dan[:, 0], ref),
                     'PGMPO MS': ours[:, 0].mean(), 'PGMPO Gap %': gap(ours[:, 0], ref),
                     'PGMPO Time s': ours[:, 1].mean(),
                     'OR-Tools MS': ref.mean(), 'OR-Tools opt. %': 100 * np.mean(orr[:, 1] < 1800),
                     'Wilcoxon p (PGMPO<DAN)': p})
    df = pd.DataFrame(rows)
    emit(f'table2_{args.model}.md', '## Table 2: SD1 synthetic datasets (reference: OR-Tools)\n\n'
         + df.to_markdown(index=False, floatfmt='.4g'))


def bench(args):
    rows = []
    for b in BENCH:
        ref = bench_reference(b)
        row = {'Data': BENCH_LABEL[b]}
        dan = load(f'./baselines/DAN_results/BenchData/Result_{PREFIX}+10x5_{b}.npy')
        row['DAN MS'], row['DAN Gap %'] = dan[:, 0].mean(), gap(dan[:, 0], ref)
        for m in args.models:
            r = load(result_path('BenchData', b, m))
            row[f'{m} MS'], row[f'{m} Gap %'] = r[:, 0].mean(), gap(r[:, 0], ref)
        rows.append(row)
    df = pd.DataFrame(rows)
    emit(f'bench_{"_".join(args.models)}.md', '## Benchmarks (reference: best-known solutions)\n\n'
         + df.to_markdown(index=False, floatfmt='.4g'))


def diversity(args):
    rows = []
    for m in args.models:
        d = load(f'./test_results/SD1/10x5/Diversity_{PREFIX}+{m}_10x5.npy')
        rows.append({'Model': m, 'Trajectory entropy': d[:, 0].mean(), 'Unique solutions %': 100 * d[:, 1].mean()})
    emit('fig4b_diversity.md', '## Fig. 4b: exploration on SD1 10x5 (100 samples per instance)\n\n'
         + pd.DataFrame(rows).to_markdown(index=False, floatfmt='.4g'))


def tardiness(args):
    rows = []
    for size in SD1_SIZES:
        row = {'Size': size}
        for m in args.models:
            path = result_path('SD1', size, m, '_tardiness')
            row[f'{m} total tardiness'] = load(path)[:, 0].mean() if os.path.exists(path) else np.nan
        if len(args.models) == 2:
            a, b = (row[f'{m} total tardiness'] for m in args.models)
            row[f'improvement of {args.models[0]} over {args.models[1]} %'] = 100 * (b - a) / b
        rows.append(row)
    emit('fig4a_tardiness.md', '## Fig. 4a: total tardiness on SD1\n\n'
         + pd.DataFrame(rows).to_markdown(index=False, floatfmt='.4g'))


def curves(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    for spec in args.logs:
        name, accum = (spec.split(':') + ['2'])[:2]
        with open(f'./train_log/SD1/reward_{name}.txt') as f:
            log = np.array(ast.literal_eval(f.read()), dtype=float)
        epoch = (log[:, 0] + 1) / int(accum)
        ms = log[:, 1]
        w = max(1, args.smooth)
        smooth = np.convolve(ms, np.ones(w) / w, mode='valid')
        ax.plot(epoch[w - 1:], smooth, label=name)
    ax.set_xlabel('Epochs')
    ax.set_ylabel('Best makespan on training instances (moving avg.)')
    ax.legend()
    fig.tight_layout()
    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, 'fig4c_training_curves.png')
    fig.savefig(out, dpi=150)
    print(f'saved {out}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('table2'); p.add_argument('--model', default='10x5')
    p = sub.add_parser('bench'); p.add_argument('--models', nargs='+', default=['10x5'])
    p = sub.add_parser('diversity'); p.add_argument('--models', nargs='+', default=['10x5', 'DAN_10x5'])
    p = sub.add_parser('tardiness'); p.add_argument('--models', nargs='+', required=True)
    p = sub.add_parser('curves'); p.add_argument('--logs', nargs='+', required=True)
    p.add_argument('--smooth', type=int, default=50, help='moving-average window in updates')
    a = ap.parse_args()
    {'table2': table2, 'bench': bench, 'diversity': diversity, 'tardiness': tardiness, 'curves': curves}[a.cmd](a)
