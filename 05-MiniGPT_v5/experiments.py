"""Experiments: baselines (R4), controlled ablations (R5), repeated seeds (R8) and the result tables (R3, R7).

    python experiments.py --list                  # show every group and its runs
    python experiments.py baselines               # train one group (finished runs are skipped)
    python experiments.py baselines tokenizer     # several groups
    python experiments.py all                     # everything (~30 runs of 20M tokens each)
    python experiments.py --report                # tables + figures from every finished run -> results/

Every run is a normal train.py run (runs/<run>/, same files as any other run). All ablations start from the
same BASE settings and change ONE thing, with the same token budget, so differences come from that one thing.
Tokenizers are compared with bits-per-character (bpc), never perplexity: a BPE token covers several characters.

results/
  runs.csv       one row per finished run (every summary.json field)
  tables.md      one markdown table per group (+ mean / std over seeds) - paste into the report
  *.png          loss curves per group, bpc vs parameters, bpc vs context, tokenizer comparison, latency
"""
import argparse
import csv
import json
import math
import os
import subprocess
import sys
from collections import defaultdict

from prepare_data import DATA_ROOT, ROOT, read_json

RUNS_ROOT = ROOT / 'runs'
RESULTS = ROOT / 'results'

# ----------------------------------------------------------------------------- the experiments

# shared by every TinyStories experiment: the 'M' model, 20M tokens (~2-3 min on an RTX 3060)
BASE = {'config': 'tinystories', 'corpus': 'tinystories', 'tokenizer': 'bpe4096',
        'model_type': 'gpt', 'n_layer': 6, 'n_head': 6, 'n_embd': 384, 'block_size': 256,
        'dropout': 0.0, 'weight_decay': 0.1, 'lr': 1e-3, 'schedule': 'cosine', 'warmup_frac': 0.03,
        'batch_size': 64, 'grad_accum': 1, 'max_tokens': 20_000_000, 'eval_every_tokens': 2_000_000,
        'eval_batches': 20, 'early_stop_patience': 0, 'final_eval_max_tokens': 1_000_000, 'sample_tokens': 150,
        'seed': 1}

# one model on both corpora (shared BPE-8192), used for the mix-ratio sweep
BASE_MIX = dict(BASE, config='combined', corpus='combined', tokenizer='bpe8192', dropout=0.1,
                mix='shakespeare=0.05,tinystories=0.95')

SIZES = {'xs': (2, 2, 128), 's': (5, 4, 256), 'm': (6, 6, 384), 'l': (8, 8, 512)}   # layers, heads, d_model

# group -> {run name: changes to the base}; the same run name in two groups is trained once
EXPERIMENTS = {
    'baselines': {                         # R4: bigram vs LSTM vs small / final Transformer, same data
        'exp_bigram': {'model_type': 'bigram', 'lr': 1e-2, 'weight_decay': 0.0},
        'exp_lstm': {'model_type': 'lstm', 'n_layer': 2, 'n_embd': 512},
        'exp_size_xs': {'n_layer': 2, 'n_head': 2, 'n_embd': 128},
        'exp_base': {},
    },
    'tokenizer': {                         # R5: char vs BPE, and BPE vocabulary size
        'exp_tok_char': {'tokenizer': 'char'},
        'exp_tok_bpe512': {'tokenizer': 'bpe512'},
        'exp_tok_bpe2048': {'tokenizer': 'bpe2048'},
        'exp_base': {},                    # bpe4096
        'exp_tok_bpe8192': {'tokenizer': 'bpe8192'},
    },
    'context': {
        'exp_ctx_64': {'block_size': 64},
        'exp_ctx_128': {'block_size': 128},
        'exp_base': {},                    # 256
        'exp_ctx_512': {'block_size': 512, 'batch_size': 32},   # same tokens per step
    },
    'size': {f'exp_size_{k}' if k != 'm' else 'exp_base': {'n_layer': l, 'n_head': h, 'n_embd': d}
             for k, (l, h, d) in SIZES.items()},
    'lr': {
        'exp_lr_3e-4': {'lr': 3e-4},
        'exp_base': {},                    # 1e-3
        'exp_lr_3e-3': {'lr': 3e-3},
        'exp_sched_linear': {'schedule': 'linear'},
        'exp_sched_constant': {'schedule': 'constant'},
    },
    'regularisation': {
        'exp_base': {},                    # dropout 0, weight decay 0.1
        'exp_reg_wd0': {'weight_decay': 0.0},
        'exp_reg_drop0.1': {'dropout': 0.1},
        'exp_reg_drop0.2': {'dropout': 0.2},
    },
    'mix': {                               # share of Shakespeare windows in the combined model
        'exp_mix_2': {'mix': 'shakespeare=0.02,tinystories=0.98'},
        'exp_mix_5': {},
        'exp_mix_10': {'mix': 'shakespeare=0.10,tinystories=0.90'},
    },
    'seeds': {                             # R8: seed 1 is the run itself, seeds 2 and 3 are repeats
        f'{run}_s{s}': dict(extra, seed=s)
        for run, extra in (('exp_base', {}), ('exp_size_xs', {'n_layer': 2, 'n_head': 2, 'n_embd': 128}),
                           ('exp_lstm', {'model_type': 'lstm', 'n_layer': 2, 'n_embd': 512}))
        for s in (2, 3)
    },
}


def settings(group, run):
    base = BASE_MIX if group == 'mix' else BASE
    return dict(base, run=run, **EXPERIMENTS[group][run])


# ----------------------------------------------------------------------------- running

def ensure_tokenizer(corpus, tokenizer):
    if not (DATA_ROOT / corpus / tokenizer / 'train.bin').exists():
        print(f'building tokenizer {corpus}/{tokenizer} ...')
        from tokenizer import build
        build(corpus, tokenizer, verbose=False)


def run_one(s):
    run_dir = RUNS_ROOT / s['run']
    if (run_dir / 'summary.json').exists():
        print(f'skip {s["run"]} (finished)')
        return
    ensure_tokenizer(s['corpus'], s['tokenizer'])
    sets = [f'{k}={v}' for k, v in s.items() if k != 'config']
    cmd = [sys.executable, str(ROOT / 'train.py'), '--config', str(ROOT / 'configs' / f'{s["config"]}.json'),
           '--set', *sets]
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f'train {s["run"]} ...', flush=True)
    with open(run_dir / 'stdout.log', 'w', encoding='utf-8') as log:
        code = subprocess.call(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                               env={**os.environ, 'PYTHONUNBUFFERED': '1'})
    if code:
        print(f'  FAILED (exit {code}) - see {run_dir / "stdout.log"}')
    else:
        r = read_json(run_dir / 'summary.json')
        print(f'  test bpc {r["test_bpc"]:.4f} | {r["params"] / 1e6:.2f}M params | {r["train_seconds"]:.0f}s')


# ----------------------------------------------------------------------------- report

COLUMNS = ['run', 'seed', 'model_type', 'tokenizer', 'vocab_size', 'n_layer', 'n_head', 'n_embd', 'block_size',
           'dropout', 'weight_decay', 'lr', 'schedule', 'mix', 'params', 'tokens_seen', 'train_seconds',
           'train_tokens_per_sec', 'peak_train_mem_MB', 'val_bpc', 'test_bpc', 'test_ppl',
           'shakespeare_test_bpc', 'tinystories_test_bpc', 'per_token_ms', 'gen_tokens_per_sec',
           'sampled_distinct_2', 'sampled_13gram_in_train']
TABLE_COLUMNS = {
    'baselines': ['model_type', 'params', 'test_bpc', 'test_ppl', 'train_seconds', 'peak_train_mem_MB',
                  'per_token_ms'],
    'tokenizer': ['tokenizer', 'vocab_size', 'params', 'test_bpc', 'test_ppl', 'train_seconds'],
    'context': ['block_size', 'test_bpc', 'train_seconds', 'peak_train_mem_MB', 'per_token_ms'],
    'size': ['n_layer', 'n_head', 'n_embd', 'block_size', 'params', 'test_bpc', 'train_seconds',
             'train_tokens_per_sec', 'peak_train_mem_MB', 'per_token_ms'],
    'lr': ['lr', 'schedule', 'test_bpc', 'val_bpc'],
    'regularisation': ['dropout', 'weight_decay', 'val_bpc', 'test_bpc'],
    'mix': ['mix', 'shakespeare_test_bpc', 'tinystories_test_bpc', 'test_bpc'],
}


def finished():
    out = {}
    for d in sorted(RUNS_ROOT.iterdir()) if RUNS_ROOT.exists() else []:
        if (d / 'summary.json').exists():
            out[d.name] = read_json(d / 'summary.json')
    return out


def fmt(v):
    if v is None or v == '':
        return '-'
    if isinstance(v, float):
        return f'{v:.4g}' if abs(v) < 1000 else f'{v:,.0f}'
    if isinstance(v, int) and v >= 100_000:
        return f'{v / 1e6:.2f}M'
    return str(v)


def md_table(rows, cols):
    lines = ['| ' + ' | '.join(['run'] + cols) + ' |', '|' + '---|' * (len(cols) + 1)]
    for r in rows:
        lines.append('| ' + ' | '.join([r['run']] + [fmt(r.get(c)) for c in cols]) + ' |')
    return '\n'.join(lines)


def mean_std(values):
    m = sum(values) / len(values)
    s = math.sqrt(sum((v - m) ** 2 for v in values) / (len(values) - 1)) if len(values) > 1 else 0.0
    return m, s


def curve(run):
    p = RUNS_ROOT / run / 'metrics.csv'
    if not p.exists():
        return [], []
    with open(p, newline='') as f:
        rows = list(csv.DictReader(f))
    return [int(r['tokens']) / 1e6 for r in rows], [float(r['val_loss']) for r in rows]


def report():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    runs = finished()
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / 'runs.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction='ignore')
        w.writeheader()
        for r in runs.values():
            w.writerow(r)

    md = ['# Experiment results', '',
          f'{len(runs)} finished runs. Budget {BASE["max_tokens"] / 1e6:.0f}M tokens per experiment run; '
          'bpc = bits per character on the test split (lower is better).', '']
    for group, cols in TABLE_COLUMNS.items():
        rows = [runs[r] for r in EXPERIMENTS[group] if r in runs]
        md += [f'## {group}', '', md_table(rows, cols) if rows else '_no finished runs yet_', '']

    # seeds: mean +- std of test bpc for every run that has repeats
    seeds = defaultdict(list)
    for name, r in runs.items():
        seeds[name.rsplit('_s', 1)[0] if name.rsplit('_s', 1)[-1].isdigit() else name].append(r['test_bpc'])
    rows = [(n, v) for n, v in seeds.items() if len(v) > 1]
    md += ['## seeds (test bpc, mean ± std)', '']
    if rows:
        md += ['| run | seeds | mean | std |', '|---|---|---|---|']
        md += [f'| {n} | {len(v)} | {mean_std(v)[0]:.4f} | {mean_std(v)[1]:.4f} |' for n, v in rows]
    else:
        md += ['_no repeated runs yet_']
    md += ['', '## main models (full budget)', '',
           md_table([r for n, r in runs.items() if not n.startswith('exp_')],
                    ['corpus', 'tokenizer', 'params', 'tokens_seen', 'test_bpc', 'test_ppl',
                     'shakespeare_test_bpc', 'tinystories_test_bpc', 'train_seconds']), '']
    (RESULTS / 'tables.md').write_text('\n'.join(md), encoding='utf-8')

    # loss curves per group
    for group in EXPERIMENTS:
        names = [r for r in EXPERIMENTS[group] if r in runs]
        if not names:
            continue
        plt.figure(figsize=(6, 4))
        for n in names:
            x, y = curve(n)
            plt.plot(x, y, label=n)
        plt.xlabel('tokens seen (M)')
        plt.ylabel('validation loss (nats / token)')
        plt.title(f'{group}: validation loss')
        plt.legend(fontsize=7)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(RESULTS / f'curves_{group}.png', dpi=130)
        plt.close()

    def scatter(group, xkey, fname, xlabel, ykey='test_bpc', logx=False):
        pts = sorted((runs[r][xkey], runs[r][ykey], r) for r in EXPERIMENTS[group]
                     if r in runs and runs[r].get(xkey) is not None and runs[r].get(ykey) is not None)
        if not pts:
            return
        plt.figure(figsize=(5, 3.5))
        plt.plot([p[0] for p in pts], [p[1] for p in pts], 'o-')
        for x, y, r in pts:
            plt.annotate(r.replace('exp_', ''), (x, y), fontsize=7, xytext=(3, 3), textcoords='offset points')
        if logx:
            plt.xscale('log')
        plt.xlabel(xlabel)
        plt.ylabel(ykey.replace('_', ' '))
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(RESULTS / fname, dpi=130)
        plt.close()

    scatter('size', 'params', 'bpc_vs_params.png', 'parameters', logx=True)
    scatter('context', 'block_size', 'bpc_vs_context.png', 'context length (tokens)', logx=True)
    scatter('tokenizer', 'vocab_size', 'bpc_vs_vocab.png', 'vocabulary size', logx=True)
    scatter('size', 'params', 'latency_vs_params.png', 'parameters', ykey='per_token_ms', logx=True)
    print(f'{len(runs)} runs -> {RESULTS}/runs.csv, tables.md, *.png')


# ----------------------------------------------------------------------------- CLI

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('groups', nargs='*', help=f'{", ".join(EXPERIMENTS)} or all')
    ap.add_argument('--list', action='store_true', help='show the groups and their runs')
    ap.add_argument('--report', action='store_true', help='collect finished runs into results/')
    ap.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE',
                    help='change the base of every run, e.g. max_tokens=2000000 (quick test)')
    args = ap.parse_args()

    for kv in args.set:
        k, v = kv.split('=', 1)
        BASE[k] = BASE_MIX[k] = type(BASE[k])(float(v)) if isinstance(BASE.get(k), (int, float)) else v
    groups = list(EXPERIMENTS) if args.groups == ['all'] else args.groups
    for g in groups:
        if g not in EXPERIMENTS:
            sys.exit(f'unknown group {g!r}; choose from {", ".join(EXPERIMENTS)} or all')
    if args.list:
        for g in groups or EXPERIMENTS:
            print(f'{g}:')
            for r in EXPERIMENTS[g]:
                done = (RUNS_ROOT / r / 'summary.json').exists()
                changes = json.dumps(EXPERIMENTS[g][r]) if EXPERIMENTS[g][r] else '(base)'
                print(f'  [{"x" if done else " "}] {r:22s} {changes}')
    seen = set()
    for g in groups if not args.list else []:
        for r in EXPERIMENTS[g]:
            if r not in seen:
                seen.add(r)
                run_one(settings(g, r))
    if args.report:
        report()
    if not (groups or args.list or args.report):
        ap.print_help()
