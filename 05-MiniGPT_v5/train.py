"""Module 4 - Training engine.

    python train.py --config configs/tinystories.json                     # train a config
    python train.py --config configs/tinystories.json --set lr=3e-4 run=ts_lr3e-4   # override any field
    python train.py --config configs/tinystories.json --resume            # continue from runs/<run>/last.pt
    python train.py --config configs/combined_from_shakespeare.json       # init_from: start from another run

What it does: next-token cross-entropy, AdamW (weight decay on matrices only), warmup + cosine / linear /
constant LR, gradient clipping and accumulation, bf16 autocast, a token budget, early stopping on validation
loss, best + last checkpoints, then a full evaluation of the best checkpoint (evaluate.py).

Each run writes runs/<run>/:
  manifest.json  config, git commit, library versions, data / tokenizer hashes (reproducibility)
  metrics.csv    every eval: tokens, lr, train / val loss, perplexity
  train_log.csv  every log step: loss, lr, grad norm, ms/step, tokens/s
  best.pt        lowest validation loss       last.pt   latest state (for --resume)
  summary.json   every metric of the run      samples.md / samples.json   fixed-prompt generations
"""
import argparse
import contextlib
import json
import math
import platform
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, fields

import numpy as np
import torch

from model import ModelConfig, build_model
from prepare_data import DATA_ROOT, ROOT, read_json, sha256_file, write_json
from tokenizer import tokenizer_from_state

RUNS_ROOT = ROOT / 'runs'
CONFIG_ROOT = ROOT / 'configs'


# ----------------------------------------------------------------------------- config

@dataclass
class Config:
    run: str = 'debug'
    corpus: str = 'tinystories'
    tokenizer: str = 'bpe4096'
    # model
    model_type: str = 'gpt'           # gpt | lstm | bigram
    n_layer: int = 5
    n_head: int = 6
    n_embd: int = 384
    block_size: int = 256
    dropout: float = 0.1
    bias: bool = True
    attn_impl: str = 'sdpa'           # sdpa | manual
    # optimisation
    batch_size: int = 64
    grad_accum: int = 1
    max_tokens: int = 25_000_000      # training budget in tokens (sets the number of steps)
    lr: float = 1e-3
    min_lr_ratio: float = 0.1
    warmup_frac: float = 0.05
    schedule: str = 'cosine'          # cosine | linear | constant
    weight_decay: float = 0.1
    beta2: float = 0.95
    grad_clip: float = 1.0
    # evaluation / stopping
    eval_every_tokens: int = 1_000_000
    eval_batches: int = 20
    early_stop_patience: int = 5      # evals without improvement before stopping (0 = off)
    early_stop_min_delta: float = 1e-3
    final_eval_max_tokens: int = 2_000_000
    sample_tokens: int = 200
    # system
    seed: int = 1
    mix: str = ''                     # multi-source corpus only, e.g. 'shakespeare=0.05,tinystories=0.95'
    init_from: str = ''               # run name: start from runs/<init_from>/best.pt (continual pre-training)
    dtype: str = 'bf16'               # bf16 | fp32
    compile: bool = False
    log_every: int = 50

    @property
    def tokens_per_step(self):
        return self.batch_size * self.block_size * self.grad_accum

    @property
    def max_steps(self):
        return max(1, self.max_tokens // self.tokens_per_step)

    def model_config(self, vocab_size):
        return ModelConfig(model_type=self.model_type, vocab_size=vocab_size, block_size=self.block_size,
                           n_layer=self.n_layer, n_head=self.n_head, n_embd=self.n_embd,
                           dropout=self.dropout, bias=self.bias, attn_impl=self.attn_impl)


def make_config(values):
    """Config from a dict; string values (from --set) are cast to the field's type, unknown keys are ignored."""
    cfg = Config()
    for k, v in values.items():
        if k.startswith('_') or not hasattr(cfg, k):
            continue                                   # "_comment" in json configs / old checkpoint fields
        default = getattr(cfg, k)
        if isinstance(v, str) and not isinstance(default, str):
            if isinstance(default, bool):
                v = v.lower() in ('1', 'true', 'yes')
            elif isinstance(default, int):
                v = int(float(v))                      # allows 2e7
            else:
                v = float(v)
        setattr(cfg, k, v)
    return cfg


def load_config(path=None, overrides=()):
    values = read_json(path) if path else {}
    known = {f.name for f in fields(Config)}
    for kv in overrides:
        k, v = kv.split('=', 1)
        if k not in known:
            raise KeyError(f'unknown config key {k!r}')
        values[k] = v
    return make_config(values)


# ----------------------------------------------------------------------------- helpers

def pick_device():
    if torch.cuda.is_available():
        return 'cuda'
    if getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def autocast_ctx(device, dtype='bf16'):
    if device == 'cuda' and dtype == 'bf16' and torch.cuda.is_bf16_supported():
        return torch.autocast(device_type='cuda', dtype=torch.bfloat16)
    return contextlib.nullcontext()


def lr_at(step, cfg):
    """Linear warmup, then cosine / linear decay to lr * min_lr_ratio, or constant."""
    warmup = max(1, int(cfg.warmup_frac * cfg.max_steps))
    min_lr = cfg.lr * cfg.min_lr_ratio
    if step < warmup:
        return cfg.lr * (step + 1) / warmup
    if cfg.schedule == 'constant':
        return cfg.lr
    ratio = min(1.0, (step - warmup) / max(1, cfg.max_steps - warmup))
    if cfg.schedule == 'linear':
        return cfg.lr - ratio * (cfg.lr - min_lr)
    return min_lr + 0.5 * (1 + math.cos(math.pi * ratio)) * (cfg.lr - min_lr)


def parse_mix(mix):
    """'a=0.05,b=0.95' -> {'a': 0.05, 'b': 0.95} (normalised to sum 1)."""
    if not mix:
        return {}
    w = {k.strip(): float(v) for k, v in (part.split('=') for part in mix.split(','))}
    return {k: v / sum(w.values()) for k, v in w.items()}


def get_batch(sources, cfg, rng, device):
    """Random context windows. sources = [(memmap, weight), ...]; each window picks its source by weight."""
    T = cfg.block_size
    pick = rng.choice(len(sources), size=cfg.batch_size, p=[w for _, w in sources])
    windows = []
    for k in pick:
        data = sources[k][0]
        windows.append((data, rng.integers(0, len(data) - T - 1)))
    x = torch.from_numpy(np.stack([d[i:i + T] for d, i in windows]).astype(np.int64))
    y = torch.from_numpy(np.stack([d[i + 1:i + 1 + T] for d, i in windows]).astype(np.int64))
    if device == 'cuda':
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x.to(device), y.to(device)


def fixed_eval_batches(data, cfg):
    """The same evenly spaced windows at every eval -> a low-noise, comparable validation curve."""
    T, B = cfg.block_size, cfg.batch_size
    starts = np.linspace(0, len(data) - T - 2, cfg.eval_batches * B).astype(np.int64)
    xs = np.stack([data[i:i + T] for i in starts]).astype(np.int64)
    ys = np.stack([data[i + 1:i + 1 + T] for i in starts]).astype(np.int64)
    return [(torch.from_numpy(xs[i:i + B]), torch.from_numpy(ys[i:i + B])) for i in range(0, len(starts), B)]


@torch.no_grad()
def quick_eval(model, batches, device, ctx):
    model.eval()
    losses = []
    for x, y in batches:
        with ctx:
            _, loss = model(x.to(device), y.to(device))
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


def load_checkpoint(path, device):
    """-> (model, tokenizer, Config, raw checkpoint dict). Used by evaluate.py, experiments.py and the dashboard."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ModelConfig(**ckpt['model_config'])).to(device)
    model.load_state_dict(ckpt['model'])
    model.eval()
    return model, tokenizer_from_state(ckpt['tokenizer']), make_config(ckpt['config']), ckpt


def init_weights(model, mcfg, tok, init_from, device):
    """Continual pre-training: load another run's best weights. Tokenizer and architecture must match
    (the embedding / output head are tied to the token ids); dropout may differ. The optimiser starts fresh."""
    ck = torch.load(RUNS_ROOT / init_from / 'best.pt', map_location=device, weights_only=False)
    if ck['tokenizer'] != tok.state():
        raise ValueError(f'init_from={init_from}: tokenizer differs - encode this corpus with that run\'s '
                         f'tokenizer (python tokenizer.py --corpus <corpus> --tokenizer <name> --reuse <corpus>/<tok>)')
    diff = {k: (v, getattr(mcfg, k)) for k, v in ck['model_config'].items()
            if k != 'dropout' and getattr(mcfg, k) != v}
    if diff:
        raise ValueError(f'init_from={init_from}: architecture differs (checkpoint, this config): {diff}')
    model.load_state_dict(ck['model'])
    print(f'initialised from runs/{init_from}/best.pt (step {ck["state"].get("best_step")})')


def run_info():
    """Git commit + library versions for manifest.json."""
    def git(*args):
        try:
            return subprocess.check_output(['git', *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return None
    status = git('status', '--porcelain', '--', str(ROOT))
    return {'git': {'commit': git('rev-parse', 'HEAD'), 'dirty': None if status is None else bool(status)},
            'env': {'python': sys.version.split()[0], 'platform': platform.platform(), 'torch': torch.__version__,
                    'numpy': np.__version__, 'cuda': torch.version.cuda,
                    'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}}


# ----------------------------------------------------------------------------- training

def train(cfg, resume=False):
    from evaluate import full_evaluation
    device = pick_device()
    run_dir = RUNS_ROOT / cfg.run
    run_dir.mkdir(parents=True, exist_ok=True)

    # ---- data + tokenizer
    tok_dir = DATA_ROOT / cfg.corpus / cfg.tokenizer
    if not (tok_dir / 'train.bin').exists():
        raise FileNotFoundError(f'{tok_dir} not built - run: python tokenizer.py --corpus {cfg.corpus} '
                                f'--tokenizer {cfg.tokenizer}')
    tok = tokenizer_from_state(read_json(tok_dir / 'tokenizer.json'))

    def bin_file(name):
        return np.memmap(tok_dir / f'{name}.bin', dtype=np.uint16, mode='r')

    mix = parse_mix(cfg.mix)
    if mix:      # multi-source corpus: sample each source by weight, validate each source separately
        sources = [(bin_file(f'{n}_train'), w) for n, w in mix.items()]
        eval_sets = {n: fixed_eval_batches(bin_file(f'{n}_val'), cfg) for n in mix}
        print('mix: ' + ', '.join(f'{n} {w:.1%}' for n, w in mix.items()))
    else:
        sources = [(bin_file('train'), 1.0)]
        eval_sets = {'all': fixed_eval_batches(bin_file('val'), cfg)}

    # ---- model + optimiser
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    if device == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats()
    ctx = autocast_ctx(device, cfg.dtype)
    mcfg = cfg.model_config(tok.vocab_size)
    model = build_model(mcfg).to(device)
    optimizer = model.configure_optimizer(cfg.weight_decay, cfg.lr, (0.9, cfg.beta2), device)

    state = {'step': 0, 'best_val': float('inf'), 'best_step': -1, 'bad_evals': 0,
             'train_seconds': 0.0, 'tokens_seen': 0, 'stopped_early': False}
    if resume and (run_dir / 'last.pt').exists():
        ck = torch.load(run_dir / 'last.pt', map_location=device, weights_only=False)
        model.load_state_dict(ck['model'])
        optimizer.load_state_dict(ck['optimizer'])
        state = ck['state']
        rng.bit_generator.state = ck['rng']['batcher']
        print(f'resumed from step {state["step"]} (best val {state["best_val"]:.4f})')
    else:
        for f in ('metrics.csv', 'train_log.csv'):
            (run_dir / f).unlink(missing_ok=True)
        if cfg.init_from:
            init_weights(model, mcfg, tok, cfg.init_from, device)

    n_params = model.num_params()
    manifest = {'config': asdict(cfg), 'model_config': asdict(mcfg), 'params': n_params,
                'non_embedding_params': model.num_params(non_embedding=True), **run_info(), 'device': device,
                'command': ' '.join(sys.argv),
                'data_card_sha256': sha256_file(DATA_ROOT / cfg.corpus / 'data_card.json'),
                'tokenizer_sha256': sha256_file(tok_dir / 'tokenizer.json'),
                'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'resumed': bool(resume)}
    write_json(run_dir / 'manifest.json', manifest)
    print(f'[{cfg.run}] {cfg.model_type} {cfg.n_layer}L/{cfg.n_head}H/{cfg.n_embd}d ctx {cfg.block_size} | '
          f'{n_params / 1e6:.2f}M params | tokenizer {cfg.tokenizer} (vocab {tok.vocab_size}) | '
          f'{cfg.max_steps} steps x {cfg.tokens_per_step:,} tok | {device}')

    def save(path):
        torch.save({'model': model.state_dict(), 'config': asdict(cfg), 'model_config': asdict(mcfg),
                    'tokenizer': tok.state(), 'state': dict(state), 'optimizer': optimizer.state_dict(),
                    'rng': {'batcher': rng.bit_generator.state}}, path)

    # ---- log files
    if not (run_dir / 'metrics.csv').exists():
        (run_dir / 'metrics.csv').write_text('step,tokens,lr,train_loss,val_loss,val_ppl,elapsed_sec' +
                                             ''.join(f',val_{n}' for n in mix) + '\n')
        (run_dir / 'train_log.csv').write_text('step,tokens,lr,loss,grad_norm,ms_per_step,tokens_per_sec\n')
    metrics = (run_dir / 'metrics.csv').open('a', encoding='utf-8')
    tlog = (run_dir / 'train_log.csv').open('a', encoding='utf-8')

    # ---- loop
    run_model = torch.compile(model) if cfg.compile else model
    eval_every = max(1, cfg.eval_every_tokens // cfg.tokens_per_step)
    model.train()
    t_mark = time.time()
    speeds, running_loss = [], None
    step = state['step']
    while step <= cfg.max_steps:
        if step % eval_every == 0 or step == cfg.max_steps:
            state['train_seconds'] += time.time() - t_mark
            per = {n: quick_eval(run_model, b, device, ctx) for n, b in eval_sets.items()}
            va = float(np.mean(list(per.values())))      # several sources: plain average
            tr = running_loss if running_loss is not None else float('nan')
            print(f'  eval step {step:6d} | {state["tokens_seen"] / 1e6:7.1f}M tok | train~ {tr:.4f} | '
                  f'val {va:.4f} (ppl {math.exp(va):.2f}) | {state["train_seconds"]:.0f}s' +
                  (' | ' + ' '.join(f'{n} {v:.4f}' for n, v in per.items()) if mix else ''))
            metrics.write(f'{step},{state["tokens_seen"]},{lr_at(step, cfg):.4e},{tr:.5f},{va:.5f},'
                          f'{math.exp(va):.4f},{state["train_seconds"]:.1f}' +
                          ''.join(f',{per[n]:.5f}' for n in mix) + '\n')
            metrics.flush()
            if va < state['best_val'] - cfg.early_stop_min_delta:
                state.update(best_val=va, best_step=step, bad_evals=0)
                save(run_dir / 'best.pt')
            else:
                state['bad_evals'] += 1
            state['step'] = step
            save(run_dir / 'last.pt')
            if cfg.early_stop_patience and state['bad_evals'] >= cfg.early_stop_patience:
                print(f'  early stop: no val improvement for {state["bad_evals"]} evals')
                state['stopped_early'] = True
                break
            t_mark = time.time()
        if step == cfg.max_steps:
            break

        t0 = time.time()
        lr = lr_at(step, cfg)
        for g in optimizer.param_groups:
            g['lr'] = lr
        loss_acc = 0.0
        for _ in range(cfg.grad_accum):
            x, y = get_batch(sources, cfg, rng, device)
            with ctx:
                _, loss = run_model(x, y)
            (loss / cfg.grad_accum).backward()
            loss_acc += loss.item() / cfg.grad_accum
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if not math.isfinite(loss_acc):
            raise FloatingPointError(f'loss became {loss_acc} at step {step}')
        if device == 'cuda':
            torch.cuda.synchronize()
        dt = time.time() - t0
        state['tokens_seen'] += cfg.tokens_per_step
        running_loss = loss_acc if running_loss is None else 0.9 * running_loss + 0.1 * loss_acc
        if step > 10:
            speeds.append(cfg.tokens_per_step / dt)
        if step % cfg.log_every == 0:
            tlog.write(f'{step},{state["tokens_seen"]},{lr:.4e},{loss_acc:.5f},{float(norm):.4f},'
                       f'{dt * 1000:.1f},{cfg.tokens_per_step / dt:.0f}\n')
        step += 1
    metrics.close()
    tlog.close()
    peak_mem = torch.cuda.max_memory_allocated() / 2 ** 20 if device == 'cuda' else None

    # ---- final evaluation of the best checkpoint
    model, tok, _, ck = load_checkpoint(run_dir / 'best.pt', device)
    res = full_evaluation(model, tok, cfg, device, ctx, run_dir)
    summary = {
        'run': cfg.run, 'seed': cfg.seed, 'corpus': cfg.corpus, 'tokenizer': cfg.tokenizer,
        'vocab_size': tok.vocab_size, 'model_type': cfg.model_type, 'n_layer': cfg.n_layer, 'n_head': cfg.n_head,
        'n_embd': cfg.n_embd, 'block_size': cfg.block_size, 'dropout': cfg.dropout,
        'weight_decay': cfg.weight_decay, 'lr': cfg.lr, 'schedule': cfg.schedule, 'mix': cfg.mix,
        'batch_tokens': cfg.tokens_per_step, 'params': n_params,
        'non_embedding_params': manifest['non_embedding_params'], 'tokens_seen': state['tokens_seen'],
        'steps': state['step'], 'best_step': ck['state']['best_step'], 'stopped_early': state['stopped_early'],
        'best_quick_val_loss': state['best_val'], 'train_seconds': round(state['train_seconds'], 1),
        'train_tokens_per_sec': round(float(np.median(speeds)), 0) if speeds else None,
        'peak_train_mem_MB': round(peak_mem, 1) if peak_mem else None,
        'device': manifest['env']['gpu'] or device,
        **{k: (round(v, 5) if isinstance(v, float) else v) for k, v in res.items()},
    }
    write_json(run_dir / 'summary.json', summary)
    print(f'[{cfg.run}] done: val bpc {summary["val_bpc"]:.4f} | test bpc {summary["test_bpc"]:.4f} | '
          f'test ppl {summary["test_ppl"]:.3f} | {summary["train_seconds"]:.0f}s')
    return summary


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', default=str(CONFIG_ROOT / 'tinystories.json'))
    ap.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE', help='override config fields')
    ap.add_argument('--resume', action='store_true')
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    print(json.dumps(asdict(cfg)))
    train(cfg, resume=args.resume)
