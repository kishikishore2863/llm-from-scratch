"""04 - GPT-2 base: adapter around the existing scripts in 04-GPT-2_base/.

Nothing in 04-GPT-2_base is modified. The two training scripts are imported by file path:
  * train.py            -> char / tiktoken GPT on Tiny Shakespeare    (out/<run>/, e.g. char_10m)
  * train_for_basic.py  -> GPT on TinyStories with a compact 8k vocab  (out/basic_english/)
Checkpoints under 04-GPT-2_base/out/*/best.pt are discovered automatically.
"""
import csv
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
GPT_DIR = REPO / '04-GPT-2_base'
OUT_DIR = GPT_DIR / 'out'
_modules = {}


def _load_module(name, filename):
    if name not in _modules:
        spec = importlib.util.spec_from_file_location(name, GPT_DIR / filename)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _modules[name] = mod
    return _modules[name]


def char_module():
    return _load_module('gpt04_train', 'train.py')


def basic_module():
    return _load_module('gpt04_train_for_basic', 'train_for_basic.py')


def pick_device():
    return 'cuda' if torch.cuda.is_available() else 'cpu'


# ----------------------------------------------------------------------------- discovery

def list_runs():
    """All run folders in 04-GPT-2_base/out with a checkpoint or logs, newest first."""
    if not OUT_DIR.exists():
        return []
    runs = [d for d in OUT_DIR.iterdir() if d.is_dir() and
            any((d / f).exists() for f in ('best.pt', 'train_log.csv', 'metrics.csv', 'ui_launch.json'))]
    return sorted(runs, key=lambda d: max(f.stat().st_mtime for f in d.iterdir()), reverse=True)


def run_kind(run_dir):
    return 'basic' if Path(run_dir).name == 'basic_english' else 'char'


# ----------------------------------------------------------------------------- loading

class LoadedGPT:
    """A checkpoint plus a uniform encode / decode / generate interface for both formats."""

    def __init__(self, run_dir, device=None):
        self.run_dir = Path(run_dir)
        self.device = device or pick_device()
        ckpt = torch.load(self.run_dir / 'best.pt', map_location=self.device, weights_only=False)
        state = {k.removeprefix('_orig_mod.'): v for k, v in ckpt['model'].items()}
        self.step = ckpt.get('step')
        self.val_loss = ckpt.get('val_loss')
        self.config = dict(ckpt['config'])
        if 'vocab' in ckpt:                                   # train_for_basic.py format
            mod = basic_module()
            self.kind = 'basic'
            self.model = mod.GPT(mod.GPTConfig(**ckpt['config']))
            self.tok = mod.Tokenizer(ckpt['vocab'])
            self.prefix = [self.tok.eot]                      # stories start after <eot>
            self.stop_id, self.ban = self.tok.eot, (self.tok.unk,)
            self.tokenizer_name = f'GPT-2 BPE (tiktoken) remapped to {ckpt["config"]["vocab_size"]} tokens'
            self.dataset = 'TinyStories V2 (GPT-4 subset)'
        else:                                                 # train.py format
            mod = char_module()
            self.kind = 'char'
            self.model = mod.GPT(mod.GPTConfig(**ckpt['config']))
            self.tok = mod.load_tokenizer(ckpt['tokenizer'])
            self.prefix, self.stop_id, self.ban = [], None, ()
            self.tokenizer_name = ('character-level' if ckpt['tokenizer']['type'] == 'char'
                                   else 'GPT-2 BPE (tiktoken)')
            self.dataset = 'Tiny Shakespeare'
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()
        self.block_size = self.config['block_size']
        self.params = sum(p.numel() for p in self.model.parameters())

    def encode(self, text):
        if self.kind == 'char':
            known = set(getattr(self.tok, 'stoi', {}) or [])
            if known:
                text = ''.join(c for c in text if c in known)    # drop characters outside the vocab
        return self.prefix + self.tok.encode(text)

    def decode(self, ids):
        return self.tok.decode(ids)

    @torch.no_grad()
    def stream(self, prompt, max_new_tokens=200, temperature=0.8, top_k=50, top_p=None, seed=None):
        """Yields (generated_text_so_far, tokens_generated, tokens_per_sec) as tokens are produced."""
        if seed is not None:
            torch.manual_seed(seed)
        ids = self.encode(prompt) or [0]
        idx = torch.tensor([ids], dtype=torch.long, device=self.device)
        new = []
        t0 = time.perf_counter()
        for _ in range(max_new_tokens):
            logits, _ = self.model(idx[:, -self.block_size:])
            logits = logits[:, -1, :].float()
            for t in self.ban:
                logits[:, t] = -float('inf')
            nxt = sample_next(logits, temperature, top_k, top_p)
            if self.stop_id is not None and nxt.item() == self.stop_id:
                break
            idx = torch.cat((idx, nxt), dim=1)
            new.append(nxt.item())
            if len(new) % 4 == 0:
                yield self.decode(new), len(new), len(new) / (time.perf_counter() - t0)
        yield self.decode(new), len(new), len(new) / max(1e-9, time.perf_counter() - t0)


def sample_next(logits, temperature=0.8, top_k=None, top_p=None):
    """Greedy when temperature == 0, otherwise temperature + optional top-k and nucleus (top-p)."""
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)
    logits = logits / temperature
    if top_k:
        kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, [-1]]
        logits = logits.masked_fill(logits < kth, float('-inf'))
    if top_p is not None and top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        remove = (probs.cumsum(dim=-1) - probs) >= top_p
        sorted_logits = sorted_logits.masked_fill(remove, float('-inf'))
        logits = torch.full_like(logits, float('-inf')).scatter(1, sorted_idx, sorted_logits)
    return torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)


# ----------------------------------------------------------------------------- logs

def _read_csv(path):
    if not Path(path).exists():
        return []
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def _num(v):
    try:
        return float(v) if v not in (None, '') else None
    except ValueError:
        return None


def read_curves(run_dir):
    """Returns (evals, steps): evals = [{step, train_loss, val_loss}], steps = [{step, loss, lr, tokens_per_sec}]."""
    run_dir = Path(run_dir)
    evals, steps = [], []
    if (run_dir / 'metrics.csv').exists():                   # train.py format
        for r in _read_csv(run_dir / 'metrics.csv'):
            evals.append({'step': _num(r['step']), 'train_loss': _num(r['train_loss']),
                          'val_loss': _num(r['val_loss'])})
        for r in _read_csv(run_dir / 'train_log.csv'):
            steps.append({'step': _num(r['step']), 'loss': _num(r.get('batch_loss')), 'lr': _num(r.get('lr')),
                          'tokens_per_sec': _num(r.get('tokens_per_sec'))})
    else:                                                    # train_for_basic.py format (mixed rows)
        for r in _read_csv(run_dir / 'train_log.csv'):
            if _num(r.get('val_loss')) is not None:
                evals.append({'step': _num(r['step']), 'train_loss': None, 'val_loss': _num(r['val_loss'])})
            if _num(r.get('train_loss')) is not None:
                steps.append({'step': _num(r['step']), 'loss': _num(r['train_loss']), 'lr': _num(r.get('lr')),
                              'tokens_per_sec': None})
    return evals, steps


def read_summary(run_dir):
    p = Path(run_dir) / 'summary.json'
    return json.loads(p.read_text()) if p.exists() else None


def read_samples(run_dir):
    p = Path(run_dir) / 'samples.txt'
    return p.read_text(encoding='utf-8', errors='replace') if p.exists() else None


# ----------------------------------------------------------------------------- launching training runs

def launch_char_run(run, max_steps, n_layer, n_head, n_embd, block_size, batch_size, lr, tokenizer='char',
                    eval_interval=250):
    """Starts 04-GPT-2_base/train.py in the background; progress is read back from its CSV logs."""
    run_dir = OUT_DIR / run
    run_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(GPT_DIR / 'train.py'), '--run', run, '--tokenizer', tokenizer,
           '--max_steps', str(max_steps), '--n_layer', str(n_layer), '--n_head', str(n_head),
           '--n_embd', str(n_embd), '--block_size', str(block_size), '--batch_size', str(batch_size),
           '--lr', str(lr), '--eval_interval', str(eval_interval), '--eval_iters', '50', '--log_interval', '10']
    log = open(run_dir / 'stdout.log', 'w', encoding='utf-8')
    proc = subprocess.Popen(cmd, cwd=GPT_DIR, stdout=log, stderr=subprocess.STDOUT,
                            env={**os.environ, 'PYTHONUNBUFFERED': '1'}, start_new_session=True)
    info = {'pid': proc.pid, 'cmd': cmd, 'max_steps': max_steps, 'started': time.time(), 'run': run}
    (run_dir / 'ui_launch.json').write_text(json.dumps(info, indent=2))
    return info


def launch_info(run_dir):
    p = Path(run_dir) / 'ui_launch.json'
    return json.loads(p.read_text()) if p.exists() else None


def is_running(pid):
    try:
        os.kill(pid, 0)
    except (OSError, TypeError):
        return False
    try:                                                     # a finished child left as a zombie is not running
        with open(f'/proc/{pid}/stat') as f:
            return f.read().split()[2] != 'Z'
    except OSError:
        return True


def stop_run(pid):
    try:
        os.killpg(os.getpgid(pid), signal.SIGTERM)
    except OSError:
        pass


def tail(path, n=25):
    p = Path(path)
    if not p.exists():
        return ''
    return '\n'.join(p.read_text(encoding='utf-8', errors='replace').splitlines()[-n:])
