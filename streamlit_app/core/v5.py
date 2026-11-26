"""05 - MiniGPT v5: adapter around 05-MiniGPT_v5/ (nothing there is modified by the dashboard).

Runs live in 05-MiniGPT_v5/runs/<run>/ with manifest.json, metrics.csv, train_log.csv, best.pt,
summary.json, samples.md / samples.json; corpora and tokenizers in 05-MiniGPT_v5/data/<corpus>/.
"""
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
V5_DIR = REPO / '05-MiniGPT_v5'
RUNS = V5_DIR / 'runs'
DATA = V5_DIR / 'data'
CORPORA = {'shakespeare': 'Tiny Shakespeare', 'tinystories': 'TinyStories',
           'combined': 'Shakespeare + TinyStories'}


def _v5():
    if str(V5_DIR) not in sys.path:
        sys.path.insert(0, str(V5_DIR))
    import model as v5_model          # noqa: E402  (05-MiniGPT_v5/model.py)
    import train as v5_train          # noqa: E402  (05-MiniGPT_v5/train.py)
    return v5_model, v5_train


def _json(path):
    p = Path(path)
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else None


def list_runs():
    if not RUNS.exists():
        return []
    runs = [d for d in RUNS.iterdir() if d.is_dir() and ((d / 'best.pt').exists() or (d / 'manifest.json').exists())]
    return sorted(runs, key=lambda d: d.stat().st_mtime, reverse=True)


def manifest(run_dir):
    return _json(Path(run_dir) / 'manifest.json')


def summary(run_dir):
    return _json(Path(run_dir) / 'summary.json')


def data_card(corpus):
    return _json(DATA / corpus / 'data_card.json')


def tokenizer_meta(corpus, tokenizer):
    return _json(DATA / corpus / tokenizer / 'meta.json')


def samples_md(run_dir):
    p = Path(run_dir) / 'samples.md'
    return p.read_text(encoding='utf-8') if p.exists() else None


def _rows(path):
    if not Path(path).exists():
        return []
    with open(path, newline='', encoding='utf-8') as f:
        out = []
        for r in csv.DictReader(f):
            row = {}
            for k, v in r.items():
                try:
                    row[k] = float(v)
                except (TypeError, ValueError):
                    row[k] = None
            out.append(row)
        return out


def curves(run_dir):
    """(evals, steps) from metrics.csv and train_log.csv."""
    return _rows(Path(run_dir) / 'metrics.csv'), _rows(Path(run_dir) / 'train_log.csv')


class LoadedV5:
    def __init__(self, run_dir, device=None):
        v5_model, v5_train = _v5()
        self.sample_next = v5_model.sample_next
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model, self.tok, self.cfg, ckpt = v5_train.load_checkpoint(Path(run_dir) / 'best.pt', self.device)
        self.best_step = ckpt['state'].get('best_step')
        self.params = self.model.num_params()

    @torch.no_grad()
    def stream(self, prompt, max_new_tokens=200, temperature=0.8, top_k=50, top_p=None, seed=None):
        if seed is not None:
            torch.manual_seed(seed)
        idx = torch.tensor([[self.tok.eot_id] + self.tok.encode(prompt)], device=self.device)
        new, t0 = [], time.perf_counter()
        for _ in range(max_new_tokens):
            logits, _ = self.model(idx[:, -self.cfg.block_size:])
            nxt = self.sample_next(logits[:, -1, :].float(), temperature, top_k, top_p)
            if nxt.item() == self.tok.eot_id:
                break
            idx = torch.cat((idx, nxt), dim=1)
            new.append(nxt.item())
            if len(new) % 4 == 0:
                yield self.tok.decode(new), len(new), len(new) / (time.perf_counter() - t0)
        yield self.tok.decode(new), len(new), len(new) / max(1e-9, time.perf_counter() - t0)


# ----------------------------------------------------------------------------- launching

def launch(corpus, run, overrides):
    """Starts 05-MiniGPT_v5/train.py with configs/<corpus>.json plus --set overrides, in the background."""
    run_dir = RUNS / run
    run_dir.mkdir(parents=True, exist_ok=True)
    sets = [f'run={run}'] + [f'{k}={v}' for k, v in overrides.items()]
    cmd = [sys.executable, str(V5_DIR / 'train.py'), '--config', str(V5_DIR / 'configs' / f'{corpus}.json'),
           '--set', *sets]
    log = open(run_dir / 'stdout.log', 'w', encoding='utf-8')
    proc = subprocess.Popen(cmd, cwd=V5_DIR, stdout=log, stderr=subprocess.STDOUT,
                            env={**os.environ, 'PYTHONUNBUFFERED': '1'}, start_new_session=True)
    info = {'pid': proc.pid, 'cmd': cmd, 'started': time.time(), 'run': run, 'corpus': corpus,
            'max_tokens': int(overrides.get('max_tokens', 0)) or None}
    (run_dir / 'ui_launch.json').write_text(json.dumps(info, indent=2))
    return info


def launch_info(run_dir):
    return _json(Path(run_dir) / 'ui_launch.json')


def corpus_ready(corpus, tokenizer):
    return (DATA / corpus / tokenizer / 'train.bin').exists()


def config_defaults(corpus):
    return _json(V5_DIR / 'configs' / f'{corpus}.json')
