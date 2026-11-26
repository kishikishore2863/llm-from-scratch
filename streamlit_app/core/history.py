"""Saves every training run made from the dashboard, so progress can be compared across runs."""
import json
import time
from pathlib import Path

RUNS_DIR = Path(__file__).resolve().parents[1] / 'runs'


def save_run(model_key, config, history, metrics, samples=None):
    d = RUNS_DIR / model_key
    d.mkdir(parents=True, exist_ok=True)
    ts = time.strftime('%Y%m%d-%H%M%S')
    rec = {'id': ts, 'model': model_key, 'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'config': config,
           'metrics': metrics, 'history': history, 'samples': samples or []}
    (d / f'{ts}.json').write_text(json.dumps(rec), encoding='utf-8')
    return rec


def list_runs(model_key):
    d = RUNS_DIR / model_key
    if not d.exists():
        return []
    out = []
    for p in sorted(d.glob('*.json')):
        try:
            out.append(json.loads(p.read_text(encoding='utf-8')))
        except json.JSONDecodeError:
            continue
    return out


def delete_runs(model_key):
    for p in (RUNS_DIR / model_key).glob('*.json'):
        p.unlink()
