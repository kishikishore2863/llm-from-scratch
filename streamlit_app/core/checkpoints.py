"""Saved models for 02 (bigram) and 03 (MLP), so they can be picked and run like the GPT-2 checkpoints.

streamlit_app/checkpoints/<model>/<id>.pt holds the weights plus everything needed to sample.
"""
import time
from pathlib import Path

import torch
import torch.nn.functional as F

CKPT_DIR = Path(__file__).resolve().parents[1] / 'checkpoints'


def save(model_key, payload, name=None):
    d = CKPT_DIR / model_key
    d.mkdir(parents=True, exist_ok=True)
    name = name or time.strftime('%Y%m%d-%H%M%S')
    payload = dict(payload, name=name, saved=time.strftime('%Y-%m-%d %H:%M:%S'))
    torch.save(payload, d / f'{name}.pt')
    return d / f'{name}.pt'


def list_ckpts(model_key):
    d = CKPT_DIR / model_key
    return sorted(d.glob('*.pt'), key=lambda p: p.stat().st_mtime, reverse=True) if d.exists() else []


def load(path):
    return torch.load(path, map_location='cpu', weights_only=False)


# ----------------------------------------------------------------------------- generation

def _apply_temperature(probs, temperature):
    if temperature == 1.0:
        return probs
    p = probs.clamp_min(1e-12) ** (1.0 / temperature)
    return p / p.sum(-1, keepdim=True)


def next_char_probs(ckpt, prefix):
    """Probability of every next character given the prompt (prefix of a name)."""
    stoi = ckpt['stoi']
    ids = [stoi[c] for c in prefix.lower() if c in stoi and c != '.']
    if ckpt['kind'] == 'bigram':
        return ckpt['P'][ids[-1] if ids else 0]
    from .mlp_lm import forward
    bs = ckpt['config']['block_size']
    context = ([0] * bs + ids)[-bs:]
    with torch.no_grad():
        return F.softmax(forward(ckpt['params'], torch.tensor([context])), dim=1)[0]


def generate(ckpt, prompt='', n=10, temperature=1.0, seed=0, max_len=30):
    """Names that start with `prompt`. Returns [(name, avg_nll_per_char)]."""
    stoi, itos = ckpt['stoi'], ckpt['itos']
    prompt_ids = [stoi[c] for c in prompt.lower() if c in stoi and c != '.']
    g = torch.Generator().manual_seed(int(seed))
    out = []
    for _ in range(n):
        ids, nll, steps = list(prompt_ids), 0.0, 0
        while len(ids) < max_len:
            probs = next_char_probs(ckpt, ''.join(itos[i] for i in ids))
            ix = torch.multinomial(_apply_temperature(probs, temperature), 1, generator=g).item()
            nll -= torch.log(probs[ix].clamp_min(1e-12)).item()
            steps += 1
            if ix == 0:
                break
            ids.append(ix)
        out.append((''.join(itos[i] for i in ids), nll / max(1, steps)))
    return out
