"""Module 5 - Evaluation engine.

    python evaluate.py --run <run_name>          # re-evaluate a finished run's best.pt

Metrics
  * loss / perplexity over the *whole* split (deterministic non-overlapping windows), not random batches
  * bits-per-character (bpc) = total NLL / (characters covered * ln 2). Perplexity per token is not
    comparable across tokenizers (a BPE token covers ~4 chars); bpc is, so tokenizer ablations use bpc.
  * efficiency: inference latency (prefill / per token, batch 1), generation tokens/s, peak memory
  * fixed-prompt samples (greedy + sampled, fixed seed), repetition (distinct-2, repeated 4-grams),
    memorisation (share of generated word 13-grams found verbatim in the training split)
"""
import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

from prepare_data import DATA_ROOT, NgramHasher, ROOT, overlap_fraction, read_json, write_json

CONFIG_ROOT = ROOT / 'configs'
RUNS_ROOT = ROOT / 'runs'

LN2 = math.log(2)


def load_split(corpus, tokenizer, split):
    return np.memmap(DATA_ROOT / corpus / tokenizer / f'{split}.bin', dtype=np.uint16, mode='r')


@torch.no_grad()
def evaluate_split(model, data, token_chars, block_size, device, ctx, batch_size=32, max_tokens=None):
    """Mean NLL over consecutive non-overlapping windows covering the split (or its first max_tokens)."""
    model.eval()
    n = len(data) - 1
    if max_tokens:
        n = min(n, max_tokens)
    n_win = n // block_size
    if n_win == 0:
        raise ValueError('split shorter than one context window')
    token_chars = torch.as_tensor(token_chars, device=device)
    tot_nll, tot_tok, tot_chars = 0.0, 0, 0
    for s in range(0, n_win, batch_size):
        starts = np.arange(s, min(s + batch_size, n_win)) * block_size
        x = torch.from_numpy(np.stack([data[i:i + block_size] for i in starts]).astype(np.int64)).to(device)
        y = torch.from_numpy(np.stack([data[i + 1:i + 1 + block_size] for i in starts]).astype(np.int64)).to(device)
        with ctx:
            logits, _ = model(x)
        nll = torch.nn.functional.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1),
                                                reduction='sum')
        tot_nll += nll.item()
        tot_tok += y.numel()
        tot_chars += int(token_chars[y].sum().item())
    loss = tot_nll / tot_tok
    return {'loss': loss, 'ppl': math.exp(loss), 'bpc': tot_nll / tot_chars / LN2,
            'tokens': tot_tok, 'chars': tot_chars}


def load_prompts(corpus):
    path = CONFIG_ROOT / f'prompts_{corpus}.txt'
    return [p.strip().replace('\\n', '\n') for p in path.read_text().splitlines() if p.strip()]


def encode_prompt(tok, prompt):
    """Documents are separated by <|endoftext|> in training, so a prompt starts after one."""
    return [tok.eot_id] + tok.encode(prompt)


@torch.no_grad()
def measure_inference(model, tok, device, prompt, new_tokens=100, repeats=3):
    """Batch-1 latency without KV cache: prefill (first token) and steady per-token latency."""
    model.eval()
    ids = torch.tensor([encode_prompt(tok, prompt)[-model.cfg.block_size:]], device=device)
    sync = torch.cuda.synchronize if device == 'cuda' else (lambda: None)
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    model.generate(ids, 5, temperature=0)                        # warm-up
    first, per_tok = [], []
    for _ in range(repeats):
        sync(); t0 = time.perf_counter()
        model.generate(ids, 1, temperature=0)
        sync(); t1 = time.perf_counter()
        model.generate(ids, new_tokens, temperature=0)
        sync(); t2 = time.perf_counter()
        first.append(t1 - t0)
        per_tok.append((t2 - t1) / new_tokens)
    out = {'first_token_ms': 1000 * float(np.median(first)), 'per_token_ms': 1000 * float(np.median(per_tok)),
           'gen_tokens_per_sec': 1.0 / float(np.median(per_tok))}
    if device == 'cuda':
        out['peak_infer_mem_MB'] = torch.cuda.max_memory_allocated() / 2 ** 20
    return out


def repetition_stats(texts):
    d2, rep4 = [], []
    for t in texts:
        w = t.split()
        bi = list(zip(w, w[1:]))
        quad = list(zip(w, w[1:], w[2:], w[3:]))
        if bi:
            d2.append(len(set(bi)) / len(bi))
        if quad:
            rep4.append(1 - len(set(quad)) / len(quad))
    return {'distinct_2': float(np.mean(d2)) if d2 else 0.0, 'repeated_4gram_rate': float(np.mean(rep4)) if rep4 else 0.0}


@torch.no_grad()
def fixed_prompt_samples(model, tok, device, prompts, max_new_tokens=200, seed=1234,
                         temperature=0.8, top_k=50, top_p=0.95):
    model.eval()
    rows = []
    for i, p in enumerate(prompts):
        ids = torch.tensor([encode_prompt(tok, p)], device=device)
        greedy = model.generate(ids, max_new_tokens, temperature=0, stop_id=tok.eot_id)[0, ids.size(1):].tolist()
        torch.manual_seed(seed + i)
        sampled = model.generate(ids, max_new_tokens, temperature, top_k, top_p,
                                 stop_id=tok.eot_id)[0, ids.size(1):].tolist()
        rows.append({'prompt': p, 'greedy': tok.decode(greedy), 'sampled': tok.decode(sampled)})
    return rows


def memorisation(samples, corpus):
    path = DATA_ROOT / corpus / 'train_13grams.npy'
    if not path.exists():
        return None
    train = np.load(path)
    h = NgramHasher()
    out = {}
    for mode in ('greedy', 'sampled'):
        grams = h.hashes([r[mode].split('<|endoftext|>')[0] for r in samples])
        out[f'{mode}_13gram_in_train'] = overlap_fraction(grams, train)
    return out


def samples_markdown(rows, header):
    lines = [f'# {header}', '']
    for r in rows:
        lines += [f'## Prompt: {r["prompt"]!r}', '', '**Greedy**', '', '```', r['prompt'] + r['greedy'], '```', '',
                  '**Sampled** (T=0.8, top-k 50, top-p 0.95)', '', '```', r['prompt'] + r['sampled'], '```', '']
    return '\n'.join(lines)


def full_evaluation(model, tok, cfg, device, ctx, run_dir):
    """Everything that goes into summary.json after training (uses the loaded best checkpoint)."""
    token_chars = tok.token_char_lengths()
    res = {}
    for split in ('val', 'test'):
        r = evaluate_split(model, load_split(cfg.corpus, cfg.tokenizer, split), token_chars, cfg.block_size,
                           device, ctx, max_tokens=cfg.final_eval_max_tokens)
        res.update({f'{split}_loss': r['loss'], f'{split}_ppl': r['ppl'], f'{split}_bpc': r['bpc'],
                    f'{split}_eval_tokens': r['tokens']})
    card = read_json(DATA_ROOT / cfg.corpus / 'data_card.json')
    for src in (card.get('sources') or []):      # combined corpus: also score each source on its own
        for split in ('val', 'test'):
            r = evaluate_split(model, load_split(cfg.corpus, cfg.tokenizer, f'{src}_{split}'), token_chars,
                               cfg.block_size, device, ctx, max_tokens=cfg.final_eval_max_tokens)
            res.update({f'{src}_{split}_loss': r['loss'], f'{src}_{split}_ppl': r['ppl'],
                        f'{src}_{split}_bpc': r['bpc']})
    prompts = load_prompts(cfg.corpus)
    res.update(measure_inference(model, tok, device, prompts[0]))
    rows = fixed_prompt_samples(model, tok, device, prompts, cfg.sample_tokens, seed=cfg.seed)
    (Path(run_dir) / 'samples.md').write_text(samples_markdown(rows, f'Samples - {cfg.run}'), encoding='utf-8')
    write_json(Path(run_dir) / 'samples.json', rows)
    res.update({f'sampled_{k}': v for k, v in repetition_stats([r['sampled'] for r in rows]).items()})
    res.update({f'greedy_{k}': v for k, v in repetition_stats([r['greedy'] for r in rows]).items()})
    mem = memorisation(rows, cfg.corpus)
    if mem:
        res.update(mem)
    return res


if __name__ == '__main__':
    from train import autocast_ctx, load_checkpoint, pick_device
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', required=True)
    a = ap.parse_args()
    device = pick_device()
    run_dir = RUNS_ROOT / a.run
    model, tok, cfg, _ = load_checkpoint(run_dir / 'best.pt', device)
    res = full_evaluation(model, tok, cfg, device, autocast_ctx(device, cfg.dtype), run_dir)
    summary = read_json(run_dir / 'summary.json') if (run_dir / 'summary.json').exists() else {}
    summary.update({k: (round(v, 5) if isinstance(v, float) else v) for k, v in res.items()})
    write_json(run_dir / 'summary.json', summary)
    print({k: summary[k] for k in ('val_bpc', 'test_bpc', 'val_ppl', 'test_ppl', 'per_token_ms') if k in summary})
