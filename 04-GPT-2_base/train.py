"""
MiniGPT — a lightweight GPT-style language model, trained from scratch.

GPT-2 architecture (pre-LayerNorm blocks, GELU MLP, tied embeddings, GPT-2 init),
scaled down to 1M–30M parameters, with a choice of character-level or BPE tokenization.

Usage
  python train.py --tokenizer char --run char_10m                 # train char-level model
  python train.py --tokenizer bpe  --run bpe_small --n_layer 4 --n_embd 256
  python train.py --generate --run char_10m --prompt "ROMEO:"    # sample from a trained run

Each run writes to out/<run>/:
  metrics.csv   every eval: step, lr, train/val loss and perplexity  (-> loss-curve slide)
  train_log.csv every log step: batch loss, lr, grad norm, ms/step, tokens/s
  best.pt       checkpoint with the lowest validation loss
  summary.json  config, parameter count, test loss/perplexity, time, peak VRAM
  samples.txt   generated text from the best checkpoint
"""

from dataclasses import dataclass, asdict
import argparse
import json
import math
import time
import urllib.request
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn import functional as F

ROOT = Path(__file__).parent
DATA_PATH = ROOT / 'data' / 'tinyshakespeare.txt'
DATA_URL = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'


# ----------------------------------------------------------------------------- model

@dataclass
class GPTConfig:
    block_size: int = 256
    vocab_size: int = 65
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.2


class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)   # Q, K, V for all heads in one matmul
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.c_proj.SCALE_INIT = 1                                   # residual projection, scaled at init
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        # (B, T, C) -> (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        # Fused causal attention, equivalent to:
        #   att = softmax(mask(q @ k^T / sqrt(hs))) ; y = att @ v
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(B, T, C)            # concatenate heads
        return self.resid_dropout(self.c_proj(y))


class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu = nn.GELU(approximate='tanh')
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
        self.c_proj.SCALE_INIT = 1
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        return self.dropout(self.c_proj(self.gelu(self.c_fc(x))))


class Block(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),
            wpe=nn.Embedding(config.block_size, config.n_embd),
            drop=nn.Dropout(config.dropout),
            h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f=nn.LayerNorm(config.n_embd),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight            # weight tying (as in GPT-2)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        # GPT-2 init: N(0, 0.02); residual projections scaled by 1/sqrt(2 * n_layer)
        if isinstance(module, nn.Linear):
            std = 0.02
            if hasattr(module, 'SCALE_INIT'):
                std *= (2 * self.config.n_layer) ** -0.5
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self, non_embedding=False):
        n = sum(p.numel() for p in self.parameters())   # tied weights counted once
        if non_embedding:
            n -= self.transformer.wpe.weight.numel() + self.transformer.wte.weight.numel()
        return n

    def forward(self, idx, targets=None):
        B, T = idx.size()
        assert T <= self.config.block_size, f'sequence length {T} > block_size {self.config.block_size}'
        pos = torch.arange(T, device=idx.device)
        x = self.transformer.drop(self.transformer.wte(idx) + self.transformer.wpe(pos))
        for block in self.transformer.h:
            x = block(x)
        logits = self.lm_head(self.transformer.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def configure_optimizers(self, weight_decay, learning_rate, device_type):
        # weight decay on 2D tensors (matmuls, embeddings) only; not on biases or LayerNorm
        params = [p for p in self.parameters() if p.requires_grad]
        decay = [p for p in params if p.dim() >= 2]
        no_decay = [p for p in params if p.dim() < 2]
        groups = [{'params': decay, 'weight_decay': weight_decay},
                  {'params': no_decay, 'weight_decay': 0.0}]
        use_fused = device_type == 'cuda'
        return torch.optim.AdamW(groups, lr=learning_rate, betas=(0.9, 0.95), eps=1e-8, fused=use_fused)

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=None, top_p=None):
        """Autoregressive sampling. temperature=0 gives greedy decoding."""
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.config.block_size:])
            logits = logits[:, -1, :]
            if temperature == 0:
                next_id = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None:
                    kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, [-1]]
                    logits = logits.masked_fill(logits < kth, float('-inf'))
                if top_p is not None:
                    sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                    cum = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    remove = cum - F.softmax(sorted_logits, dim=-1) > top_p   # keep the smallest set with mass >= p
                    sorted_logits = sorted_logits.masked_fill(remove, float('-inf'))
                    logits = torch.full_like(logits, float('-inf')).scatter(1, sorted_idx, sorted_logits)
                next_id = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)
        return idx


# ----------------------------------------------------------------------------- tokenizers

class CharTokenizer:
    def __init__(self, text=None, chars=None):
        self.chars = chars if chars is not None else sorted(set(text))
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.vocab_size = len(self.chars)

    def encode(self, s):
        unknown = sorted({c for c in s if c not in self.stoi})
        if unknown:
            raise ValueError(f'characters not in vocabulary: {unknown}')
        return [self.stoi[c] for c in s]

    def decode(self, ids):
        return ''.join(self.chars[i] for i in ids)

    def state(self):
        return {'type': 'char', 'chars': self.chars}


class BPETokenizer:
    """GPT-2 BPE via tiktoken (reference tokenizer until the custom BPE is ready)."""
    def __init__(self):
        import tiktoken
        self.enc = tiktoken.get_encoding('gpt2')
        self.vocab_size = self.enc.n_vocab   # 50257

    def encode(self, s):
        return self.enc.encode(s, allowed_special={'<|endoftext|>'})

    def decode(self, ids):
        return self.enc.decode(ids)

    def state(self):
        return {'type': 'bpe'}


def load_tokenizer(state):
    return CharTokenizer(chars=state['chars']) if state['type'] == 'char' else BPETokenizer()


# ----------------------------------------------------------------------------- data

def load_text():
    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        print('Downloading Tiny Shakespeare...')
        urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    return DATA_PATH.read_text(encoding='utf-8')


def split_data(data, train_frac=0.90, val_frac=0.05):
    """Contiguous train / val / test split (no overlap, so no leakage)."""
    n = len(data)
    a, b = int(train_frac * n), int((train_frac + val_frac) * n)
    return data[:a], data[a:b], data[b:]


def get_batch(data, batch_size, block_size, device):
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])   # targets shifted by one
    if device == 'cuda':
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x.to(device), y.to(device)


# ----------------------------------------------------------------------------- training helpers

def get_lr(step, args):
    """Linear warmup, then cosine decay to min_lr (GPT-2 / GPT-3 schedule)."""
    min_lr = args.lr * 0.1
    if step < args.warmup_steps:
        return args.lr * (step + 1) / args.warmup_steps
    if step > args.max_steps:
        return min_lr
    ratio = (step - args.warmup_steps) / max(1, args.max_steps - args.warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
    return min_lr + coeff * (args.lr - min_lr)


@torch.no_grad()
def estimate_loss(model, data, args, device, ctx, iters):
    model.eval()
    losses = torch.zeros(iters)
    for i in range(iters):
        x, y = get_batch(data, args.batch_size, args.block_size, device)
        with ctx:
            _, loss = model(x, y)
        losses[i] = loss.item()
    model.train()
    return losses.mean().item()


def autocast_ctx(device):
    # bf16 mixed precision on Ampere+ GPUs (RTX 30xx); plain fp32 elsewhere
    if device == 'cuda' and torch.cuda.is_bf16_supported():
        return torch.autocast(device_type='cuda', dtype=torch.bfloat16)
    import contextlib
    return contextlib.nullcontext()


def pick_device():
    if torch.cuda.is_available():
        return 'cuda'
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


# ----------------------------------------------------------------------------- train / generate

def train(args):
    torch.manual_seed(args.seed)
    device = pick_device()
    if device == 'cuda':
        torch.cuda.manual_seed(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats()
    ctx = autocast_ctx(device)

    text = load_text()
    tok = CharTokenizer(text) if args.tokenizer == 'char' else BPETokenizer()
    data = torch.tensor(tok.encode(text), dtype=torch.long)
    train_data, val_data, test_data = split_data(data)

    config = GPTConfig(block_size=args.block_size, vocab_size=tok.vocab_size, n_layer=args.n_layer,
                       n_head=args.n_head, n_embd=args.n_embd, dropout=args.dropout)
    model = GPT(config).to(device)
    n_params = model.num_params()

    run_dir = ROOT / 'out' / args.run
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f'device: {device}' + (f' ({torch.cuda.get_device_name(0)})' if device == 'cuda' else ''))
    print(f'tokenizer: {args.tokenizer} | vocab: {tok.vocab_size} | '
          f'{len(text):,} chars -> {len(data):,} tokens ({len(text) / len(data):.2f} chars/token)')
    print(f'split: train {len(train_data):,} | val {len(val_data):,} | test {len(test_data):,} tokens')
    print(f'model: {args.n_layer}L / {args.n_head}H / {args.n_embd}d / ctx {args.block_size} | '
          f'{n_params / 1e6:.2f}M params ({model.num_params(True) / 1e6:.2f}M non-embedding)')
    print(f'initial loss should be ~ln(vocab) = {math.log(tok.vocab_size):.3f}')

    optimizer = model.configure_optimizers(args.weight_decay, args.lr, device)
    run_model = torch.compile(model) if args.compile else model

    tokens_per_step = args.batch_size * args.block_size
    best_val = float('inf')
    t_start = time.time()
    with (run_dir / 'metrics.csv').open('w', encoding='utf-8') as metrics, \
         (run_dir / 'train_log.csv').open('w', encoding='utf-8') as trainlog:
        metrics.write('step,lr,train_loss,train_ppl,val_loss,val_ppl,elapsed_sec\n')
        trainlog.write('step,lr,batch_loss,grad_norm,ms_per_step,tokens_per_sec\n')
        for step in range(args.max_steps + 1):
            t0 = time.time()

            if step % args.eval_interval == 0 or step == args.max_steps:
                tr = estimate_loss(run_model, train_data, args, device, ctx, args.eval_iters)
                va = estimate_loss(run_model, val_data, args, device, ctx, args.eval_iters)
                elapsed = time.time() - t_start
                print(f'[eval] step {step:5d} | train {tr:.4f} (ppl {math.exp(tr):.2f}) | '
                      f'val {va:.4f} (ppl {math.exp(va):.2f}) | {elapsed:.0f}s')
                metrics.write(f'{step},{get_lr(step, args):.6e},{tr:.6f},{math.exp(tr):.4f},{va:.6f},'
                              f'{math.exp(va):.4f},{elapsed:.1f}\n')
                metrics.flush()
                if va < best_val:
                    best_val = va
                    torch.save({'model': model.state_dict(), 'config': asdict(config), 'tokenizer': tok.state(),
                                'step': step, 'val_loss': va, 'args': vars(args)}, run_dir / 'best.pt')
                t0 = time.time()   # don't count eval time in step timing
            if step == args.max_steps:
                break

            lr = get_lr(step, args)
            for g in optimizer.param_groups:
                g['lr'] = lr
            x, y = get_batch(train_data, args.batch_size, args.block_size, device)
            with ctx:
                _, loss = run_model(x, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            if device == 'cuda':
                torch.cuda.synchronize()
            dt = time.time() - t0
            tok_s = tokens_per_step / dt                                   # dt is in seconds
            if step % args.log_interval == 0:
                print(f'step {step:5d} | loss {loss.item():.4f} | lr {lr:.2e} | norm {norm:.3f} | '
                      f'{dt * 1000:.1f} ms | {tok_s:,.0f} tok/s')
                trainlog.write(f'{step},{lr:.6e},{loss.item():.6f},{norm:.4f},{dt * 1000:.1f},{tok_s:.0f}\n')
                trainlog.flush()

    train_time = time.time() - t_start

    # final evaluation on held-out test split, using the best checkpoint
    ckpt = torch.load(run_dir / 'best.pt', map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model'])
    test_loss = estimate_loss(model, test_data, args, device, ctx, args.eval_iters * 2)
    peak_mem = torch.cuda.max_memory_allocated() / 2**30 if device == 'cuda' else None

    # inference speed + samples
    samples, gen_tok_s = sample_texts(model, tok, device, args.prompt, args.sample_tokens,
                                      args.temperature, args.top_k, args.top_p, n=3)
    (run_dir / 'samples.txt').write_text(samples, encoding='utf-8')

    summary = {
        'run': args.run, 'tokenizer': args.tokenizer, 'vocab_size': tok.vocab_size,
        'params': n_params, 'params_M': round(n_params / 1e6, 2), 'config': asdict(config),
        'dataset_chars': len(text), 'dataset_tokens': len(data),
        'train_tokens': len(train_data), 'val_tokens': len(val_data), 'test_tokens': len(test_data),
        'max_steps': args.max_steps, 'batch_size': args.batch_size, 'lr': args.lr,
        'warmup_steps': args.warmup_steps, 'weight_decay': args.weight_decay, 'dropout': args.dropout,
        'best_step': ckpt['step'], 'best_val_loss': round(best_val, 4), 'best_val_ppl': round(math.exp(best_val), 3),
        'test_loss': round(test_loss, 4), 'test_ppl': round(math.exp(test_loss), 3),
        'train_time_sec': round(train_time, 1),
        'peak_gpu_mem_GB': round(peak_mem, 2) if peak_mem else None,
        'generation_tokens_per_sec': round(gen_tok_s, 1),
        'device': torch.cuda.get_device_name(0) if device == 'cuda' else device,
    }
    (run_dir / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('\n' + json.dumps(summary, indent=2))
    print(f'\nSamples:\n{samples}')
    print(f'Saved metrics.csv, train_log.csv, best.pt, summary.json, samples.txt in {run_dir}')


def sample_texts(model, tok, device, prompt, max_new_tokens, temperature, top_k, top_p, n=3):
    model.eval()
    ids = tok.encode(prompt) if prompt else [0]
    out, total_time = [], 0.0
    for i in range(n):
        torch.manual_seed(42 + i)
        x = torch.tensor([ids], dtype=torch.long, device=device)
        t0 = time.time()
        y = model.generate(x, max_new_tokens, temperature=temperature, top_k=top_k, top_p=top_p)
        if device == 'cuda':
            torch.cuda.synchronize()
        total_time += time.time() - t0
        out.append(f'--- sample {i + 1} (temp={temperature}, top_k={top_k}, top_p={top_p}) ---\n'
                   f'{tok.decode(y[0].tolist())}\n')
    return '\n'.join(out), n * max_new_tokens / total_time


def generate(args):
    device = pick_device()
    path = ROOT / 'out' / args.run / 'best.pt'
    if not path.exists():
        raise FileNotFoundError(f'No checkpoint at {path}; train this run first.')
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = GPT(GPTConfig(**ckpt['config'])).to(device)
    model.load_state_dict(ckpt['model'])
    tok = load_tokenizer(ckpt['tokenizer'])
    prompt = args.prompt if args.prompt else input('Prompt (e.g. ROMEO:): ')
    text, speed = sample_texts(model, tok, device, prompt, args.sample_tokens,
                               args.temperature, args.top_k, args.top_p, n=args.num_samples)
    print(text)
    print(f'{speed:.1f} tokens/s')


# ----------------------------------------------------------------------------- CLI

def parse_args():
    p = argparse.ArgumentParser(description='Train or sample MiniGPT')
    p.add_argument('--generate', action='store_true', help='sample from out/<run>/best.pt instead of training')
    p.add_argument('--run', default='char_10m', help='run name (output folder under out/)')
    p.add_argument('--tokenizer', choices=['char', 'bpe'], default='char')
    # model
    p.add_argument('--n_layer', type=int, default=6)
    p.add_argument('--n_head', type=int, default=6)
    p.add_argument('--n_embd', type=int, default=384)
    p.add_argument('--block_size', type=int, default=256)
    p.add_argument('--dropout', type=float, default=0.2)
    # optimisation
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--max_steps', type=int, default=5000)
    p.add_argument('--lr', type=float, default=1e-3, help='peak learning rate')
    p.add_argument('--warmup_steps', type=int, default=200)
    p.add_argument('--weight_decay', type=float, default=0.1)
    p.add_argument('--grad_clip', type=float, default=1.0)
    p.add_argument('--compile', action='store_true', help='use torch.compile (faster on Linux/WSL)')
    p.add_argument('--seed', type=int, default=1337)
    # logging
    p.add_argument('--eval_interval', type=int, default=250)
    p.add_argument('--eval_iters', type=int, default=100)
    p.add_argument('--log_interval', type=int, default=50)
    # sampling
    p.add_argument('--prompt', default='ROMEO:')
    p.add_argument('--sample_tokens', type=int, default=300)
    p.add_argument('--num_samples', type=int, default=3)
    p.add_argument('--temperature', type=float, default=0.8)
    p.add_argument('--top_k', type=int, default=50)
    p.add_argument('--top_p', type=float, default=None)
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    generate(args) if args.generate else train(args)