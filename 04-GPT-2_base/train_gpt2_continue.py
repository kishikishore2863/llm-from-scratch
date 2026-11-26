"""Continue training the Tiny Shakespeare GPT-2 (train_gpt2.py) on TinyStories, without retraining Shakespeare.

    python train_gpt2.py              # 1) base model  -> out/gpt2_tinyshakespeare_tiktoken.pt
    python train_gpt2_continue.py     # 2) this script -> out/gpt2_shakespeare_tinystories_tiktoken.pt

Continual pre-training:
  * same model code (copied unchanged from train_gpt2.py below) and the same tokenizer (tiktoken 'gpt2'),
    so the saved weights load as-is; TinyStories is already GPT-2-tokenized in data/tinystories/train_gpt2.bin
  * replay: REPLAY_FRAC of every batch is Tiny Shakespeare, so the model does not forget it
  * learning rate 10x lower than the base run (6e-5 instead of 6e-4), warmup + cosine decay
  * loss on both corpora is printed before training and every EVAL_EVERY steps, to watch forgetting
"""
from dataclasses import dataclass
import math
from pathlib import Path
import torch
import torch.nn as nn
from torch.nn import functional as F


class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0

        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        # regularization
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        # not really a 'bias', more of a mask but following the openAI/HF naming though
        self.register_buffer('bias', torch.tril(torch.ones(config.block_size, config.block_size)).view(1, 1, config.block_size, config.block_size))

    def forward(self, x):
        B, T, C = x.size()  # batch size, sequence length, embedding dimensionality (n_embd)
        # calculate query, key, values for all heads in batch and move head forward to be the batch
        # nh is "number of heads", hs is "head size" and C (number of channels) = nh * hs
        # e.g. in gpt, n_head = 12, hs = 64, so nh*hs=C=768 channels in the Transformer

        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        

        # attention (materializes the large (T,T) matrix for all the queries and keys)

        # att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        # att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float('-inf'))
        # att = F.softmax(att, dim=-1)
        # y = att @ v  # (B, nh, T, T) * (B, nh, T, hs) -> (B, nh, T, hs)

        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        y = y.transpose(1, 2).contiguous().view(B, T, C)  # re-assemble all head outputs side by side
        # put projection
        y = self.c_proj(y)
        return y


class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu = nn.GELU(approximate='tanh')
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        return x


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


@dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50304
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768


class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),
            wpe=nn.Embedding(config.block_size, config.n_embd),
            h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f=nn.LayerNorm(config.n_embd),
        ))

        self.lm_head = nn.Linear(config.n_embd, config.vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.size()
        positions = torch.arange(T, device=idx.device)
        x = self.transformer.wte(idx) + self.transformer.wpe(positions)
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
        return logits, loss



    def configure_optimizers(self, weight_decay, learning_rate, device):
       #start with of the candiatte parameters
       param_dict = {pn: p for pn, p in self.named_parameters()}
       param_dict = {}
    

# ============================================================ continual pre-training (new)
import argparse
import time
import numpy as np
import tiktoken

p = argparse.ArgumentParser()
p.add_argument('--init', default='out/gpt2_tinyshakespeare_tiktoken.pt', help='checkpoint from train_gpt2.py')
p.add_argument('--out', default='out/gpt2_shakespeare_tinystories_tiktoken.pt')
p.add_argument('--B', type=int, default=8)
p.add_argument('--T', type=int, default=1024)
p.add_argument('--max_steps', type=int, default=2000)
p.add_argument('--max_lr', type=float, default=6e-5)      # 10x lower than the base run's 6e-4
p.add_argument('--warmup_steps', type=int, default=40)     # 2% of max_steps
p.add_argument('--replay_frac', type=float, default=0.10)  # share of each batch drawn from Tiny Shakespeare
p.add_argument('--eval_every', type=int, default=200)
args = p.parse_args()

HERE = Path(__file__).parent
device = 'cpu'
if torch.cuda.is_available():
    device = 'cuda'
elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
    device = 'mps'
print(f'using device:{device}')
if device == 'cuda':
    torch.backends.cuda.matmul.allow_tf32 = True

enc = tiktoken.get_encoding('gpt2')

# ---- data: Tiny Shakespeare (same file and tokenizer as train_gpt2.py) + TinyStories (GPT-2 tokens, uint16)
shakespeare = np.array(enc.encode((HERE / 'data' / 'tinyshakespeare.txt').read_text(encoding='utf-8')), dtype=np.uint16)
stories_train = np.memmap(HERE / 'data' / 'tinystories' / 'train_gpt2.bin', dtype=np.uint16, mode='r')
stories_val = np.memmap(HERE / 'data' / 'tinystories' / 'valid_gpt2.bin', dtype=np.uint16, mode='r')
print(f'tiny shakespeare: {len(shakespeare):,} tokens | tinystories: {len(stories_train):,} train tokens')


class MixedDataLoader:
    """Like DataLoaderLite, but each of the B rows is a random window from TinyStories or (with probability
    replay_frac) from Tiny Shakespeare."""

    def __init__(self, B, T, replay_frac, seed=1337):
        self.B, self.T, self.replay_frac = B, T, replay_frac
        self.rng = np.random.default_rng(seed)

    def next_batch(self):
        rows = []
        for _ in range(self.B):
            src = shakespeare if self.rng.random() < self.replay_frac else stories_train
            i = self.rng.integers(0, len(src) - self.T - 1)
            rows.append(np.asarray(src[i:i + self.T + 1], dtype=np.int64))
        buf = torch.from_numpy(np.stack(rows))
        return buf[:, :-1], buf[:, 1:]


def fixed_batches(data, B, T, n):
    """The same evenly spaced windows every time -> comparable losses before / during / after."""
    starts = np.linspace(0, len(data) - T - 2, n * B).astype(np.int64)
    rows = torch.from_numpy(np.stack([np.asarray(data[i:i + T + 1], dtype=np.int64) for i in starts]))
    return [(rows[k:k + B, :-1], rows[k:k + B, 1:]) for k in range(0, n * B, B)]


# Shakespeare has no held-out split in train_gpt2.py (it trained on all of it), so this measures how much
# of what the model learned is kept; TinyStories uses its real validation file.
eval_sets = {'shakespeare': fixed_batches(shakespeare, args.B, args.T, 8),
             'tinystories': fixed_batches(stories_val, args.B, args.T, 8)}


@torch.no_grad()
def evaluate(model):
    model.eval()
    out = {}
    for name, batches in eval_sets.items():
        losses = []
        for x, y in batches:
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == 'cuda'):
                _, loss = model(x.to(device), y.to(device))
            losses.append(loss.item())
        out[name] = sum(losses) / len(losses)
    model.train()
    return out


# ---- model: load the Tiny Shakespeare weights
ckpt = torch.load(HERE / args.init, map_location='cpu')
config = GPTConfig(**ckpt['config'])
assert config.vocab_size == enc.n_vocab, 'checkpoint was not trained with the tiktoken gpt2 tokenizer'
assert args.T <= config.block_size
model = GPT(config)
model.load_state_dict(ckpt['model'])
model.to(device)
print(f'loaded {args.init}: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params')

max_lr, min_lr = args.max_lr, args.max_lr * 0.1
warmup_steps, max_steps = args.warmup_steps, args.max_steps


def get_lr(it):   # same schedule as train_gpt2.py: linear warmup, then cosine decay to 10%
    if it < warmup_steps:
        return max_lr * (it + 1) / warmup_steps
    if it > max_steps:
        return min_lr
    decay_ratio = (it - warmup_steps) / (max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


optimizer = torch.optim.AdamW(model.parameters(), lr=max_lr, betas=(0.9, 0.95), eps=1e-8)
loader = MixedDataLoader(args.B, args.T, args.replay_frac)

start = evaluate(model)
print(f'before | shakespeare loss {start["shakespeare"]:.4f} | tinystories loss {start["tinystories"]:.4f}')
best = None
for step in range(max_steps):
    t0 = time.time()
    x, y = loader.next_batch()
    x, y = x.to(device), y.to(device)
    optimizer.zero_grad()
    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == 'cuda'):
        logits, loss = model(x, y)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    lr = get_lr(step)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    optimizer.step()
    if device == 'cuda':
        torch.cuda.synchronize()
    dt = time.time() - t0
    if step % 20 == 0:
        print(f'step {step} | loss :{loss.item():.6f} | lr {lr:.2e} | norm: {norm:.4f} | dt:{dt * 1000:.2f}ms | '
              f'tok/sec: {args.B * args.T / dt:.0f}')
    if (step + 1) % args.eval_every == 0 or step == max_steps - 1:
        ev = evaluate(model)
        avg = (ev['shakespeare'] + ev['tinystories']) / 2
        print(f'eval step {step + 1} | shakespeare loss {ev["shakespeare"]:.4f} '
              f'(start {start["shakespeare"]:.4f}) | tinystories loss {ev["tinystories"]:.4f} '
              f'(start {start["tinystories"]:.4f})')
        if best is None or avg < best:   # keep the checkpoint that is best on both corpora together
            best = avg
            (HERE / args.out).parent.mkdir(exist_ok=True)
            torch.save({'model': model.state_dict(), 'config': config.__dict__, 'init_from': args.init,
                        'step': step + 1, 'eval': ev, 'start_eval': start, 'args': vars(args)}, HERE / args.out)
print(f'saved best checkpoint to {args.out}')

# ---- samples in both styles from the saved checkpoint
model.load_state_dict(torch.load(HERE / args.out, map_location='cpu')['model'])
model.eval()
for prompt in ['ROMEO:', 'Once upon a time']:
    torch.manual_seed(42)
    x = torch.tensor(enc.encode(prompt), dtype=torch.long).unsqueeze(0).repeat(3, 1).to(device)
    while x.size(1) < 80:
        with torch.no_grad():
            logits, _ = model(x[:, -model.config.block_size:])
            probs = F.softmax(logits[:, -1, :], dim=-1)
            topk_probs, topk_indices = torch.topk(probs, 50, dim=-1)
            ix = torch.multinomial(topk_probs, 1)
            x = torch.cat((x, torch.gather(topk_indices, -1, ix)), dim=1)
    print(f'\n=== prompt: {prompt!r}')
    for i in range(x.size(0)):
        print('>', enc.decode(x[i].tolist()))
