"""
A very light GPT (~17M parameters) that writes grammatical English.

Why this works with so few parameters
-------------------------------------
* Dataset: TinyStories V2 (roneneldan/TinyStories) - ~2M short stories written by
  GPT-4 using only words a 3-4 year old knows. Its grammar is clean and its vocabulary
  is small, so a tiny model can spend all its capacity on grammar and coherence
  instead of memorising rare facts. (Tiny Shakespeare is old English and too small.)
* Small vocabulary: we still use the GPT-2 tokenizer (tiktoken) but keep only the
  8192 most frequent tokens in the dataset. With 50257 tokens the embedding table
  alone would be ~19M params; with 8192 it is ~3M.
* Weight tying (wte == lm_head), GPT-2 style init, AdamW with weight decay only on
  matrices, cosine LR with warmup, bf16 autocast, flash attention, torch.compile.

Usage (run from the repo root with the venv):
    .venv/bin/python 04-GPT-2_base/train_for_basic.py                 # prepare data + train
    .venv/bin/python 04-GPT-2_base/train_for_basic.py --max_steps 200 # quick smoke test
    .venv/bin/python 04-GPT-2_base/train_for_basic.py --sample "Once upon a time"  # generate only

Train further / add your own data (same model, same vocab):
    .venv/bin/python 04-GPT-2_base/train_for_basic.py --resume --max_steps 5000
    .venv/bin/python 04-GPT-2_base/train_for_basic.py --resume --max_steps 5000 \\
        --extra_data my_stories.txt --extra_ratio 0.5
"""
from dataclasses import dataclass, asdict
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import tiktoken
import torch
import torch.nn as nn
from torch.nn import functional as F

ROOT = Path(__file__).parent
DATA_DIR = ROOT / 'data' / 'tinystories'
OUT_DIR = ROOT / 'out' / 'basic_english'

enc = tiktoken.get_encoding('gpt2')
EOT_GPT2 = enc.eot_token  # 50256


# ============================================================================
# Model
# ============================================================================

@dataclass
class GPTConfig:
    block_size: int = 256     # context length (TinyStories are short)
    vocab_size: int = 8192    # compact vocab (see data prep)
    n_layer: int = 8
    n_head: int = 8
    n_embd: int = 384
    dropout: float = 0.0


class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.c_proj.SCALE_INIT = 1
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        # flash attention
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y))


class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.gelu = nn.GELU(approximate='tanh')
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)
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
        # weight tying: saves vocab_size * n_embd params and usually trains better
        self.transformer.wte.weight = self.lm_head.weight
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            std = 0.02
            if hasattr(module, 'SCALE_INIT'):
                # residual projections: scale down by depth (GPT-2 paper)
                std *= (2 * self.config.n_layer) ** -0.5
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self, non_embedding=True):
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.transformer.wpe.weight.numel()
        return n

    def forward(self, idx, targets=None):
        B, T = idx.size()
        assert T <= self.config.block_size
        pos = torch.arange(T, device=idx.device)
        x = self.transformer.drop(self.transformer.wte(idx) + self.transformer.wpe(pos))
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def configure_optimizers(self, weight_decay, learning_rate, device_type):
        params = [p for p in self.parameters() if p.requires_grad]
        # 2D+ tensors (matmuls, embeddings) get weight decay; biases & layernorms don't
        decay = [p for p in params if p.dim() >= 2]
        no_decay = [p for p in params if p.dim() < 2]
        groups = [
            {'params': decay, 'weight_decay': weight_decay},
            {'params': no_decay, 'weight_decay': 0.0},
        ]
        print(f'decayed params: {sum(p.numel() for p in decay):,} | '
              f'non-decayed params: {sum(p.numel() for p in no_decay):,}')
        return torch.optim.AdamW(groups, lr=learning_rate, betas=(0.9, 0.95), eps=1e-8,
                                 fused=(device_type == 'cuda'))

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=40, stop_token=None,
                 ban_tokens=()):
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.config.block_size:])
            logits = logits[:, -1, :] / temperature
            for t in ban_tokens:  # e.g. <unk>: rare names became <unk> in training
                logits[:, t] = -float('inf')
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('inf')
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, 1)
            idx = torch.cat((idx, nxt), dim=1)
            if stop_token is not None and (nxt == stop_token).all():
                break
        return idx


# ============================================================================
# Data preparation: TinyStories -> GPT-2 tokens -> compact vocab -> uint16 .bin
# ============================================================================

def _download(split):
    from huggingface_hub import hf_hub_download
    name = f'TinyStoriesV2-GPT4-{split}.txt'
    print(f'downloading {name} (train is ~2.2GB, only once)...')
    return Path(hf_hub_download('roneneldan/TinyStories', name, repo_type='dataset'))


def _tokenize_file(txt_path, bin_path):
    """Stream the text file story by story; write GPT-2 token ids (uint16)."""
    n_tokens = 0
    with open(txt_path, 'r', encoding='utf-8', errors='ignore') as f, open(bin_path, 'wb') as out:
        buf, stories = [], []
        for line in f:
            if line.strip() == '<|endoftext|>':
                story = ''.join(buf).strip()
                buf = []
                if story:
                    stories.append(story)
                if len(stories) >= 20000:
                    n_tokens += _write_stories(stories, out)
                    stories = []
            else:
                buf.append(line)
        if ''.join(buf).strip():
            stories.append(''.join(buf).strip())
        if stories:
            n_tokens += _write_stories(stories, out)
    print(f'  {bin_path.name}: {n_tokens:,} tokens')


def _write_stories(stories, out):
    ids = enc.encode_ordinary_batch(stories, num_threads=os.cpu_count())
    arr = np.fromiter((t for doc in ids for t in [EOT_GPT2] + doc), dtype=np.uint16)
    out.write(arr.tobytes())
    return len(arr)


def prepare_data(vocab_size):
    """Builds data/tinystories/{train,val}.bin in a compact vocabulary of `vocab_size`.

    New id 0 = <|endoftext|>, id 1 = <unk> (rare tokens), ids 2.. = the most frequent
    GPT-2 tokens. vocab.json stores new_id -> gpt2_id so we can decode with tiktoken.
    """
    meta_path = DATA_DIR / 'vocab.json'
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta['vocab_size'] == vocab_size:
            return meta
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    for split in ('train', 'valid'):
        raw = DATA_DIR / f'{split}_gpt2.bin'
        if not raw.exists():
            _tokenize_file(_download(split), raw)

    # count token frequencies on the train split (chunked to keep RAM low)
    raw_train = np.memmap(DATA_DIR / 'train_gpt2.bin', dtype=np.uint16, mode='r')
    counts = np.zeros(enc.n_vocab, dtype=np.int64)
    for i in range(0, len(raw_train), 50_000_000):
        counts += np.bincount(raw_train[i:i + 50_000_000], minlength=enc.n_vocab)
    counts[EOT_GPT2] = 0
    keep = np.argsort(-counts)[:vocab_size - 2]
    keep = keep[counts[keep] > 0]
    coverage = counts[keep].sum() / counts.sum()
    print(f'compact vocab: {len(keep) + 2} tokens cover {coverage * 100:.3f}% of the text')

    gpt2_to_new = np.ones(enc.n_vocab, dtype=np.uint16)  # default -> <unk> (1)
    gpt2_to_new[EOT_GPT2] = 0
    gpt2_to_new[keep] = np.arange(2, len(keep) + 2, dtype=np.uint16)
    new_to_gpt2 = [int(EOT_GPT2), -1] + [int(t) for t in keep]

    for split, name in (('train', 'train'), ('valid', 'val')):
        raw = np.memmap(DATA_DIR / f'{split}_gpt2.bin', dtype=np.uint16, mode='r')
        with open(DATA_DIR / f'{name}.bin', 'wb') as out:
            for i in range(0, len(raw), 50_000_000):
                out.write(gpt2_to_new[raw[i:i + 50_000_000]].tobytes())

    meta = {'vocab_size': vocab_size, 'new_to_gpt2': new_to_gpt2}
    meta_path.write_text(json.dumps(meta))
    return meta


class Tokenizer:
    """GPT-2 tiktoken + mapping to the compact vocabulary."""

    def __init__(self, meta):
        self.new_to_gpt2 = meta['new_to_gpt2']
        self.gpt2_to_new = {g: i for i, g in enumerate(self.new_to_gpt2) if g >= 0}
        self.eot = 0
        self.unk = 1

    def encode(self, text):
        return [self.gpt2_to_new.get(t, self.unk) for t in enc.encode_ordinary(text)]

    def decode(self, ids):
        out = []
        for i in ids:
            if i == self.eot:
                break
            g = self.new_to_gpt2[i]
            if g >= 0:
                out.append(g)
        return enc.decode(out)


def prepare_extra_data(paths, tok, val_frac=0.05):
    """Tokenize your own .txt files with the SAME compact vocab as the model.

    Documents can be separated by a line containing only <|endoftext|> (optional).
    Returns (train_bin, val_bin). Words outside the vocab become <unk>, so the
    printed unk-rate tells you how well the data fits the model's vocabulary.
    """
    extra_dir = DATA_DIR / 'extra'
    extra_dir.mkdir(parents=True, exist_ok=True)
    docs = []
    for p in paths:
        text = Path(p).read_text(encoding='utf-8', errors='ignore')
        docs += [d.strip() for d in text.split('<|endoftext|>') if d.strip()]
    ids = []
    for d in docs:
        ids += [tok.eot] + tok.encode(d)
    arr = np.array(ids, dtype=np.uint16)
    unk_rate = (arr == tok.unk).mean() * 100
    n_val = max(int(len(arr) * val_frac), 257)  # at least one block for validation
    train_bin, val_bin = extra_dir / 'train.bin', extra_dir / 'val.bin'
    arr[:len(arr) - n_val].tofile(train_bin)
    arr[len(arr) - n_val:].tofile(val_bin)
    print(f'extra data: {len(docs):,} docs, {len(arr):,} tokens, unk rate {unk_rate:.2f}%')
    if unk_rate > 1.0:
        print('  warning: >1% unknown tokens - this text uses many words outside the '
              "model's vocabulary; it will learn those as <unk>.")
    return train_bin, val_bin


class MixedLoader:
    """Each batch comes from loader i with probability weights[i]."""

    def __init__(self, loaders, weights):
        self.loaders, self.weights = loaders, np.array(weights) / sum(weights)
        self.B, self.T = loaders[0].B, loaders[0].T

    def next_batch(self):
        return self.loaders[np.random.choice(len(self.loaders), p=self.weights)].next_batch()


class DataLoaderLite:
    """Random windows from a uint16 memmap (no need to hold 1GB in RAM)."""

    def __init__(self, path, B, T, device):
        self.data = np.memmap(path, dtype=np.uint16, mode='r')
        self.B, self.T, self.device = B, T, device
        print(f'{path.name}: {len(self.data):,} tokens')

    def next_batch(self):
        ix = np.random.randint(0, len(self.data) - self.T - 1, size=self.B)
        buf = np.stack([self.data[i:i + self.T + 1] for i in ix]).astype(np.int64)
        x = torch.from_numpy(buf[:, :-1])
        y = torch.from_numpy(buf[:, 1:])
        if self.device == 'cuda':
            return x.pin_memory().to(self.device, non_blocking=True), \
                   y.pin_memory().to(self.device, non_blocking=True)
        return x.to(self.device), y.to(self.device)


# ============================================================================
# Training
# ============================================================================

def get_lr(it, max_lr, min_lr, warmup_steps, max_steps):
    if it < warmup_steps:
        return max_lr * (it + 1) / warmup_steps
    if it > max_steps:
        return min_lr
    ratio = (it - warmup_steps) / max(1, max_steps - warmup_steps)
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * ratio)) * (max_lr - min_lr)


@torch.no_grad()
def estimate_val_loss(model, loader, steps, ctx):
    model.eval()
    losses = []
    for _ in range(steps):
        x, y = loader.next_batch()
        with ctx:
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def sample(model, tok, prompts, device, ctx, max_new_tokens=200):
    model.eval()
    texts = []
    for p in prompts:
        idx = torch.tensor([[tok.eot] + tok.encode(p)], dtype=torch.long, device=device)
        with ctx:
            out = model.generate(idx, max_new_tokens, stop_token=tok.eot, ban_tokens=(tok.unk,))
        texts.append(p + tok.decode(out[0, idx.size(1):].tolist()))
    model.train()
    return texts


PROMPTS = [
    'Once upon a time',
    'Lily and her brother went to the park. They',
    'The little dog was sad because',
]


def main():
    import sys
    sys.stdout.reconfigure(line_buffering=True)  # so `nohup ... > train.log` updates live
    ap = argparse.ArgumentParser()
    ap.add_argument('--max_steps', type=int, default=15000)
    ap.add_argument('--batch_size', type=int, default=64)       # micro batch
    ap.add_argument('--grad_accum', type=int, default=2)        # 64*2*256 = 32k tokens/step
    ap.add_argument('--lr', type=float, default=None,
                    help='default 1e-3 from scratch, 3e-4 when --resume')
    ap.add_argument('--resume', action='store_true',
                    help='continue training from out/basic_english/last.pt (or best.pt)')
    ap.add_argument('--extra_data', type=str, nargs='+', default=None,
                    help='your own .txt file(s) to train on, mixed with TinyStories')
    ap.add_argument('--extra_ratio', type=float, default=0.5,
                    help='fraction of batches taken from --extra_data (rest = TinyStories, '
                         'keeps the model from forgetting its grammar)')
    ap.add_argument('--vocab_size', type=int, default=8192)
    ap.add_argument('--n_layer', type=int, default=8)
    ap.add_argument('--n_head', type=int, default=8)
    ap.add_argument('--n_embd', type=int, default=384)
    ap.add_argument('--block_size', type=int, default=256)
    ap.add_argument('--eval_interval', type=int, default=500)
    ap.add_argument('--no_compile', action='store_true')
    ap.add_argument('--sample', type=str, default=None,
                    help='skip training; load the checkpoint and continue this prompt')
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else (
        'mps' if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available() else 'cpu')
    print(f'using device: {device}')
    torch.manual_seed(1337)
    np.random.seed(1337)
    torch.set_float32_matmul_precision('high')
    use_bf16 = device == 'cuda' and torch.cuda.is_bf16_supported()
    ctx = torch.autocast(device_type='cuda', dtype=torch.bfloat16) if use_bf16 \
        else torch.autocast(device_type='cpu', enabled=False)

    ckpt_path = OUT_DIR / 'best.pt'

    # ---- generation only ----
    if args.sample is not None:
        ckpt = torch.load(ckpt_path, map_location=device)
        model = GPT(GPTConfig(**ckpt['config'])).to(device)
        model.load_state_dict(ckpt['model'])
        tok = Tokenizer(ckpt['vocab'])
        for i in range(3):
            print(f'--- sample {i + 1} ---')
            print(sample(model, tok, [args.sample], device, ctx)[0])
        return

    # ---- resume? (model size + vocab come from the checkpoint, not the CLI) ----
    resume_ckpt = None
    if args.resume:
        path = OUT_DIR / 'last.pt' if (OUT_DIR / 'last.pt').exists() else ckpt_path
        resume_ckpt = torch.load(path, map_location=device)
        print(f"resuming from {path.name} (step {resume_ckpt['step']}, "
              f"val loss {resume_ckpt['val_loss']:.4f})")
    if args.lr is None:
        args.lr = 3e-4 if args.resume else 1e-3

    # ---- data ----
    meta = resume_ckpt['vocab'] if resume_ckpt else prepare_data(args.vocab_size)
    if resume_ckpt and not (DATA_DIR / 'train.bin').exists():
        prepare_data(meta['vocab_size'])
    tok = Tokenizer(meta)
    if resume_ckpt:
        config = GPTConfig(**resume_ckpt['config'])
    else:
        config = GPTConfig(block_size=args.block_size, vocab_size=args.vocab_size,
                           n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd)
    B, T = args.batch_size, config.block_size
    train_loader = DataLoaderLite(DATA_DIR / 'train.bin', B, T, device)
    val_loaders = {'tinystories': DataLoaderLite(DATA_DIR / 'val.bin', B, T, device)}
    if args.extra_data:
        extra_train, extra_val = prepare_extra_data(args.extra_data, tok)
        train_loader = MixedLoader(
            [DataLoaderLite(extra_train, B, T, device), train_loader],
            [args.extra_ratio, 1 - args.extra_ratio])
        val_loaders['extra'] = DataLoaderLite(extra_val, B, T, device)

    # ---- model ----
    model = GPT(config).to(device)
    if resume_ckpt:
        model.load_state_dict(resume_ckpt['model'])
    print(f'model parameters: {model.num_params() / 1e6:.2f}M')
    raw_model = model
    if device == 'cuda' and not args.no_compile:
        import shutil
        if shutil.which(os.environ.get('CC', 'cc')) or shutil.which('gcc'):
            model = torch.compile(model)
        else:
            print('no C compiler found -> skipping torch.compile '
                  '(install with: sudo apt install build-essential, for ~1.5x speed)')

    optimizer = raw_model.configure_optimizers(weight_decay=0.1, learning_rate=args.lr,
                                               device_type=device)
    if resume_ckpt and 'optimizer' in resume_ckpt:
        optimizer.load_state_dict(resume_ckpt['optimizer'])
    max_lr, min_lr = args.lr, args.lr * 0.1
    warmup = min(500, args.max_steps // 10)
    step0 = resume_ckpt['step'] if resume_ckpt else 0  # only used for logging/checkpoints

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log = open(OUT_DIR / 'train_log.csv', 'a' if resume_ckpt else 'w')
    if not resume_ckpt:
        log.write('step,train_loss,val_loss,lr\n')
    # with new data the old best val loss isn't comparable, so start fresh then
    best_val = resume_ckpt['val_loss'] if (resume_ckpt and not args.extra_data) else float('inf')
    tokens_per_step = args.batch_size * args.grad_accum * T

    for step in range(args.max_steps + 1):
        last = step == args.max_steps

        # ---- eval + checkpoint + samples ----
        if step % args.eval_interval == 0 or last:
            losses = {k: estimate_val_loss(model, v, 20, ctx) for k, v in val_loaders.items()}
            val_loss = sum(losses.values()) / len(losses)
            print(f'step {step0 + step} | val loss ' +
                  ' | '.join(f'{k} {v:.4f}' for k, v in losses.items()))
            log.write(f'{step0 + step},,{val_loss:.4f},\n'); log.flush()
            state = {'model': raw_model.state_dict(), 'optimizer': optimizer.state_dict(),
                     'config': asdict(config), 'vocab': meta, 'step': step0 + step,
                     'val_loss': val_loss}
            torch.save(state, OUT_DIR / 'last.pt')
            if val_loss < best_val:
                best_val = val_loss
                torch.save(state, ckpt_path)
            if step > 0:
                for t in sample(raw_model, tok, PROMPTS[:1], device, ctx, 100):
                    print('  >', t.replace('\n', ' '))
        if last:
            break

        # ---- train step ----
        t0 = time.time()
        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0.0
        for _ in range(args.grad_accum):
            x, y = train_loader.next_batch()
            with ctx:
                _, loss = model(x, y)
            loss = loss / args.grad_accum
            loss_accum += loss.detach()
            loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        lr = get_lr(step, max_lr, min_lr, warmup, args.max_steps)
        for g in optimizer.param_groups:
            g['lr'] = lr
        optimizer.step()
        if device == 'cuda':
            torch.cuda.synchronize()
        dt = time.time() - t0
        if step % 50 == 0:
            print(f'step {step0 + step:5d} | loss {loss_accum.item():.4f} | lr {lr:.2e} | '
                  f'norm {norm:.3f} | {dt * 1000:.0f}ms | {tokens_per_step / dt:,.0f} tok/s')
            log.write(f'{step0 + step},{loss_accum.item():.4f},,{lr:.3e}\n')

    log.close()
    print(f'\nbest val loss {best_val:.4f}, checkpoint: {ckpt_path}')

    # ---- final samples from the best checkpoint ----
    ckpt = torch.load(ckpt_path, map_location=device)
    raw_model.load_state_dict(ckpt['model'])
    texts = sample(raw_model, tok, PROMPTS, device, ctx)
    with open(OUT_DIR / 'samples.txt', 'w') as f:
        for t in texts:
            print('\n>>>', t)
            f.write(t + '\n\n' + '=' * 60 + '\n\n')


if __name__ == '__main__':
    main()
