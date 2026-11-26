"""Module 3 - Models: MiniGPT (decoder-only Transformer) + bigram and LSTM baselines.

Everything a GPT is made of is written here: token + learned positional embeddings, causal
multi-head self-attention (masking, scaling, softmax, head split/merge), GELU feed-forward,
pre-LayerNorm residual blocks, final LayerNorm and a weight-tied output projection.
Only generic PyTorch primitives are used (nn.Linear, nn.Embedding, nn.LayerNorm, autograd).

attn_impl="manual" computes attention explicitly; attn_impl="sdpa" calls PyTorch's fused
scaled_dot_product_attention kernel for speed. tests/test_v5.py checks they agree.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F


@dataclass
class ModelConfig:
    model_type: str = 'gpt'        # gpt | lstm | bigram
    vocab_size: int = 4097
    block_size: int = 256          # context length
    n_layer: int = 5
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.1
    bias: bool = True
    attn_impl: str = 'sdpa'        # sdpa | manual


# ----------------------------------------------------------------------------- Transformer

class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head, self.n_embd, self.dropout, self.impl = cfg.n_head, cfg.n_embd, cfg.dropout, cfg.attn_impl
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)   # Q, K, V in one matmul
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.c_proj.RESIDUAL = True
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)
        self.register_buffer('mask', torch.tril(torch.ones(cfg.block_size, cfg.block_size, dtype=torch.bool))
                             .view(1, 1, cfg.block_size, cfg.block_size), persistent=False)

    def forward(self, x):
        B, T, C = x.shape
        hs = C // self.n_head
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        q, k, v = (t.view(B, T, self.n_head, hs).transpose(1, 2) for t in (q, k, v))   # (B, nh, T, hs)
        if self.impl == 'manual':
            att = (q @ k.transpose(-2, -1)) / math.sqrt(hs)                         # (B, nh, T, T)
            att = att.masked_fill(~self.mask[:, :, :T, :T], float('-inf'))          # no peeking ahead
            att = self.attn_drop(F.softmax(att, dim=-1))
            y = att @ v
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                               dropout_p=self.dropout if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(B, T, C)                            # merge heads
        return self.resid_drop(self.c_proj(y))


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=cfg.bias)
        self.proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.proj.RESIDUAL = True
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.proj(F.gelu(self.fc(x), approximate='tanh')))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.mlp = FeedForward(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))      # pre-norm residual
        x = x + self.mlp(self.ln_2(x))
        return x


class LMBase(nn.Module):
    """Shared: loss, parameter counting, optimiser groups, sampling."""

    def loss(self, logits, targets):
        return F.cross_entropy(logits.view(-1, logits.size(-1)).float(), targets.view(-1))

    def num_params(self, non_embedding=False):
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= sum(m.weight.numel() for m in self.modules() if isinstance(m, nn.Embedding))
        return n

    def configure_optimizer(self, weight_decay, lr, betas, device_type):
        params = [p for p in self.parameters() if p.requires_grad]
        groups = [{'params': [p for p in params if p.dim() >= 2], 'weight_decay': weight_decay},
                  {'params': [p for p in params if p.dim() < 2], 'weight_decay': 0.0}]
        return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=1e-8, fused=device_type == 'cuda')

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=None, top_p=None, stop_id=None):
        """Autoregressive decoding. temperature 0 = greedy; else temperature + optional top-k / top-p."""
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.cfg.block_size:])
            next_id = sample_next(logits[:, -1, :].float(), temperature, top_k, top_p)
            idx = torch.cat((idx, next_id), dim=1)
            if stop_id is not None and (next_id == stop_id).all():
                break
        return idx


def sample_next(logits, temperature=0.8, top_k=None, top_p=None):
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)
    logits = logits / temperature
    if top_k:
        kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, [-1]]
        logits = logits.masked_fill(logits < kth, float('-inf'))
    if top_p is not None and top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        remove = (probs.cumsum(dim=-1) - probs) >= top_p        # keep smallest prefix with mass >= p
        sorted_logits = sorted_logits.masked_fill(remove, float('-inf'))
        logits = torch.full_like(logits, float('-inf')).scatter(1, sorted_idx, sorted_logits)
    return torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)


class GPT(LMBase):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.wpe = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.wte.weight = self.lm_head.weight                      # weight tying (GPT-2)
        self.apply(self._init)

    def _init(self, m):
        # GPT-2 init: N(0, 0.02); residual output projections scaled by 1/sqrt(2 * n_layer)
        if isinstance(m, nn.Linear):
            std = 0.02 * ((2 * self.cfg.n_layer) ** -0.5 if getattr(m, 'RESIDUAL', False) else 1.0)
            nn.init.normal_(m.weight, 0.0, std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def num_params(self, non_embedding=False):
        n = sum(p.numel() for p in self.parameters())             # tied weight counted once
        return n - (self.wte.weight.numel() + self.wpe.weight.numel()) if non_embedding else n

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.cfg.block_size, f'sequence length {T} > context {self.cfg.block_size}'
        x = self.drop(self.wte(idx) + self.wpe(torch.arange(T, device=idx.device)))
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))
        return logits, (self.loss(logits, targets) if targets is not None else None)


# ----------------------------------------------------------------------------- baselines

class BigramLM(LMBase):
    """Next token depends only on the current token: a learnable V x V logit table
    (the neural equivalent of the count-based bigram model from 02-makemore)."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.table = nn.Embedding(cfg.vocab_size, cfg.vocab_size)
        nn.init.zeros_(self.table.weight)

    def num_params(self, non_embedding=False):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None):
        logits = self.table(idx)
        return logits, (self.loss(logits, targets) if targets is not None else None)


class LSTMLM(LMBase):
    """Recurrent baseline: embedding -> n_layer LSTM (hidden n_embd) -> tied output layer."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.lstm = nn.LSTM(cfg.n_embd, cfg.n_embd, num_layers=cfg.n_layer, batch_first=True,
                            dropout=cfg.dropout if cfg.n_layer > 1 else 0.0)
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.wte.weight = self.lm_head.weight
        nn.init.normal_(self.wte.weight, 0.0, 0.02)

    def num_params(self, non_embedding=False):
        n = sum(p.numel() for p in self.parameters())
        return n - self.wte.weight.numel() if non_embedding else n

    def forward(self, idx, targets=None):
        x, _ = self.lstm(self.drop(self.wte(idx)))
        logits = self.lm_head(self.ln_f(self.drop(x)))
        return logits, (self.loss(logits, targets) if targets is not None else None)


MODELS = {'gpt': GPT, 'lstm': LSTMLM, 'bigram': BigramLM}


def build_model(cfg):
    return MODELS[cfg.model_type](cfg)

