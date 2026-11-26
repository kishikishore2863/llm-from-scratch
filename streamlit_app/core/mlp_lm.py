"""03 - MLP character language model, as a reusable module
(code from 03-mlp-language-model/03_mlp_character_lm.ipynb, following Bengio et al. 2003).

context of `block_size` characters -> embedding table C -> tanh hidden layer -> 27 logits.
Added for the dashboard: a train / dev / test split (80/10/10) so progress shows held-out loss.
"""
import random

import torch
import torch.nn.functional as F

from .bigram import load_words, vocab


def build_dataset(words, stoi, block_size):
    X, Y = [], []
    for w in words:
        context = [0] * block_size
        for ch in w + '.':
            ix = stoi[ch]
            X.append(context)
            Y.append(ix)
            context = context[1:] + [ix]
    return torch.tensor(X), torch.tensor(Y)


def splits(block_size, seed=42):
    words = load_words()
    stoi, itos = vocab(words)
    words = words[:]
    random.Random(seed).shuffle(words)
    n1, n2 = int(0.8 * len(words)), int(0.9 * len(words))
    return {
        'train': build_dataset(words[:n1], stoi, block_size),
        'dev': build_dataset(words[n1:n2], stoi, block_size),
        'test': build_dataset(words[n2:], stoi, block_size),
    }, stoi, itos


def init_params(block_size, n_embd, n_hidden, seed=2147483647):
    g = torch.Generator().manual_seed(seed)
    C = torch.randn((27, n_embd), generator=g)
    W1 = torch.randn((block_size * n_embd, n_hidden), generator=g)
    b1 = torch.randn(n_hidden, generator=g)
    W2 = torch.randn((n_hidden, 27), generator=g)
    b2 = torch.randn(27, generator=g)
    params = [C, W1, b1, W2, b2]
    for p in params:
        p.requires_grad = True
    return params


def forward(params, X):
    C, W1, b1, W2, b2 = params
    emb = C[X]                                               # (N, block_size, n_embd)
    h = torch.tanh(emb.view(emb.shape[0], -1) @ W1 + b1)
    return h @ W2 + b2


@torch.no_grad()
def split_loss(params, X, Y):
    return F.cross_entropy(forward(params, X), Y).item()


def train(params, data, steps, lr, lr_decay_at=None, batch_size=32, eval_every=500, seed=0):
    """Mini-batch SGD from the notebook. Yields dicts with step, lr, batch loss (+ dev loss on evals)."""
    Xtr, Ytr = data['train']
    g = torch.Generator().manual_seed(seed)
    for i in range(steps):
        ix = torch.randint(0, Xtr.shape[0], (batch_size,), generator=g)
        loss = F.cross_entropy(forward(params, Xtr[ix]), Ytr[ix])
        for p in params:
            p.grad = None
        loss.backward()
        cur_lr = lr if (lr_decay_at is None or i < lr_decay_at) else lr / 10
        for p in params:
            p.data += -cur_lr * p.grad
        row = {'step': i, 'lr': cur_lr, 'batch_loss': loss.item()}
        if i % eval_every == 0 or i == steps - 1:
            row['train_loss'] = split_loss(params, *data['train'])
            row['dev_loss'] = split_loss(params, *data['dev'])
        yield row


def lr_search(block_size, n_embd, n_hidden, data, steps=1000, seed=2147483647):
    """The notebook's learning-rate search: lr goes from 1e-3 to 1 exponentially over `steps`."""
    params = init_params(block_size, n_embd, n_hidden, seed)
    lrs = 10 ** torch.linspace(-3, 0, steps)
    Xtr, Ytr = data['train']
    g = torch.Generator().manual_seed(seed)
    out = []
    for i in range(steps):
        ix = torch.randint(0, Xtr.shape[0], (32,), generator=g)
        loss = F.cross_entropy(forward(params, Xtr[ix]), Ytr[ix])
        for p in params:
            p.grad = None
        loss.backward()
        for p in params:
            p.data += -lrs[i].item() * p.grad
        out.append((lrs[i].item(), loss.item()))
    return out


@torch.no_grad()
def sample_names(params, itos, block_size, n=10, seed=2147483647, temperature=1.0):
    g = torch.Generator().manual_seed(seed)
    names = []
    for _ in range(n):
        context, out = [0] * block_size, []
        while len(out) < 30:
            logits = forward(params, torch.tensor([context])) / temperature
            ix = torch.multinomial(F.softmax(logits, dim=1), num_samples=1, generator=g).item()
            if ix == 0:
                break
            out.append(itos[ix])
            context = context[1:] + [ix]
        names.append(''.join(out))
    return names
