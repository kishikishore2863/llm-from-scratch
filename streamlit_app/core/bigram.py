"""02 - makemore bigram, as a reusable module (code from 02-makemore-bigram/02_makemore_bigram.ipynb).

Two versions of the same model:
  * counting: N[i, j] = how often character j follows character i, normalised into probabilities
  * neural:   one-hot(x) @ W -> softmax, W trained by gradient descent on the average NLL
"""
from pathlib import Path

import torch
import torch.nn.functional as F

NAMES_PATH = Path(__file__).resolve().parents[2] / 'data' / 'names.txt'
NAMES_URL = 'https://raw.githubusercontent.com/karpathy/makemore/master/names.txt'


def load_words():
    if not NAMES_PATH.exists():
        import urllib.request
        NAMES_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(NAMES_URL, NAMES_PATH)
    return NAMES_PATH.read_text().splitlines()


def vocab(words):
    chars = sorted(set(''.join(words)))
    stoi = {s: i + 1 for i, s in enumerate(chars)}
    stoi['.'] = 0
    itos = {i: s for s, i in stoi.items()}
    return stoi, itos


def count_matrix(words, stoi):
    N = torch.zeros((27, 27), dtype=torch.int32)
    for w in words:
        chs = ['.'] + list(w) + ['.']
        for ch1, ch2 in zip(chs, chs[1:]):
            N[stoi[ch1], stoi[ch2]] += 1
    return N


def count_probs(N, smoothing=1):
    P = (N + smoothing).float()
    return P / P.sum(1, keepdim=True)


def bigram_dataset(words, stoi):
    xs, ys = [], []
    for w in words:
        chs = ['.'] + list(w) + ['.']
        for ch1, ch2 in zip(chs, chs[1:]):
            xs.append(stoi[ch1])
            ys.append(stoi[ch2])
    return torch.tensor(xs), torch.tensor(ys)


def nll(P, xs, ys):
    """Average negative log-likelihood of the bigrams (xs -> ys) under probability table P."""
    return -P[xs, ys].log().mean().item()


def train_neural(xs, ys, steps=100, lr=50.0, reg=0.01, seed=2147483647):
    """Neural bigram from the notebook. Yields (step, loss, W) every step."""
    g = torch.Generator().manual_seed(seed)
    W = torch.randn((27, 27), generator=g, requires_grad=True)
    xenc = F.one_hot(xs, num_classes=27).float()
    for i in range(steps):
        logits = xenc @ W                                  # predict log-counts
        counts = logits.exp()                              # counts, equivalent to N
        probs = counts / counts.sum(1, keepdims=True)
        loss = -probs[torch.arange(ys.shape[0]), ys].log().mean() + reg * (W ** 2).mean()
        W.grad = None
        loss.backward()
        W.data += -lr * W.grad
        yield i, loss.item(), W


def probs_from_W(W):
    return F.softmax(W.detach(), dim=1)


def sample_names(P, itos, n=10, seed=2147483647):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        ix, name = 0, []
        while True:
            ix = torch.multinomial(P[ix], num_samples=1, replacement=True, generator=g).item()
            if ix == 0:
                break
            name.append(itos[ix])
        out.append(''.join(name))
    return out
