"""Train a byte-level BPE vocab on your own dataset and wrap it in a tiktoken.Encoding.

tiktoken itself only *encodes/decodes* with a given set of merges, it can't learn them.
So we learn the merges here (same algorithm GPT-2 uses) and hand them to tiktoken,
which then gives you its fast Rust encoder with your own vocabulary.
"""
import json
from collections import Counter
from pathlib import Path

import regex
import tiktoken

# GPT-2 pre-tokenization regex (splits text into words/numbers/punct/whitespace chunks)
GPT2_PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
EOT = "<|endoftext|>"


def _merge(ids, pair, new_id):
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def train_bpe(text, vocab_size, pat_str=GPT2_PAT, verbose=True):
    """Learn merges from `text`. Returns mergeable_ranks: {bytes: token_id}.

    vocab_size is the FINAL size including the 1 special token (<|endoftext|>).
    """
    n_special = 1
    assert vocab_size > 256 + n_special, "vocab_size must be > 257"

    ranks = {bytes([i]): i for i in range(256)}  # base vocab: all 256 bytes
    inv = {i: bytes([i]) for i in range(256)}

    # Count unique pre-tokenized chunks once -> training cost depends on unique words, not file size
    chunk_counts = Counter(regex.findall(pat_str, text))
    words = [[list(chunk.encode("utf-8")), c] for chunk, c in chunk_counts.items()]

    while len(ranks) < vocab_size - n_special:
        pairs = Counter()
        for ids, c in words:
            for a, b in zip(ids, ids[1:]):
                pairs[(a, b)] += c
        if not pairs:
            break  # nothing left to merge
        best = max(pairs, key=lambda p: (pairs[p], p))  # most frequent pair (deterministic ties)

        merged_bytes = inv[best[0]] + inv[best[1]]
        if merged_bytes in ranks:  # same bytes reachable via another pair; reuse its id
            new_id = ranks[merged_bytes]
        else:
            new_id = len(ranks)
            ranks[merged_bytes] = new_id
            inv[new_id] = merged_bytes
            if verbose and (new_id - 256) % 100 == 0:
                print(f"  merge {new_id - 255}: {merged_bytes!r} (count={pairs[best]})")

        for w in words:
            if len(w[0]) > 1:
                w[0] = _merge(w[0], best, new_id)

    return ranks


def build_encoding(ranks, name="shakespeare_bpe", pat_str=GPT2_PAT):
    return tiktoken.Encoding(
        name=name,
        pat_str=pat_str,
        mergeable_ranks=ranks,
        special_tokens={EOT: len(ranks)},
    )


def save_ranks(ranks, path, pat_str=GPT2_PAT):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"pat_str": pat_str, "ranks": {k.hex(): v for k, v in ranks.items()}}, f)


def load_ranks(path):
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    return {bytes.fromhex(k): v for k, v in d["ranks"].items()}, d["pat_str"]


def get_tokenizer(text_path, vocab_size, cache_path):
    """Load cached vocab if it matches vocab_size, otherwise train on the dataset and cache it."""
    cache_path = Path(cache_path)
    if cache_path.exists():
        ranks, pat = load_ranks(cache_path)
        if len(ranks) + 1 == vocab_size:
            print(f"loaded tokenizer from {cache_path} (vocab_size={vocab_size})")
            return build_encoding(ranks, pat_str=pat)
        print("cached vocab size differs from VOCAB_SIZE, retraining...")

    print(f"training BPE tokenizer on {text_path} (vocab_size={vocab_size})...")
    with open(text_path, "r", encoding="utf-8") as f:
        text = f.read()
    ranks = train_bpe(text, vocab_size)
    save_ranks(ranks, cache_path)
    return build_encoding(ranks)