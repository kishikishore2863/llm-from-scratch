"""Module 2 - Tokenization: character tokenizer and our own byte-level BPE.

    python tokenizer.py --corpus tinystories --tokenizer char
    python tokenizer.py --corpus tinystories --tokenizer bpe4096

Both tokenizers are *trained on the train split only* and then encode train/val/test into
uint16 token files: data/<corpus>/<tokenizer>/{train,val,test}.bin + tokenizer.json + meta.json.

BPE ("from scratch")
  * training (learning the merges) is our own code below, with incremental pair counts;
  * encoding rule: within each pre-tokenised chunk, repeatedly merge the adjacent pair whose
    concatenated bytes have the lowest rank (the byte-level BPE rule used by GPT-2);
  * `encode_reference` is a pure-Python implementation of that rule; tiktoken is used only as a
    fast Rust engine for *our* learned ranks, and tests/test_v5.py checks both agree.
"""
import argparse
import heapq
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import regex

from prepare_data import DATA_ROOT, EOT, read_json, sha256_file, write_json

GPT2_PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


# ----------------------------------------------------------------------------- character tokenizer

class CharTokenizer:
    kind = 'char'

    def __init__(self, chars):
        self.chars = list(chars)
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.eot_id = len(self.chars)
        self.vocab_size = len(self.chars) + 1

    @classmethod
    def train(cls, text):
        return cls(sorted(set(text.replace(EOT, ''))))

    def encode(self, text):
        ids = []
        for k, part in enumerate(text.split(EOT)):
            if k:
                ids.append(self.eot_id)
            ids.extend(self.stoi[c] for c in part if c in self.stoi)   # unseen chars are dropped
        return ids

    def encode_corpus(self, text):
        lut = np.full(256, -1, dtype=np.int32)
        for c, i in self.stoi.items():
            if ord(c) < 256:
                lut[ord(c)] = i
        sep = '\x03'
        raw = np.frombuffer(text.replace(EOT, sep).encode('latin-1', errors='replace'), dtype=np.uint8)
        lut[ord(sep)] = self.eot_id
        ids = lut[raw]
        return ids[ids >= 0].astype(np.uint16)

    def decode(self, ids):
        return ''.join(self.chars[i] if i < len(self.chars) else EOT for i in ids)

    def token_char_lengths(self):
        return np.ones(self.vocab_size, dtype=np.int64)          # EOT counts as one boundary char

    def state(self):
        return {'type': 'char', 'chars': ''.join(self.chars)}


# ----------------------------------------------------------------------------- BPE tokenizer

def train_bpe(text, vocab_size, pat=GPT2_PAT, verbose=True):
    """Learns byte-level BPE merges. Returns ranks {bytes: id}; ids 0..255 are the raw bytes.

    vocab_size includes the single special token <|endoftext|>.
    Incremental: only words containing the merged pair are touched each step, and a lazy
    max-heap picks the most frequent pair (ties broken by the smaller pair, deterministically).
    """
    assert vocab_size > 257
    ranks = {bytes([i]): i for i in range(256)}
    vocab = {i: bytes([i]) for i in range(256)}
    word_counts = Counter(regex.findall(pat, text))
    words = [list(w.encode('utf-8')) for w in word_counts]
    counts = list(word_counts.values())

    pair_counts = defaultdict(int)
    where = defaultdict(set)
    for wi, w in enumerate(words):
        for p in zip(w, w[1:]):
            pair_counts[p] += counts[wi]
            where[p].add(wi)
    heap = [(-c, p) for p, c in pair_counts.items()]
    heapq.heapify(heap)

    t0 = time.time()
    while len(ranks) < vocab_size - 1 and heap:
        negc, best = heapq.heappop(heap)
        if pair_counts.get(best, 0) != -negc or negc == 0:
            continue                                              # stale heap entry
        merged = vocab[best[0]] + vocab[best[1]]
        if merged in ranks:
            new_id = ranks[merged]                                # same bytes reached another way
        else:
            new_id = len(ranks)
            ranks[merged] = new_id
            vocab[new_id] = merged
        touched = set()
        for wi in list(where.pop(best, ())):
            w, c = words[wi], counts[wi]
            if len(w) < 2:
                continue
            for p in zip(w, w[1:]):                               # remove this word's old pairs
                pair_counts[p] -= c
                touched.add(p)
            out, i = [], 0
            while i < len(w):
                if i < len(w) - 1 and w[i] == best[0] and w[i + 1] == best[1]:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(w[i])
                    i += 1
            words[wi] = out
            for p in zip(out, out[1:]):                           # add the new pairs
                pair_counts[p] += c
                where[p].add(wi)
                touched.add(p)
        for p in touched:
            c = pair_counts.get(p, 0)
            if c > 0:
                heapq.heappush(heap, (-c, p))
            else:
                pair_counts.pop(p, None)
        pair_counts.pop(best, None)
        if verbose and (len(ranks) - 256) % 500 == 0:
            print(f'  {len(ranks) - 256} merges, last {merged!r} ({-negc:,}x) {time.time() - t0:.0f}s')
    return ranks


class BPETokenizer:
    kind = 'bpe'

    def __init__(self, ranks, pat=GPT2_PAT):
        self.ranks = dict(ranks)
        self.pat = pat
        self._pat_re = regex.compile(pat)
        self.eot_id = len(self.ranks)
        self.vocab_size = len(self.ranks) + 1
        self.vocab = {i: b for b, i in self.ranks.items()}
        self._enc = None

    @classmethod
    def train(cls, text, vocab_size, verbose=True):
        docs = text.replace(EOT, '\n')
        return cls(train_bpe(docs, vocab_size, verbose=verbose))

    # -- reference (pure Python) encoder: defines the encoding rule
    def _encode_chunk(self, chunk):
        parts = [bytes([b]) for b in chunk.encode('utf-8')]
        while len(parts) > 1:
            best_i, best_r = None, None
            for i in range(len(parts) - 1):
                r = self.ranks.get(parts[i] + parts[i + 1])
                if r is not None and (best_r is None or r < best_r):
                    best_i, best_r = i, r
            if best_i is None:
                break
            parts[best_i:best_i + 2] = [parts[best_i] + parts[best_i + 1]]
        return [self.ranks[p] for p in parts]

    def encode_reference(self, text):
        ids = []
        for k, part in enumerate(text.split(EOT)):
            if k:
                ids.append(self.eot_id)
            for chunk in self._pat_re.findall(part):
                ids.extend(self._encode_chunk(chunk))
        return ids

    # -- fast path: tiktoken's Rust BPE loop running *our* ranks
    @property
    def fast(self):
        if self._enc is None:
            import tiktoken
            self._enc = tiktoken.Encoding(name=f'minigpt_bpe_{self.vocab_size}', pat_str=self.pat,
                                          mergeable_ranks=self.ranks, special_tokens={EOT: self.eot_id})
        return self._enc

    def encode(self, text):
        return self.fast.encode(text, allowed_special={EOT})

    def encode_corpus(self, text, batch=10_000):
        docs = text.split(EOT)
        out = []
        for i in range(0, len(docs), batch):
            for ids in self.fast.encode_ordinary_batch(docs[i:i + batch], num_threads=8):
                out.append(np.asarray(ids, dtype=np.uint16))
                out.append(np.array([self.eot_id], dtype=np.uint16))
        if out:
            out.pop()                                             # no trailing separator
        return np.concatenate(out) if out else np.zeros(0, np.uint16)

    def decode(self, ids):
        b = b''.join(self.vocab[i] if i != self.eot_id else EOT.encode() for i in ids)
        return b.decode('utf-8', errors='replace')

    def token_char_lengths(self):
        lens = np.array([len(self.vocab[i]) for i in range(len(self.ranks))] + [1], dtype=np.int64)
        return lens                                               # corpus is ASCII: bytes == chars

    def state(self):
        return {'type': 'bpe', 'pat': self.pat, 'ranks': {k.hex(): v for k, v in self.ranks.items()}}


def tokenizer_from_state(state):
    if state['type'] == 'char':
        return CharTokenizer(state['chars'])
    return BPETokenizer({bytes.fromhex(k): v for k, v in state['ranks'].items()}, state['pat'])


def load_tokenizer(corpus, name):
    return tokenizer_from_state(read_json(DATA_ROOT / corpus / name / 'tokenizer.json'))


# ----------------------------------------------------------------------------- CLI

def build(corpus, name, bpe_train_chars=20_000_000, verbose=True, reuse=None):
    """Trains the tokenizer on the train split(s) only and writes uint16 token files.

    reuse='<corpus>/<tokenizer>' does not train: it encodes with that existing (frozen) tokenizer, so a model
    trained on it can continue training on this corpus (continual pre-training). A frozen char vocabulary
    drops characters it has never seen; '"' is mapped to "'" first so dialogue keeps its quote marks.

    For a multi-source corpus (data_card['sources'], e.g. combined) the BPE sees an equal character budget from
    every source (the whole source if it is smaller), and each source is also written separately as
    <source>_<split>.bin so training can mix them in a chosen ratio.
    """
    src = DATA_ROOT / corpus
    if not (src / 'data_card.json').exists():
        raise FileNotFoundError(f'{src}/data_card.json missing - run prepare_data.py --corpus {corpus} first')
    card = read_json(src / 'data_card.json')
    sources = card.get('sources') or [corpus]

    frozen = tokenizer_from_state(read_json(DATA_ROOT / reuse / 'tokenizer.json')) if reuse else None
    quote_map = frozen is not None and frozen.kind == 'char' and '"' not in frozen.stoi and "'" in frozen.stoi

    def text_of(s, split):
        t = (DATA_ROOT / s / f'{split}.txt').read_text(encoding='utf-8')
        return t.replace('"', "'") if quote_map else t

    out = src / name
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if frozen is not None:
        tok = frozen
        print(f'reusing frozen tokenizer {reuse} (vocab {tok.vocab_size})' + (', " -> \'' if quote_map else ''))
    elif name == 'char':
        tok = CharTokenizer(sorted(set().union(*(set(text_of(s, 'train').replace(EOT, '')) for s in sources))))
    elif name.startswith('bpe'):
        vocab_size = int(name[3:])
        per = bpe_train_chars // len(sources)
        sample = EOT.join(text_of(s, 'train')[:per] for s in sources)
        print(f'training BPE ({vocab_size}) on {len(sample):,} chars of train split(s) {sources}...')
        tok = BPETokenizer.train(sample, vocab_size, verbose=verbose)
    else:
        raise ValueError(f'unknown tokenizer {name!r} (use char or bpe<N>)')
    write_json(out / 'tokenizer.json', tok.state())
    t_train = time.time() - t0

    meta = {'tokenizer': name, 'vocab_size': tok.vocab_size, 'train_seconds': round(t_train, 1),
            **({'reused_from': reuse} if reuse else {}),
            'tokenizer_sha256': sha256_file(out / 'tokenizer.json'), 'splits': {}, 'sources': {}}
    sep = np.array([tok.eot_id], dtype=np.uint16)
    for split in ('train', 'val', 'test'):
        parts = []
        for s in sources:
            ids = tok.encode_corpus(text_of(s, split))
            assert ids.max(initial=0) < tok.vocab_size < 2 ** 16
            if len(sources) > 1:
                ids.tofile(out / f'{s}_{split}.bin')
                chars = read_json(DATA_ROOT / s / 'data_card.json')['splits'][split]['bpc_chars']
                meta['sources'].setdefault(s, {})[split] = {'tokens': int(len(ids)), 'bpc_chars': chars,
                                                           'chars_per_token': round(chars / max(1, len(ids)), 3)}
                print(f'  {s} {split}: {len(ids):,} tokens ({chars / max(1, len(ids)):.2f} chars/token)')
            parts += [ids, sep]
        ids = np.concatenate(parts[:-1])
        ids.tofile(out / f'{split}.bin')
        chars = card['splits'][split]['bpc_chars']
        meta['splits'][split] = {'tokens': int(len(ids)), 'bpc_chars': chars,
                                 'chars_per_token': round(chars / max(1, len(ids)), 3)}
        print(f'  {split}: {len(ids):,} tokens ({chars / max(1, len(ids)):.2f} chars/token)')
    counts = np.bincount(np.fromfile(out / 'train.bin', dtype=np.uint16), minlength=tok.vocab_size)
    meta['vocab_used_in_train'] = int((counts > 0).sum())
    meta['seconds'] = round(time.time() - t0, 1)
    write_json(out / 'meta.json', meta)
    print(f'{name}: vocab {tok.vocab_size}, wrote {out} ({meta["seconds"]}s)')
    return tok


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--corpus', default='tinystories')
    ap.add_argument('--tokenizer', nargs='+', default=['char', 'bpe4096'], help='char and/or bpe<N>')
    ap.add_argument('--bpe_train_chars', type=int, default=20_000_000)
    ap.add_argument('--reuse', default=None, metavar='CORPUS/TOKENIZER',
                    help='encode with an existing tokenizer instead of training one, e.g. shakespeare/char')
    a = ap.parse_args()
    for name in a.tokenizer:
        build(a.corpus, name, a.bpe_train_chars, reuse=a.reuse)
