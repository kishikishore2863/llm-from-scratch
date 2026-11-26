"""Module 1 - Dataset management: collect -> clean -> deduplicate -> split -> leakage audit.

    python prepare_data.py --corpus tinystories                 # principal corpus (default 200M chars)
    python prepare_data.py --corpus shakespeare                 # prototype corpus

Writes data/<corpus>/{train,val,test}.txt (documents separated by <|endoftext|>),
data/<corpus>/train_13grams.npy (for the memorisation audit) and data/<corpus>/data_card.json.

Split policy: every *document* is assigned to train/val/test by a hash of its normalised text,
so one story can never appear in two splits, and exact duplicates are removed before that.
Val/test documents whose 13-grams are mostly found in train (near-duplicates) are dropped.
"""
import argparse
import hashlib
import json
import re
import time
import unicodedata
import urllib.request
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / 'data'
EOT = '<|endoftext|>'          # document separator in every corpus file


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2), encoding='utf-8')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def stable_hash(text):
    """Deterministic across processes (Python's hash() is salted per process)."""
    return hashlib.sha1(text.encode('utf-8')).hexdigest()


# ----------------------------------------------------------------------------- word 13-grams (leakage / memorisation)

NGRAM_N = 13          # GPT-3-style contamination check uses 13-gram overlap
WORD_RE = re.compile(r"[a-z0-9']+|[^a-z0-9'\s]")
FNV_PRIME = np.uint64(1099511628211)  # FNV prime, used as polynomial base for the rolling hash


class NgramHasher:
    """Hashes word 13-grams to uint64 so that train/val/test/generation overlap can be
    measured with sorted numpy arrays instead of huge Python sets."""

    def __init__(self, n=NGRAM_N):
        self.n = n
        self._cache = {}

    def _word_ids(self, text):
        cache = self._cache
        out = []
        for w in WORD_RE.findall(text.lower()):
            h = cache.get(w)
            if h is None:
                h = cache[w] = zlib.crc32(w.encode()) + 1   # +1 so 0 is free as a separator
            out.append(h)
        return out

    def hashes(self, docs):
        """uint64 hashes of every word n-gram fully inside one document (no cross-doc n-grams)."""
        ids = []
        for d in docs:
            ids.extend(self._word_ids(d))
            ids.append(0)
        if not ids:
            return np.zeros(0, dtype=np.uint64)
        a = np.asarray(ids, dtype=np.uint64)
        n = self.n
        if len(a) < n:
            return np.zeros(0, dtype=np.uint64)
        m = len(a) - n + 1
        h = np.zeros(m, dtype=np.uint64)
        with np.errstate(over='ignore'):
            for j in range(n):
                h = h * FNV_PRIME + a[j:j + m]
        sep = (a == 0).astype(np.int32)
        csum = np.concatenate([[0], np.cumsum(sep)])
        valid = (csum[n:n + m] - csum[:m]) == 0        # window contains no separator
        return h[valid]

    def per_doc_hashes(self, doc):
        return self.hashes([doc])


def overlap_fraction(query_hashes, sorted_reference):
    """Fraction of query n-grams present in the (sorted, unique) reference array."""
    if len(query_hashes) == 0 or len(sorted_reference) == 0:
        return 0.0
    idx = np.searchsorted(sorted_reference, query_hashes)
    idx[idx == len(sorted_reference)] = 0
    return float((sorted_reference[idx] == query_hashes).mean())


# ----------------------------------------------------------------------------- corpora

CORPORA = {
    'tinystories': {
        'name': 'TinyStories V2 (GPT-4 generated subset)',
        'source': 'https://huggingface.co/datasets/roneneldan/TinyStories',
        'files': ['TinyStoriesV2-GPT4-train.txt', 'TinyStoriesV2-GPT4-valid.txt'],
        'license': 'CDLA-Sharing-1.0',
        'domain': "Short English children's stories using a ~3-4 year-old's vocabulary, "
                  'synthetic (written by GPT-4).',
        'citation': 'R. Eldan and Y. Li, "TinyStories: How Small Can Language Models Be and Still '
                    'Speak Coherent English?", arXiv:2305.07759, 2023.',
    },
    'combined': {
        'name': 'Tiny Shakespeare + TinyStories',
        'source': 'built from data/shakespeare and data/tinystories (each cleaned and split on its own)',
        'license': 'Tiny Shakespeare: public domain; TinyStories: CDLA-Sharing-1.0',
        'domain': "Two styles in one model: early-modern English drama and simple children's stories.",
    },
    'shakespeare': {
        'name': 'Tiny Shakespeare',
        'source': 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt',
        'license': 'Public domain (works of W. Shakespeare); compiled by A. Karpathy for char-rnn',
        'domain': 'Early-modern English drama (prototype corpus only).',
    },
}

# normalisation: typographic punctuation -> ASCII so the character vocabulary stays small
PUNCT_MAP = str.maketrans({
    '‘': "'", '’': "'", '‚': "'", '‛': "'", '′': "'",
    '“': '"', '”': '"', '„': '"', '″': '"',
    '–': '-', '—': '-', '―': '-', '−': '-', ' ': ' ', '\t': ' ',
})
ALLOWED = set(chr(c) for c in range(32, 127)) | {'\n'}
MOJIBAKE = ('â€', 'Ã', '�')   # UTF-8 decoded as cp1252, replacement char


def clean_doc(text, min_chars):
    """Returns (clean_text, None) or (None, reason)."""
    if any(m in text for m in MOJIBAKE):
        return None, 'mojibake'
    t = unicodedata.normalize('NFKC', text).translate(PUNCT_MAP).replace('\r\n', '\n').replace('\r', '\n')
    t = '\n'.join(re.sub(r' {2,}', ' ', line).strip() for line in t.split('\n'))
    t = re.sub(r'\n{3,}', '\n\n', t).strip()
    if len(t) < min_chars:
        return None, 'too_short'
    if not set(t) <= ALLOWED:
        return None, 'non_ascii'
    return t, None


def dedup_key(text):
    return stable_hash(re.sub(r'\s+', ' ', text.lower()).strip())


def split_of(key, val_frac, test_frac):
    r = int(key[:8], 16) / 0xFFFFFFFF
    return 'test' if r < test_frac else 'val' if r < test_frac + val_frac else 'train'


def iter_tinystories(max_chars):
    from huggingface_hub import hf_hub_download
    total = 0
    for fname in CORPORA['tinystories']['files']:
        path = hf_hub_download('roneneldan/TinyStories', fname, repo_type='dataset')
        buf = ''
        with open(path, 'r', encoding='utf-8', errors='replace') as f:
            while True:
                chunk = f.read(1 << 22)
                if not chunk:
                    break
                buf += chunk
                parts = buf.split(EOT)
                buf = parts.pop()
                for p in parts:
                    yield p
                    total += len(p)
                    if total >= max_chars:
                        return
        if buf.strip():
            yield buf
            total += len(buf)
            if total >= max_chars:
                return


def iter_shakespeare(max_chars):
    path = DATA_ROOT / 'raw' / 'tinyshakespeare.txt'
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(CORPORA['shakespeare']['source'], path)
    text = path.read_text(encoding='utf-8')[:max_chars]
    # a "document" is a group of 10 consecutive speeches, so splits get contiguous dialogue
    speeches = [s for s in text.split('\n\n') if s.strip()]
    for i in range(0, len(speeches), 10):
        yield '\n\n'.join(speeches[i:i + 10])


def build_combined(sources=('shakespeare', 'tinystories')):
    """Combined corpus = the already prepared corpora, side by side. Each source keeps its own document-level
    split, so no document can leak between train/val/test. Mixing ratios are chosen at training time."""
    out = DATA_ROOT / 'combined'
    out.mkdir(parents=True, exist_ok=True)
    cards = {}
    for s in sources:
        p = DATA_ROOT / s / 'data_card.json'
        if not p.exists():
            raise FileNotFoundError(f'prepare {s} first: python prepare_data.py --corpus {s}')
        cards[s] = json.loads(p.read_text())
    grams = np.unique(np.concatenate([np.load(DATA_ROOT / s / 'train_13grams.npy') for s in sources]))
    np.save(out / 'train_13grams.npy', grams)
    splits = {sp: {k: sum(cards[s]['splits'][sp][k] for s in sources) for k in ('docs', 'chars', 'bpc_chars')}
              for sp in ('train', 'val', 'test')}
    card = {'corpus': 'combined', **CORPORA['combined'], 'sources': list(sources),
            'source_cards': {s: {'name': c['name'], 'license': c['license'], 'splits': c['splits'],
                                 'leakage_13gram': c['leakage_13gram']} for s, c in cards.items()},
            'preprocessing': [f'each source prepared separately ({", ".join(sources)}), see their data cards'] +
                             cards[sources[-1]]['preprocessing'][2:] +
                             ['sources are kept as separate token files; the training mix ratio is a config field'],
            'stats': {s: c['stats'] for s, c in cards.items()},
            'splits': splits,
            'leakage_13gram': {s: c['leakage_13gram'] for s, c in cards.items()},
            'train_unique_13grams': int(len(grams))}
    write_json(out / 'data_card.json', card)
    for sp, v in splits.items():
        print(f'{sp}: ' + ', '.join(f'{s} {cards[s]["splits"][sp]["chars"]:,}' for s in sources) +
              f' chars (total {v["chars"]:,})')
    print(f'wrote {out}/data_card.json')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--corpus', choices=list(CORPORA), default='tinystories')
    ap.add_argument('--max_chars', type=int, default=200_000_000, help='raw character budget to read')
    ap.add_argument('--min_chars', type=int, default=100, help='drop documents shorter than this')
    ap.add_argument('--val_frac', type=float, default=0.01)
    ap.add_argument('--test_frac', type=float, default=0.01)
    ap.add_argument('--near_dup_threshold', type=float, default=0.5,
                    help='drop val/test docs with more than this fraction of 13-grams found in train')
    args = ap.parse_args()
    if args.corpus == 'combined':
        return build_combined()
    if args.corpus == 'shakespeare':
        args.min_chars = min(args.min_chars, 20)
        args.val_frac, args.test_frac = max(args.val_frac, 0.05), max(args.test_frac, 0.05)

    out = DATA_ROOT / args.corpus
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    source = iter_tinystories if args.corpus == 'tinystories' else iter_shakespeare

    stats = Counter()
    seen = set()
    splits = {'train': [], 'val': [], 'test': []}
    for raw in source(args.max_chars):
        stats['raw_docs'] += 1
        stats['raw_chars'] += len(raw)
        doc, reason = clean_doc(raw, args.min_chars)
        if doc is None:
            stats[f'dropped_{reason}'] += 1
            continue
        key = dedup_key(doc)
        if key in seen:
            stats['dropped_exact_duplicate'] += 1
            continue
        seen.add(key)
        splits[split_of(key, args.val_frac, args.test_frac)].append(doc)
    print(f'read {stats["raw_docs"]:,} docs ({stats["raw_chars"]:,} chars) in {time.time() - t0:.0f}s')

    # ---- leakage audit: 13-gram overlap of every val/test doc with the train split
    print('hashing train 13-grams for the leakage / memorisation audit...')
    hasher = NgramHasher()
    chunks = []
    for i in range(0, len(splits['train']), 20_000):
        chunks.append(np.unique(hasher.hashes(splits['train'][i:i + 20_000])))
    train_grams = np.unique(np.concatenate(chunks)) if chunks else np.zeros(0, np.uint64)
    np.save(out / 'train_13grams.npy', train_grams)

    leakage = {}
    for name in ('val', 'test'):
        kept, fracs = [], []
        for d in splits[name]:
            f = overlap_fraction(hasher.per_doc_hashes(d), train_grams)
            fracs.append(f)
            if f > args.near_dup_threshold:
                stats[f'dropped_near_duplicate_{name}'] += 1
            else:
                kept.append(d)
        fracs = np.array(fracs) if fracs else np.zeros(1)
        leakage[name] = {
            'mean_13gram_overlap_before_filter': round(float(fracs.mean()), 4),
            'docs_over_threshold_dropped': int((fracs > args.near_dup_threshold).sum()),
            'mean_13gram_overlap_after_filter': round(float(fracs[fracs <= args.near_dup_threshold].mean()), 4)
            if (fracs <= args.near_dup_threshold).any() else 0.0,
        }
        splits[name] = kept

    split_stats = {}
    for name, docs in splits.items():
        text = EOT.join(docs)
        (out / f'{name}.txt').write_text(text, encoding='utf-8')
        n_chars = sum(len(d) for d in docs)
        split_stats[name] = {'docs': len(docs), 'chars': n_chars,
                             # chars used for bits-per-character: text + 1 per document boundary
                             'bpc_chars': n_chars + len(docs)}
    chars = Counter()
    for d in splits['train'][:50_000]:
        chars.update(d)

    card = {
        'corpus': args.corpus, **CORPORA[args.corpus],
        'preprocessing': [
            f'read the first {args.max_chars:,} raw characters (documents split on {EOT})',
            'drop documents containing mojibake (UTF-8 decoded as cp1252) or U+FFFD',
            'Unicode NFKC normalisation; curly quotes/dashes/nbsp -> ASCII; CRLF -> LF',
            'collapse repeated spaces, strip lines, at most one blank line in a row',
            f'drop documents shorter than {args.min_chars} chars or containing non-printable-ASCII chars',
            'exact de-duplication on lower-cased, whitespace-collapsed text (SHA-1)',
            f'document-level split by SHA-1 of the normalised text: val {args.val_frac:.0%}, '
            f'test {args.test_frac:.0%}, rest train',
            f'drop val/test documents with >{args.near_dup_threshold:.0%} of their word 13-grams in train',
        ],
        'stats': dict(stats),
        'splits': split_stats,
        'leakage_13gram': leakage,
        'train_unique_13grams': int(len(train_grams)),
        'train_char_vocab_sample': ''.join(sorted(chars)),
        'args': vars(args),
        'prep_seconds': round(time.time() - t0, 1),
    }
    write_json(out / 'data_card.json', card)
    print(f'\nsplits: ' + ', '.join(f'{k}: {v["docs"]:,} docs / {v["chars"]:,} chars' for k, v in split_stats.items()))
    print(f'stats: {dict(stats)}')
    print(f'leakage: {leakage}')
    print(f'wrote {out}/data_card.json ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
