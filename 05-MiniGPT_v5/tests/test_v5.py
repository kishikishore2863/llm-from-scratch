import numpy as np
import torch

from prepare_data import EOT, NgramHasher, overlap_fraction
from model import ModelConfig, build_model, sample_next
from prepare_data import clean_doc, dedup_key, split_of  # noqa: E402
from tokenizer import BPETokenizer, CharTokenizer, tokenizer_from_state
from train import Config, lr_at

TEXT = ("Once upon a time, there was a little girl named Lily. She loved to play outside. "
        "One day, Lily saw a big red ball. \"Can I play?\" she asked. Tom's dog barked!\n") * 30


def test_char_roundtrip():
    tok = CharTokenizer.train(TEXT)
    s = 'Lily saw a dog.' + EOT + 'She asked.'
    assert tok.decode(tok.encode(s)) == s
    assert list(tok.encode_corpus(s)) == tok.encode(s)


def test_bpe_reference_matches_fast_and_roundtrips():
    tok = BPETokenizer.train(TEXT, 300, verbose=False)
    assert tok.vocab_size == 300
    for s in ['Once upon a time, Lily played.', "Tom's big ball!\n\nNew words: zebra 123", TEXT[:500]]:
        assert tok.encode_reference(s) == tok.encode(s)
        assert tok.decode(tok.encode(s)) == s
    s = 'a dog' + EOT + 'a ball'
    assert tok.encode(s) == tok.encode_reference(s)
    assert list(tok.encode_corpus(s)) == tok.encode(s)
    tok2 = tokenizer_from_state(tok.state())
    assert tok2.encode(TEXT[:200]) == tok.encode(TEXT[:200])
    assert len(tok.encode(TEXT)) < len(TEXT) / 1.5        # it actually compresses


def _gpt(impl, dropout=0.0):
    torch.manual_seed(0)
    return build_model(ModelConfig(vocab_size=50, block_size=16, n_layer=2, n_head=2, n_embd=32,
                                   dropout=dropout, attn_impl=impl)).eval()


def test_manual_attention_matches_sdpa():
    a, b = _gpt('manual'), _gpt('sdpa')
    b.load_state_dict(a.state_dict())
    x = torch.randint(0, 50, (3, 16))
    assert torch.allclose(a(x)[0], b(x)[0], atol=1e-5)


def test_causal_no_future_leak():
    m = _gpt('manual')
    x = torch.randint(0, 50, (1, 16))
    y = x.clone()
    y[0, 10:] = (y[0, 10:] + 1) % 50
    assert torch.allclose(m(x)[0][:, :10], m(y)[0][:, :10], atol=1e-6)
    assert not torch.allclose(m(x)[0][:, 10:], m(y)[0][:, 10:])


def test_baselines_train_step():
    for kind in ('bigram', 'lstm'):
        m = build_model(ModelConfig(model_type=kind, vocab_size=20, block_size=8, n_layer=1, n_embd=16))
        x = torch.randint(0, 20, (2, 8))
        _, loss = m(x, x)
        loss.backward()
        assert torch.isfinite(loss)


def test_sampling_filters():
    logits = torch.tensor([[5.0, 4.0, 1.0, 0.0]])
    assert sample_next(logits, 0).item() == 0
    torch.manual_seed(0)
    assert {sample_next(logits, 1.0, top_k=2).item() for _ in range(200)} <= {0, 1}
    assert {sample_next(logits, 1.0, top_p=0.5).item() for _ in range(200)} == {0}


def test_lr_schedule():
    cfg = Config(max_tokens=1000 * 64 * 256, warmup_frac=0.1, lr=1e-3, min_lr_ratio=0.1)
    assert lr_at(0, cfg) < lr_at(99, cfg) <= 1e-3
    assert abs(lr_at(cfg.max_steps, cfg) - 1e-4) < 1e-9
    cfg.schedule = 'constant'
    assert lr_at(500, cfg) == 1e-3


def test_cleaning_dedup_split():
    doc, why = clean_doc('“Hi,” said  Tom — and left.   ' * 10, 20)
    assert why is None and '"Hi,"' in doc and '  ' not in doc
    assert clean_doc('short', 20)[1] == 'too_short'
    assert clean_doc('xâ€™s' * 50, 20)[1] == 'mojibake'
    assert dedup_key('Hello  World') == dedup_key('hello world')
    k = dedup_key(doc)
    assert split_of(k, 0.1, 0.1) == split_of(k, 0.1, 0.1)   # deterministic -> no doc crosses splits


def test_ngram_overlap():
    h = NgramHasher(n=3)
    ref = np.unique(h.hashes(['the cat sat on the mat']))
    assert overlap_fraction(h.hashes(['the cat sat on the mat']), ref) == 1.0
    assert overlap_fraction(h.hashes(['a dog ran far away now']), ref) == 0.0
    assert len(h.hashes(['a b', 'c d'])) == 0                # no n-gram crosses documents
