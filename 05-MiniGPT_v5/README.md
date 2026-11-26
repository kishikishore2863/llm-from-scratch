# 05 · MiniGPT v5 — Tiny Shakespeare & TinyStories

The next version after `04-GPT-2_base`: the same GPT-2-style decoder-only Transformer, but with the whole
pipeline written for this project and trained on **both** corpora.

| | 04-GPT-2_base | 05-MiniGPT_v5 |
|---|---|---|
| Data | raw text, contiguous split | cleaning, exact de-dup, document-level train/val/test split by hash, 13-gram leakage audit, data card |
| Tokenizer | char, or GPT-2 tiktoken vocab | char, or **own byte-level BPE** learned on the train split (pure-Python reference encoder; tiktoken only runs our merges, tested identical) |
| Attention | fused SDPA | hand-written causal attention (`attn_impl=manual`), fused path tested equal |
| Training | warmup + cosine, clipping | + token budget, early stopping, best/last checkpoints with optimiser + RNG state (`--resume`), manifest (config, git commit, versions, data/tokenizer hashes) |
| Evaluation | random-batch val/test loss | full-pass loss / perplexity / **bits-per-char**, latency, throughput, peak memory, fixed-prompt samples, repetition, memorisation (13-grams copied from train) |
| Baselines | – | bigram and LSTM models in `model.py` (`model_type=bigram|lstm`) |

## Reproduce

```bash
cd 05-MiniGPT_v5
# Tiny Shakespeare (prototype corpus, public domain)
python prepare_data.py --corpus shakespeare          # expects/downloads data/raw/tinyshakespeare.txt
python tokenizer.py   --corpus shakespeare --tokenizer char
python train.py --config configs/shakespeare.json

# TinyStories V2 (principal corpus, CDLA-Sharing-1.0), first 200M characters
python prepare_data.py --corpus tinystories --max_chars 200000000
python tokenizer.py   --corpus tinystories --tokenizer bpe4096
python train.py --config configs/tinystories.json

# ONE model on both corpora (GPT-2 architecture, shared own BPE-8192)
python prepare_data.py --corpus combined             # needs the two corpora above; keeps their splits
python tokenizer.py   --corpus combined --tokenizer bpe8192
python train.py --config configs/combined.json       # mix shakespeare=0.05,tinystories=0.95

python -m pytest tests                               # 9 unit tests
```

## Experiments (baselines, ablations, seeds)

`experiments.py` trains every comparison the guide asked for, all on TinyStories with the same 20M-token budget,
changing one thing at a time from one base model (6L/6H/384d, BPE-4096, context 256):

| Group | Runs | Guide point |
|---|---|---|
| `baselines` | bigram · LSTM · tiny GPT (XS) · base GPT | R4 |
| `tokenizer` | char · BPE 512 / 2048 / 4096 / 8192 (compared in bits-per-char) | R5 |
| `context` | 64 / 128 / 256 / 512 | R5 |
| `size` | XS 2L/128d · S 5L/256d · M 6L/384d · L 8L/512d (also the R3 configuration table) | R3, R5 |
| `lr` | peak LR 3e-4 / 1e-3 / 3e-3 · cosine / linear / constant | R5 |
| `regularisation` | dropout 0 / 0.1 / 0.2 · weight decay 0 / 0.1 | R5 |
| `mix` | combined model with 2 / 5 / 10 % Shakespeare | R5 |
| `seeds` | base, XS and LSTM repeated with seeds 2 and 3 → mean ± std | R8 |

```bash
python experiments.py --list              # groups, runs, and which are finished
python experiments.py baselines tokenizer # train groups (finished runs are skipped, so it can be re-started)
python experiments.py all                 # everything: ~30 runs, roughly 2 hours on an RTX 3060
python experiments.py --report            # results/runs.csv, results/tables.md, results/*.png
```

Missing tokenizers (char, BPE 512 / 2048 / 8192 on TinyStories) are built automatically. Runs are named
`exp_*` and land in `runs/` like any other run, so they also show up in the dashboard.

Override any config field: `python train.py --config configs/tinystories.json --set run=v5_ts_small n_layer=4 max_tokens=20000000`.
Each run writes `runs/<run>/`: `manifest.json`, `metrics.csv`, `train_log.csv`, `best.pt`, `last.pt`,
`summary.json`, `samples.md`. Everything is browsable in the dashboard: `streamlit run streamlit_app/app.py` → **05 · MiniGPT v5**.

## Combined model (Shakespeare + TinyStories)

Tiny Shakespeare is ~1M characters, TinyStories ~195M, so a plain concatenation would show Shakespeare in only
0.5 % of batches. The combined corpus keeps each source as its own token file and the `mix` config field draws
each training window from a source with a chosen probability (default 5 % Shakespeare ≈ 20 passes over its
300k tokens, about where the Shakespeare-only model stopped improving; more over-fits it). Validation is
tracked per source (`val_shakespeare`, `val_tinystories` in `metrics.csv`), the best checkpoint is the lowest
average of the two, and `summary.json` reports test loss / perplexity / bpc for each source separately. The
prompt decides the style: `ROMEO:` → drama, `Once upon a time` → a story.

## Building on the Shakespeare model (continual pre-training)

Instead of training from scratch, `v5_shakespeare` can be taught TinyStories on top of what it already knows:

```bash
python tokenizer.py --corpus combined --tokenizer char_shakespeare --reuse shakespeare/char   # frozen vocab
python train.py --config configs/combined_from_shakespeare.json                              # init_from=v5_shakespeare
```

* **Same tokenizer.** The embedding and output head are tied to the 66 Shakespeare characters, so TinyStories is
  encoded with that frozen vocabulary (`--reuse`). `"` is mapped to `'`; the remaining unseen characters
  (a few digits and symbols, <0.01 % of the text) are dropped.
* **Replay.** 10 % of training windows are Shakespeare (`mix`), so the model doesn't forget it (catastrophic forgetting).
* **Lower LR.** Peak 2e-4 instead of 1e-3, 2 % warmup, cosine decay, fresh optimiser.
* `train.py` checks that the tokenizer and architecture match the `init_from` checkpoint. The step-0 eval is the
  Shakespeare-only starting point, and `val_shakespeare` / `val_tinystories` show how much is forgotten and learnt.

## Files

Each script is one pipeline step and only imports the steps before it (like `04-GPT-2_base`):

| File | Module |
|---|---|
| `prepare_data.py` | M1 dataset management: clean → dedup → split → 13-gram leakage audit → `data_card.json` (also the shared paths / json / hashing helpers) |
| `tokenizer.py` | M2 char + own BPE; encodes splits to uint16 `.bin` |
| `model.py` | M3 GPT, bigram, LSTM; greedy / temperature / top-k / top-p sampling |
| `train.py` | M4 training engine (config, batches, LR schedule, loop, checkpoints, summary) |
| `evaluate.py` | M5 evaluation engine (`python evaluate.py --run <run>` re-evaluates) |
| `experiments.py` | baselines, ablations, seeds and the result tables / figures |
| `configs/` | run configs and the fixed prompt sets |

## Limitations

Small models on small, narrow corpora: Shakespeare output is stylistically plausible but not meaningful, and
the corpus (~1M chars) is easily over-fitted, which is why early stopping matters. TinyStories is synthetic text
written by GPT-4, so the model inherits its style and any biases, and it knows nothing outside children's
stories. Generated text can be fluent but wrong or inconsistent (hallucination). The memorisation metric only
detects verbatim 13-gram copying, not paraphrase.
