# LLM From Scratch

Hands-on implementations on my path to building a lightweight GPT-style language model from scratch in PyTorch (MCA capstone, PES University).

> Following Andrej Karpathy's *Neural Networks: Zero to Hero* series. Each notebook is re-implemented by me with my own notes and experiments.

## Notebooks

| # | Notebook | What it covers | Colab |
|---|----------|----------------|-------|
| 01 | [Micrograd & Backprop](01-micrograd/01_micrograd_backprop.ipynb) | Derivatives, chain rule, a `Value` autograd engine, Neuron/Layer/MLP, PyTorch cross-check | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1fIzKQRj4vIkWTXomRFIzbW6DOsmRD5qP?usp=sharing) |
| 02 | [makemore: Bigram](02-makemore-bigram/02_makemore_bigram.ipynb) | Character bigram LM via counting and via a neural net (softmax + NLL) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1lxl4HG0N3WtJ4P2Jzt25MIyYUeJE-moP?usp=sharing) |
| 03 | [MLP Character LM](03-mlp-language-model/03_mlp_character_lm.ipynb) | Embeddings, hidden layer, mini-batches, cross-entropy, learning-rate search | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/12fTgwcraN7R4wW-5SVHGQNt7Ht2AsYeR?usp=sharing) |

## GPT stages

| # | Folder | What it covers |
|---|--------|----------------|
| 04 | [04-GPT-2_base](04-GPT-2_base/) | GPT-2-style Transformer on Tiny Shakespeare (char / tiktoken) and TinyStories (compact 8k vocab) |
| 05 | [05-MiniGPT_v5](05-MiniGPT_v5/) | Own data pipeline + own BPE, full evaluation (bits-per-char), baselines, ablations, seeds (`experiments.py`) |

## Results

Test bits-per-character (lower is better), from `05-MiniGPT_v5/runs/*/summary.json`:

| Model | Data | Params | Test bpc |
|---|---|---|---|
| v5_shakespeare (char) | Tiny Shakespeare | 10.8M | 1.844 |
| v5_tinystories (BPE 4096) | TinyStories | 12.3M | 0.544 |
| v5_tinystories_large (BPE 4096) | TinyStories | 27.4M | 0.488 |
| v5_combined (BPE 8192) | Shakespeare + TinyStories | 29.5M | 1.774 (Shakespeare) / 0.531 (TinyStories) |

Names models (02 / 03): bigram NLL ≈ 2.45, MLP dev loss 2.119 nats/char.
Baseline / ablation / seed tables: `cd 05-MiniGPT_v5 && python experiments.py all --report` → `results/tables.md`.

## Dashboard

Every stage (micrograd → bigram → MLP → GPT → MiniGPT v5) in one Streamlit app with live training progress,
plus a **Compare all models** page that sends one prompt to every saved model side by side:

```bash
pip install -r streamlit_app/requirements.txt
streamlit run streamlit_app/app.py
```

See [streamlit_app/README.md](streamlit_app/README.md).

## Run locally

```bash
pip install torch matplotlib numpy jupyter
jupyter notebook
```

Datasets: `data/names.txt` (from [karpathy/makemore](https://github.com/karpathy/makemore)).
