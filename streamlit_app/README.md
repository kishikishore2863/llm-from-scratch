# Model dashboard (Streamlit)

One app to switch between the four stages of the project, train or run each model, and watch its progress.

```bash
.venv/bin/pip install -r streamlit_app/requirements.txt
.venv/bin/streamlit run streamlit_app/app.py        # opens http://localhost:8501
```

| Sidebar page | What you can do | Model code |
|---|---|---|
| Overview & progress | Status of every stage, best result per stage, loss comparison on the names dataset | - |
| 01 · Micrograd | Derivative explorer, computation graph with live gradients (checked against PyTorch), train the `Value`-based MLP on the notebook's toy set or 2-D moons with a decision-boundary plot | `core/micrograd.py` |
| 02 · makemore Bigram | **Generate** from a saved model (prompt = start of the name, temperature, count, seed, next-character distribution), count model + heatmap + smoothing, train the neural bigram with a live loss curve vs. the count model, sample names | `core/bigram.py` |
| 03 · MLP Character LM | **Generate** from a saved model (same controls as 02), train with your own context / embedding / hidden size, live train & dev loss, test loss, 2-D embedding plot, LR search | `core/mlp_lm.py` |
| 04 · GPT-2 base | Pick any checkpoint in `04-GPT-2_base/out/`, stream generation (greedy / temperature / top-k / top-p / seed), model info, training curves, and **launch `train.py` and watch it live** (progress bar, ETA, loss, tokens/s, console) | `core/gpt.py` (imports `04-GPT-2_base/train.py` and `train_for_basic.py`) |
| 05 · MiniGPT v5 | The v5 models trained on **Tiny Shakespeare** and **TinyStories**: streamed generation, results (test loss / perplexity / bits-per-char, latency, memory, memorisation), side-by-side comparison, data card and tokenizer stats, training curves, fixed-prompt samples, and launching a new v5 run on either corpus with live progress | `core/v5.py` (imports `05-MiniGPT_v5/`) |
| Compare all models | **One prompt → every saved model** (02 bigram, 03 MLP, 04 runs, 05 runs; optionally the `exp_*` experiment runs) with the same decoding settings, streamed side by side, plus a summary table (params, tokens/s, output) you can download as CSV | `views/compare_view.py` |

* The notebooks are **not modified**. `core/*.py` contains the same code as the notebooks, packaged so it can be trained from the UI.
* Like the GPT-2 checkpoints, every bigram / MLP model trained in the UI is saved to `streamlit_app/checkpoints/<model>/` and appears in the Generate tab's picker. Two ready-to-run models are included: `bigram/count_model.pt` and `mlp/default_mlp.pt` (dev loss 2.119).
* Every run started from pages 01-03 is saved to `streamlit_app/runs/<model>/<timestamp>.json`. The **Progress** tab on each page overlays the loss curves of all saved runs and lists their settings and results.
* GPT runs launched from the dashboard go to `04-GPT-2_base/out/<run>/`, the same place as terminal runs, so they show up in the checkpoint picker afterwards. The TinyStories model (`basic_english`) is only loaded and displayed, never retrained from the UI, so it cannot be overwritten by accident.
