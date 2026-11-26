import pandas as pd
import streamlit as st

from core import gpt, history, v5

STAGES = [
    ('01 · Micrograd', 'micrograd', '01-micrograd/01_micrograd_backprop.ipynb',
     'Scalar autograd engine (Value), backprop by topological sort, Neuron → Layer → MLP'),
    ('02 · makemore Bigram', 'bigram', '02-makemore-bigram/02_makemore_bigram.ipynb',
     'Character bigram LM: count table and one-layer neural net (softmax + NLL)'),
    ('03 · MLP Character LM', 'mlp', '03-mlp-language-model/03_mlp_character_lm.ipynb',
     'Embeddings + tanh hidden layer over a 3-char context, mini-batches, LR search'),
    ('04 · GPT-2 base', 'gpt', '04-GPT-2_base/',
     'Decoder-only Transformer (causal multi-head attention), char / BPE, TinyStories'),
    ('05 · MiniGPT v5', 'v5', '05-MiniGPT_v5/',
     'Own data pipeline + BPE, early stopping, full evaluation; trained on Tiny Shakespeare and TinyStories'),
]


def _best(runs, key, lower=True):
    vals = [r['metrics'].get(key) for r in runs if r['metrics'].get(key) is not None]
    return (min(vals) if lower else max(vals)) if vals else None


def render():
    st.title('Overview & progress')
    st.write('The same journey as the capstone synopsis: from a scalar autograd engine to a '
             'GPT-style Transformer. Pick a model in the sidebar to train it or run it and watch it learn.')

    gpt_runs = [r for r in gpt.list_runs() if (r / 'best.pt').exists()]
    rows = []
    for title, key, src, what in STAGES:
        runs = history.list_runs(key) if key not in ('gpt', 'v5') else []
        if key == 'micrograd':
            best = _best(runs, 'final_loss')
            result = f'best loss {best:.4f}' if best is not None else '-'
        elif key == 'bigram':
            best = _best(runs, 'neural_loss')
            result = f'best NLL {best:.4f} nats/char' if best is not None else '-'
        elif key == 'mlp':
            best = _best(runs, 'dev_loss')
            result = f'best dev loss {best:.4f} nats/char' if best is not None else '-'
        elif key == 'v5':
            v5_done = [r for r in v5.list_runs() if v5.summary(r)]
            result = '; '.join(f'{r.name}: test bpc {v5.summary(r)["test_bpc"]:.3f}' for r in v5_done) or '-'
        else:
            parts = []
            for r in gpt_runs:
                s = gpt.read_summary(r)
                if s:
                    parts.append(f'{r.name}: test loss {s["test_loss"]:.3f}')
                elif r.name == 'basic_english':
                    ev, _ = gpt.read_curves(r)
                    vals = [e['val_loss'] for e in ev if e['val_loss'] is not None]
                    if vals:
                        parts.append(f'{r.name}: val loss {min(vals):.3f}')
            result = '; '.join(parts) or '-'
        n_runs = {'gpt': len(gpt_runs), 'v5': len([r for r in v5.list_runs() if v5.summary(r)])}.get(key, len(runs))
        rows.append({'Stage': title, 'What it covers': what, 'Source': src,
                     'Runs saved': n_runs, 'Best result': result,
                     'Status': '✅ trained' if n_runs else '⏳ not trained here yet'})

    done = sum(r['Runs saved'] > 0 for r in rows)
    st.progress(done / len(rows), text=f'{done} / {len(rows)} stages have trained runs')
    st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')

    st.subheader('Names dataset: loss across stages')
    st.caption('02 and 03 model the same names.txt data, so their losses (nats per character) are '
               'directly comparable. Lower is better; a uniform guess over 27 characters is ln 27 ≈ 3.30.')
    comp = []
    for r in history.list_runs('bigram'):
        comp.append({'run': f'bigram (count) {r["id"]}', 'loss': r['metrics'].get('count_loss')})
        comp.append({'run': f'bigram (neural) {r["id"]}', 'loss': r['metrics'].get('neural_loss')})
    for r in history.list_runs('mlp'):
        comp.append({'run': f'MLP dev {r["id"]}', 'loss': r['metrics'].get('dev_loss')})
    comp = [c for c in comp if c['loss'] is not None]
    if comp:
        st.bar_chart(pd.DataFrame(comp).set_index('run'), horizontal=True)
    else:
        st.info('Train the bigram (02) and MLP (03) models to fill this chart.')

    st.subheader('Capstone roadmap')
    st.markdown(
        '- **Done:** autograd engine, bigram LM, MLP LM, GPT-2-style Transformer (char + BPE), '
        'TinyStories model, MiniGPT v5 (own cleaning / dedup / leakage-checked splits, own BPE, early '
        'stopping, bpc / latency / memory / memorisation metrics) on Tiny Shakespeare and TinyStories\n'
        '- **Next (from the guide\'s review):** LSTM / bigram baselines and controlled ablations with '
        'multiple seeds (model code already in v5), FastAPI demo UI, literature review')
