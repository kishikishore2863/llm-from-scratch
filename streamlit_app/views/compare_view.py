"""Compare: one prompt, every model side by side (02 bigram, 03 MLP, 04 GPT runs, 05 MiniGPT v5 runs)."""
import gc

import pandas as pd
import streamlit as st
import torch

from core import checkpoints, gpt, v5


def _candidates(include_experiments):
    """[(label, kind, source, info)] for every saved model that can continue a prompt."""
    out = []
    for p in checkpoints.list_ckpts('bigram')[:1]:
        out.append(('02 · bigram (names)', 'names', p, {'data': 'names.txt', 'tokenizer': 'char'}))
    for p in checkpoints.list_ckpts('mlp')[:1]:
        out.append(('03 · MLP (names)', 'names', p, {'data': 'names.txt', 'tokenizer': 'char'}))
    for r in gpt.list_runs():
        if (r / 'best.pt').exists():
            out.append((f'04 · {r.name}', 'gpt04', r, {}))
    for r in sorted(v5.list_runs(), key=lambda d: d.name):
        if not (r / 'best.pt').exists() or (r.name.startswith('exp_') and not include_experiments):
            continue
        s = v5.summary(r) or {}
        info = {'data': v5.CORPORA.get(s.get('corpus'), s.get('corpus')), 'tokenizer': s.get('tokenizer'),
                'params': s.get('params'), 'test bpc': s.get('test_bpc')}
        out.append((f'05 · {r.name}', 'v5', r, info))
    return out


def _run_names_model(path, prompt, temperature, seed):
    ck = checkpoints.load(path)
    letters = ''.join(c for c in prompt.lower() if c.isalpha())[:10]
    rows = checkpoints.generate(ck, letters, n=5, temperature=max(temperature, 0.1), seed=seed)
    text = ', '.join(name for name, _ in rows)
    return text, {'params': sum(v.numel() for v in ck.get('params', [])) or 27 * 27,
                  'note': f'names starting with "{letters}"' if letters else 'names (prompt has no letters)'}


def _run_lm(model, prompt, max_new, temperature, top_k, seed, box):
    text, n, tps = '', 0, 0.0
    for text, n, tps in model.stream(prompt, max_new, temperature, top_k or None, None, seed):
        box.markdown(f'**{prompt}**{text}'.replace('\n', '  \n'))
    return text, n, tps


def render():
    st.title('Compare all models on one prompt')
    st.write('The same prompt and decoding settings go to every selected model, so you can see how the '
             'output improves from the bigram to the final MiniGPT. 02 and 03 were trained on names, so they '
             'only continue the letters of the prompt as a name.')

    include_exp = st.toggle('Include experiment runs (exp_*)', False)
    cands = _candidates(include_exp)
    if not cands:
        st.info('No saved models found.')
        return
    labels = [c[0] for c in cands]
    default = [l for l in labels if not l.startswith('05 · exp_')]
    chosen = st.multiselect('Models', labels, default=default)

    prompt = st.text_area('Prompt', 'Once upon a time', height=70, max_chars=500)
    c1, c2, c3, c4 = st.columns(4)
    temperature = c1.slider('Temperature (0 = greedy)', 0.0, 2.0, 0.8, 0.05)
    top_k = c2.slider('Top-k (0 = off)', 0, 200, 50)
    max_new = c3.number_input('Max new tokens', 10, 1000, 150, step=10)
    seed = c4.number_input('Seed', 0, 1_000_000, 42)

    if not st.button('Generate with all', type='primary', disabled=not chosen):
        return
    rows = []
    cols = st.columns(2)
    for i, (label, kind, src, info) in enumerate(c for c in cands if c[0] in chosen):
        with cols[i % 2].container(border=True):
            st.markdown(f'**{label}**')
            box, cap = st.empty(), st.empty()
            row = {'model': label, **info}
            try:
                if kind == 'names':
                    text, extra = _run_names_model(src, prompt, temperature, int(seed))
                    box.write(text)
                    cap.caption(extra['note'])
                    row.update({'params': extra['params'], 'output': text})
                else:
                    with st.spinner('loading...'):
                        m = gpt.LoadedGPT(src) if kind == 'gpt04' else v5.LoadedV5(src)
                    if kind == 'gpt04':
                        row.update({'data': m.dataset, 'tokenizer': m.tokenizer_name, 'params': m.params})
                    text, n, tps = _run_lm(m, prompt, int(max_new), temperature, top_k, int(seed), box)
                    cap.caption(f'{row.get("params", 0) / 1e6:.1f}M params · {n} tokens · {tps:.0f} tokens/s')
                    row.update({'tokens': n, 'tokens/s': round(tps), 'output': prompt + text})
                    del m
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
            except Exception as e:  # noqa: BLE001 - one broken checkpoint should not stop the comparison
                box.error(f'could not run: {e}')
            rows.append(row)

    st.subheader('Summary')
    df = pd.DataFrame(rows)
    if 'params' in df:
        df['params (M)'] = (pd.to_numeric(df.pop('params'), errors='coerce') / 1e6).round(2)
    st.dataframe(df, hide_index=True, width='stretch')
    st.download_button('Download as CSV', df.to_csv(index=False), 'comparison.csv', 'text/csv')
