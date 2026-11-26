import pandas as pd
import streamlit as st

from core import history


def run_history(model_key, curve_key, metric_keys, x_key='step'):
    """Training progress across every saved run of one model: curves overlaid + a results table."""
    runs = history.list_runs(model_key)
    if not runs:
        st.info('No runs yet: train the model in the other tab and every run will be recorded here.')
        return
    st.caption(f'{len(runs)} saved run(s) in streamlit_app/runs/{model_key}/')
    curves = {}
    for r in runs:
        pts = [(h[x_key], h[curve_key]) for h in r['history'] if h.get(curve_key) is not None]
        if pts:
            curves[r['id']] = pd.Series(dict(pts))
    if curves:
        st.line_chart(pd.DataFrame(curves))
    table = []
    for r in runs:
        row = {'run': r['id'], 'time': r['time']}
        row.update({k: r['metrics'].get(k) for k in metric_keys})
        row.update({f'cfg.{k}': (str(v) if isinstance(v, list) else v) for k, v in r['config'].items()})
        table.append(row)
    st.dataframe(pd.DataFrame(table), hide_index=True, width='stretch')
    if st.button('Clear saved runs', key=f'clear_{model_key}'):
        history.delete_runs(model_key)
        st.rerun()


def generate_tab(model_key, title):
    """Pick a saved checkpoint and run it, like the GPT-2 base page: prompt, temperature, count, seed."""
    import pandas as pd
    from core import checkpoints

    ckpts = checkpoints.list_ckpts(model_key)
    if not ckpts:
        st.info('No saved model yet: train one in the Train tab (every trained model is saved here).')
        return
    labels = {}
    for p in ckpts:
        c = checkpoints.load(p)
        labels[f'{c["name"]} · {c.get("desc", "")} · loss {c.get("loss", float("nan")):.4f}'] = c
    ck = labels[st.selectbox(f'{title} checkpoint', list(labels), key=f'{model_key}_ckpt')]
    with st.expander('Model information'):
        st.json({k: v for k, v in ck.items() if k in ('name', 'saved', 'desc', 'loss', 'config', 'metrics')})
    c1, c2, c3, c4 = st.columns(4)
    prompt = c1.text_input('Prompt (start of the name)', '', max_chars=20, key=f'{model_key}_prompt')
    temperature = c2.slider('Temperature', 0.1, 2.0, 1.0, 0.05, key=f'{model_key}_temp')
    n = c3.number_input('How many names', 1, 100, 15, key=f'{model_key}_n')
    seed = c4.number_input('Seed', 0, 1_000_000, 42, key=f'{model_key}_seed')
    probs = checkpoints.next_char_probs(ck, prompt)
    st.write(f'**Next-character distribution** after "{prompt or "(start)"}"  ("." = end of name)')
    st.bar_chart(pd.DataFrame({'probability': probs.numpy()}, index=[ck['itos'][i] for i in range(27)]))
    if st.button('Generate', type='primary', key=f'{model_key}_gen'):
        rows = checkpoints.generate(ck, prompt, int(n), float(temperature), int(seed))
        st.dataframe(pd.DataFrame(rows, columns=['generated name', 'avg NLL per char']), hide_index=True,
                     width='stretch')
