import math
import time

import pandas as pd
import streamlit as st

from core import gpt


@st.cache_resource(max_entries=2)
def _load(run_dir):
    return gpt.LoadedGPT(run_dir)


def _curves(run_dir, key):
    evals, steps = gpt.read_curves(run_dir)
    if not evals and not steps:
        st.info('No training logs found for this run yet.')
        return evals, steps
    c1, c2 = st.columns(2)
    if evals:
        df = pd.DataFrame(evals).set_index('step').dropna(axis=1, how='all')
        c1.write('**Evaluation loss** (lower is better)')
        c1.line_chart(df)
    if steps:
        sdf = pd.DataFrame(steps).set_index('step')
        c2.write('**Training loss per step**')
        c2.line_chart(sdf[['loss']].dropna())
        if sdf['lr'].notna().any():
            c1.write('**Learning-rate schedule** (warmup + cosine)')
            c1.line_chart(sdf[['lr']].dropna())
        if sdf['tokens_per_sec'].notna().any():
            c2.write('**Throughput** (tokens / s)')
            c2.line_chart(sdf[['tokens_per_sec']].dropna())
    return evals, steps


def _generate(run_dir):
    try:
        m = _load(str(run_dir))
    except Exception as e:  # noqa: BLE001 - show any load error in the UI
        st.error(f'Could not load {run_dir.name}/best.pt: {e}')
        return
    default = 'Once upon a time' if m.kind == 'basic' else 'ROMEO:'
    prompt = st.text_area('Prompt', default, height=80, max_chars=1000)
    c1, c2, c3, c4, c5 = st.columns(5)
    mode = c1.radio('Decoding', ['sampling', 'greedy'], horizontal=True)
    temperature = 0.0 if mode == 'greedy' else c2.slider('Temperature', 0.1, 2.0, 0.8, 0.05)
    top_k = c3.slider('Top-k (0 = off)', 0, 200, 50, disabled=mode == 'greedy')
    top_p = c4.slider('Top-p (1 = off)', 0.1, 1.0, 1.0, 0.05, disabled=mode == 'greedy')
    max_new = c5.number_input('Max new tokens', 10, 1000, 300 if m.kind == 'char' else 200, step=10)
    seed = st.number_input('Seed (same seed + settings = same text)', 0, 1_000_000, 42)
    if st.button('Generate', type='primary'):
        out = st.empty()
        info = st.empty()
        text, n, tps = '', 0, 0.0
        for text, n, tps in m.stream(prompt, int(max_new), temperature, top_k or None,
                                     None if top_p >= 1.0 else top_p, int(seed)):
            out.markdown(f'**{prompt}**{text}'.replace('\n', '  \n'))
            info.caption(f'{n} tokens · {tps:.0f} tokens/s on {m.device}')
        info.caption(f'{n} tokens · {tps:.0f} tokens/s on {m.device} · done')


def _info(run_dir):
    try:
        m = _load(str(run_dir))
    except Exception as e:  # noqa: BLE001
        st.error(f'Could not load checkpoint: {e}')
        return
    c = m.config
    cols = st.columns(4)
    cols[0].metric('Parameters', f'{m.params / 1e6:.2f} M')
    cols[1].metric('Layers / heads', f'{c["n_layer"]} / {c["n_head"]}')
    cols[2].metric('Embedding / context', f'{c["n_embd"]} / {c["block_size"]}')
    cols[3].metric('Vocabulary', f'{c["vocab_size"]:,}')
    cols = st.columns(4)
    cols[0].metric('Best checkpoint step', f'{m.step:,}' if m.step is not None else '-')
    if m.val_loss is not None:
        cols[1].metric('Val loss (at checkpoint)', f'{m.val_loss:.4f}')
        cols[2].metric('Val perplexity', f'{math.exp(m.val_loss):.2f}')
    cols[3].metric('Device', m.device)
    st.markdown(f'**Dataset:** {m.dataset} · **Tokenizer:** {m.tokenizer_name} · '
                f'**Architecture:** GPT-2 style decoder-only Transformer (pre-LayerNorm, causal multi-head '
                f'self-attention, GELU MLP, tied embeddings)')
    summary = gpt.read_summary(run_dir)
    if summary:
        keys = ['test_loss', 'test_ppl', 'best_val_loss', 'best_val_ppl', 'train_time_sec', 'peak_gpu_mem_GB',
                'generation_tokens_per_sec', 'train_tokens', 'val_tokens', 'test_tokens']
        st.write('**summary.json**')
        st.dataframe(pd.DataFrame([{k: summary.get(k) for k in keys if k in summary}]), hide_index=True)
    samples = gpt.read_samples(run_dir)
    if samples:
        with st.expander('Samples written at the end of training (samples.txt)'):
            st.text(samples[:6000])


def _train_tab():
    st.markdown('Launch `04-GPT-2_base/train.py` in the background on Tiny Shakespeare and watch it '
                'learn. The run is written to `04-GPT-2_base/out/<run>/` exactly as when started from '
                'the terminal, so it appears in the run picker afterwards.')
    with st.form('launch'):
        c1, c2, c3, c4 = st.columns(4)
        run = c1.text_input('Run name', f'ui_{time.strftime("%m%d_%H%M")}')
        tokenizer = c2.selectbox('Tokenizer', ['char', 'bpe'])
        preset = c3.selectbox('Size', ['tiny (~0.8M)', 'small (~3M)', 'medium (~10M)'])
        max_steps = c4.number_input('Steps', 100, 20_000, 1000, step=100)
        c1, c2, c3 = st.columns(3)
        block = c1.number_input('Context length', 32, 512, 128, step=32)
        batch = c2.number_input('Batch size', 8, 128, 32, step=8)
        lr = c3.number_input('Peak learning rate', 1e-5, 1e-2, 1e-3, format='%.5f')
        go = st.form_submit_button('Start training', type='primary')
    sizes = {'tiny': (4, 4, 128), 'small': (4, 4, 256), 'medium': (6, 6, 384)}
    if go:
        if any(gpt.is_running(gpt.launch_info(d)['pid']) for d in gpt.list_runs() if gpt.launch_info(d)):
            st.warning('A training run started from the dashboard is still running; stop it first.')
        elif (gpt.OUT_DIR / run).exists():
            st.error(f'out/{run} already exists - pick another run name.')
        else:
            n_layer, n_head, n_embd = sizes[preset.split()[0]]
            gpt.launch_char_run(run, int(max_steps), n_layer, n_head, n_embd, int(block), int(batch), float(lr),
                                tokenizer, eval_interval=max(50, int(max_steps) // 20))
            st.session_state['gpt_live'] = run
            st.rerun()

    live = [d for d in gpt.list_runs() if gpt.launch_info(d)]
    if not live:
        return
    names = [d.name for d in live]
    current = st.session_state.get('gpt_live')
    pick = st.selectbox('Dashboard-launched runs', names, index=names.index(current) if current in names else 0)
    _live_monitor(gpt.OUT_DIR / pick)


@st.fragment(run_every=2)
def _live_monitor(run_dir):
    info = gpt.launch_info(run_dir)
    running = gpt.is_running(info['pid'])
    evals, steps = gpt.read_curves(run_dir)
    last = int(steps[-1]['step']) if steps else 0
    done = gpt.read_summary(run_dir) is not None
    if done:
        last = info['max_steps']
    frac = 1.0 if done else min(1.0, (last + 1) / info['max_steps'])
    elapsed = time.time() - info['started']
    status = '✅ finished' if done else ('🟢 running' if running else '⚠️ stopped')
    eta = f' · ETA ~{elapsed / frac * (1 - frac):.0f}s' if running and 0.02 < frac < 1 else ''
    st.progress(frac, text=f'{status} · step {last:,}/{info["max_steps"]:,} · {elapsed:.0f}s{eta}')
    c = st.columns(4)
    if steps:
        c[0].metric('batch loss', f'{steps[-1]["loss"]:.4f}')
        if steps[-1].get('tokens_per_sec'):
            c[1].metric('tokens / s', f'{steps[-1]["tokens_per_sec"]:,.0f}')
    if evals:
        c[2].metric('val loss', f'{evals[-1]["val_loss"]:.4f}')
        c[3].metric('val perplexity', f'{math.exp(evals[-1]["val_loss"]):.2f}')
    _curves(run_dir, 'live')
    if running and st.button('Stop run', key=f'stop_{run_dir.name}'):
        gpt.stop_run(info['pid'])
    with st.expander('Console output', expanded=not steps):
        st.code(gpt.tail(run_dir / 'stdout.log') or '(starting...)')


def render():
    st.title('04 · GPT-2 base: decoder-only Transformer')
    runs = gpt.list_runs()
    with_ckpt = [r for r in runs if (r / 'best.pt').exists()]
    t1, t2, t3, t4 = st.tabs(['Generate', 'Model info', 'Training progress', 'Train & watch live'])
    if with_ckpt:
        labels = {f'{r.name}  ({"TinyStories" if gpt.run_kind(r) == "basic" else "Tiny Shakespeare"})': r
                  for r in with_ckpt}
        run_dir = labels[st.sidebar.selectbox('GPT checkpoint', list(labels))]
    else:
        run_dir = None
    with t1:
        if run_dir:
            _generate(run_dir)
        else:
            st.info('No checkpoints in 04-GPT-2_base/out yet. Train one in the last tab.')
    with t2:
        if run_dir:
            _info(run_dir)
    with t3:
        if run_dir:
            st.caption(f'Logs of {run_dir.name}')
            _curves(run_dir, 'hist')
    with t4:
        _train_tab()
