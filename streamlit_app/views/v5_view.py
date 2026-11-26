import math
import time

import pandas as pd
import streamlit as st

from core import gpt, v5


@st.cache_resource(max_entries=2)
def _load(run_dir, mtime):
    return v5.LoadedV5(run_dir)


def _model(run_dir):
    return _load(str(run_dir), (run_dir / 'best.pt').stat().st_mtime)


def _plot_curves(run_dir):
    evals, steps = v5.curves(run_dir)
    if not evals and not steps:
        st.info('No training logs yet.')
        return evals, steps
    c1, c2 = st.columns(2)
    if evals:
        ev = pd.DataFrame(evals)
        ev['tokens (M)'] = ev['tokens'] / 1e6
        c1.write('**Validation vs. training loss** (by tokens seen)')
        c1.line_chart(ev.set_index('tokens (M)')[['train_loss', 'val_loss']].dropna(how='all'))
        per_src = [c for c in ev.columns if c.startswith('val_') and c != 'val_loss' and c != 'val_ppl']
        if per_src:
            c1.write('**Validation loss per corpus** (combined model)')
            c1.line_chart(ev.set_index('tokens (M)')[per_src])
    if steps:
        sd = pd.DataFrame(steps)
        sd['tokens (M)'] = sd['tokens'] / 1e6
        sd = sd.set_index('tokens (M)')
        c2.write('**Training loss per step**')
        c2.line_chart(sd[['loss']])
        c1.write('**Learning rate** (warmup + cosine decay)')
        c1.line_chart(sd[['lr']])
        c2.write('**Gradient norm** (clipped at 1.0) and **throughput**')
        c2.line_chart(sd[['grad_norm']])
        c2.line_chart(sd[['tokens_per_sec']])
    return evals, steps


def _generate(run_dir):
    m = _model(run_dir)
    default = 'Once upon a time' if m.cfg.corpus in ('tinystories', 'combined') else 'ROMEO:'
    prompt = st.text_area('Prompt', default, height=80, max_chars=1000, key=f'v5_prompt_{run_dir.name}')
    c1, c2, c3, c4, c5 = st.columns(5)
    mode = c1.radio('Decoding', ['sampling', 'greedy'], horizontal=True, key='v5_mode')
    temperature = 0.0 if mode == 'greedy' else c2.slider('Temperature', 0.1, 2.0, 0.8, 0.05, key='v5_t')
    top_k = c3.slider('Top-k (0 = off)', 0, 200, 50, disabled=mode == 'greedy', key='v5_k')
    top_p = c4.slider('Top-p (1 = off)', 0.1, 1.0, 0.95, 0.05, disabled=mode == 'greedy', key='v5_p')
    max_new = c5.number_input('Max new tokens', 10, 1500, 400 if m.cfg.tokenizer == 'char' else 250, step=10,
                              key='v5_n')
    seed = st.number_input('Seed', 0, 1_000_000, 42, key='v5_seed')
    if st.button('Generate', type='primary', key='v5_generate'):
        out, info = st.empty(), st.empty()
        text, n, tps = '', 0, 0.0
        for text, n, tps in m.stream(prompt, int(max_new), temperature, top_k or None,
                                     None if top_p >= 1.0 else top_p, int(seed)):
            out.markdown(f'**{prompt}**{text}'.replace('\n', '  \n'))
            info.caption(f'{n} tokens · {tps:.0f} tokens/s on {m.device}')
        info.caption(f'{n} tokens · {tps:.0f} tokens/s on {m.device} · done')


def _fmt(v, nd=4):
    return '-' if v is None else (f'{v:,.{nd}f}' if isinstance(v, float) else f'{v:,}')


def _results(run_dir):
    s = v5.summary(run_dir)
    man = v5.manifest(run_dir) or {}
    cfg = (man.get('config') or {})
    if not s:
        st.info('This run has not finished yet; results appear when training ends.')
    else:
        st.write('**Held-out quality** (full pass over the split, best checkpoint)')
        c = st.columns(4)
        c[0].metric('Test loss', _fmt(s['test_loss']))
        c[1].metric('Test perplexity', _fmt(s['test_ppl'], 3))
        c[2].metric('Test bits / char', _fmt(s['test_bpc']),
                    help='Tokenizer-independent: comparable between char and BPE models')
        c[3].metric('Val loss / bpc', f'{s["val_loss"]:.4f} / {s["val_bpc"]:.4f}')
        srcs = [k[:-len('_test_loss')] for k in s if k.endswith('_test_loss') and k != 'test_loss']
        if srcs:
            st.write('**Per corpus** (the same model scored on each source separately)')
            st.dataframe(pd.DataFrame([{'corpus': v5.CORPORA.get(n, n),
                                        'test loss': round(s[f'{n}_test_loss'], 4),
                                        'test ppl': round(s[f'{n}_test_ppl'], 3),
                                        'test bpc': round(s[f'{n}_test_bpc'], 4),
                                        'val bpc': round(s[f'{n}_val_bpc'], 4)} for n in srcs]),
                         hide_index=True, width='stretch')
            if s.get('mix'):
                st.caption(f'Training mix: {s["mix"]}')
        st.write('**Cost & efficiency**')
        c = st.columns(5)
        c[0].metric('Parameters', f'{s["params"] / 1e6:.2f} M')
        c[1].metric('Training time', f'{s["train_seconds"] / 60:.1f} min')
        c[2].metric('Train throughput', f'{_fmt(s.get("train_tokens_per_sec"), 0)} tok/s')
        c[3].metric('Peak train memory', f'{_fmt(s.get("peak_train_mem_MB"), 0)} MB')
        c[4].metric('Tokens seen', f'{s["tokens_seen"] / 1e6:.1f} M')
        c = st.columns(5)
        c[0].metric('First-token latency', f'{s["first_token_ms"]:.1f} ms')
        c[1].metric('Per-token latency', f'{s["per_token_ms"]:.1f} ms')
        c[2].metric('Generation speed', f'{s["gen_tokens_per_sec"]:.0f} tok/s')
        c[3].metric('Best step / steps', f'{s["best_step"]:,} / {s["steps"]:,}')
        c[4].metric('Early stopped', 'yes' if s['stopped_early'] else 'no')
        st.write('**Generation checks** (fixed prompts, fixed seed)')
        c = st.columns(4)
        c[0].metric('Sampled distinct-2', _fmt(s.get('sampled_distinct_2'), 3), help='higher = less repetitive')
        c[1].metric('Sampled repeated 4-grams', _fmt(s.get('sampled_repeated_4gram_rate'), 3))
        c[2].metric('Greedy repeated 4-grams', _fmt(s.get('greedy_repeated_4gram_rate'), 3))
        if s.get('sampled_13gram_in_train') is not None:
            c[3].metric('Sampled 13-grams copied from train', f'{s["sampled_13gram_in_train"]:.1%}',
                        help='memorisation check: share of generated word 13-grams found verbatim in training data')
    with st.expander('Configuration & reproducibility (manifest.json)'):
        if man:
            st.write(f'git `{(man.get("git") or {}).get("commit")}` (dirty: {(man.get("git") or {}).get("dirty")}) · '
                     f'torch {man["env"]["torch"]} · {man["env"].get("gpu") or man["device"]}')
            st.json(cfg, expanded=False)
    card = v5.data_card(cfg.get('corpus', ''))
    if card:
        with st.expander(f'Dataset card: {card["name"]}'):
            st.markdown(f'**Licence:** {card["license"]}  \n**Domain:** {card["domain"]}  \n'
                        f'**Source:** {card["source"]}')
            st.dataframe(pd.DataFrame(card['splits']).T, width='stretch')
            st.write('Preprocessing:')
            st.markdown('\n'.join(f'1. {p}' for p in card['preprocessing']))
            st.write('Cleaning stats:', card['stats'])
            st.write('Leakage audit (share of val/test word 13-grams also in train):', card['leakage_13gram'])
        meta = v5.tokenizer_meta(cfg['corpus'], cfg['tokenizer'])
        if meta:
            with st.expander(f'Tokenizer: {cfg["tokenizer"]}'):
                st.write(f'vocab {meta["vocab_size"]:,} ({meta.get("vocab_used_in_train", "?")} used in train) · '
                         f'trained on the train split only in {meta["train_seconds"]}s')
                st.dataframe(pd.DataFrame(meta['splits']).T, width='stretch')


def _compare(runs):
    rows = []
    for r in runs:
        s = v5.summary(r)
        if s:
            rows.append({'run': r.name, 'corpus': v5.CORPORA.get(s['corpus'], s['corpus']),
                         'tokenizer': s['tokenizer'], 'params (M)': round(s['params'] / 1e6, 2),
                         'test loss': round(s['test_loss'], 4), 'test ppl': round(s['test_ppl'], 3),
                         'test bpc': round(s['test_bpc'], 4),
                         'Shakespeare bpc': round(s.get('shakespeare_test_bpc', s['test_bpc'] if s['corpus'] == 'shakespeare'
                                                        else float('nan')), 4),
                         'TinyStories bpc': round(s.get('tinystories_test_bpc', s['test_bpc'] if s['corpus'] == 'tinystories'
                                                        else float('nan')), 4),
                         'train min': round(s['train_seconds'] / 60, 1),
                         'gen tok/s': round(s['gen_tokens_per_sec']), 'copied 13-grams':
                             f'{s["sampled_13gram_in_train"]:.1%}' if s.get('sampled_13gram_in_train') is not None
                             else '-'})
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
        st.caption('Perplexity is per token, so it is only comparable between runs with the same tokenizer; '
                   'bits per character (bpc) is comparable across tokenizers.')


def _train_tab():
    st.markdown('Launch `05-MiniGPT_v5/train.py` on either corpus and watch it learn. Defaults come from '
                '`05-MiniGPT_v5/configs/<corpus>.json`; the run lands in `05-MiniGPT_v5/runs/<run>/`.')
    corpus = st.selectbox('Corpus', list(v5.CORPORA), format_func=v5.CORPORA.get, key='v5_corpus')
    d = v5.config_defaults(corpus)
    if not v5.corpus_ready(corpus, d['tokenizer']):
        st.warning(f'Data not prepared. Run in 05-MiniGPT_v5/: `python prepare_data.py --corpus {corpus}` and '
                   f'`python tokenizer.py --corpus {corpus} --tokenizer {d["tokenizer"]}`')
        return
    with st.form('v5_launch'):
        c1, c2, c3, c4 = st.columns(4)
        run = c1.text_input('Run name', f'v5_{corpus}_{time.strftime("%m%d_%H%M")}')
        n_layer = c2.number_input('Layers', 1, 12, d['n_layer'])
        n_head = c3.number_input('Heads', 1, 12, d['n_head'])
        n_embd = c4.number_input('Embedding size (divisible by heads)', 32, 768, d['n_embd'], step=32)
        c1, c2, c3, c4 = st.columns(4)
        block = c1.number_input('Context length', 32, 512, d['block_size'], step=32)
        max_tok = c2.number_input('Token budget (M)', 1, 500, 10)
        lr = c3.number_input('Peak learning rate', 1e-5, 1e-2, d['lr'], format='%.5f')
        dropout = c4.number_input('Dropout', 0.0, 0.5, d['dropout'], 0.05)
        share = None
        if corpus == 'combined':
            share = st.slider('Share of Shakespeare in training batches', 0.01, 0.5, 0.05, 0.01,
                              help='Shakespeare is only ~0.5% of the text; too high a share over-fits it')
        go = st.form_submit_button('Start training', type='primary')
    if go:
        busy = [r for r in v5.list_runs() if (i := v5.launch_info(r)) and gpt.is_running(i['pid'])]
        if busy:
            st.warning(f'{busy[0].name} is still running; stop it first.')
        elif n_embd % n_head:
            st.error('Embedding size must be divisible by the number of heads.')
        elif (v5.RUNS / run).exists():
            st.error(f'runs/{run} already exists - pick another name.')
        else:
            v5.launch(corpus, run, {'n_layer': n_layer, 'n_head': n_head, 'n_embd': n_embd, 'block_size': block,
                                    'max_tokens': int(max_tok * 1e6), 'lr': lr, 'dropout': dropout,
                                    'eval_every_tokens': max(250_000, int(max_tok * 1e6) // 25),
                                    **({'mix': f'shakespeare={share},tinystories={1 - share:.2f}'} if share else {})})
            st.session_state['v5_live'] = run
            st.rerun()
    live = [r for r in v5.list_runs() if v5.launch_info(r)]
    if live:
        names = [r.name for r in live]
        cur = st.session_state.get('v5_live')
        pick = st.selectbox('Dashboard-launched runs', names, index=names.index(cur) if cur in names else 0)
        _monitor(v5.RUNS / pick)


@st.fragment(run_every=2)
def _monitor(run_dir):
    info = v5.launch_info(run_dir)
    running = gpt.is_running(info['pid'])
    evals, steps = v5.curves(run_dir)
    done = v5.summary(run_dir) is not None
    seen = steps[-1]['tokens'] if steps else 0
    total = info.get('max_tokens') or 1
    if done:
        seen = total
    frac = 1.0 if done else min(1.0, seen / total)
    el = time.time() - info['started']
    status = '✅ finished' if done else ('🟢 running' if running else '⚠️ stopped')
    eta = f' · ETA ~{el / frac * (1 - frac):.0f}s' if running and 0.02 < frac < 1 else ''
    st.progress(frac, text=f'{status} · {seen / 1e6:.1f}M / {total / 1e6:.0f}M tokens · {el:.0f}s{eta}')
    c = st.columns(4)
    if steps:
        c[0].metric('batch loss', f'{steps[-1]["loss"]:.4f}')
        c[1].metric('tokens / s', f'{steps[-1]["tokens_per_sec"]:,.0f}')
    if evals:
        c[2].metric('val loss', f'{evals[-1]["val_loss"]:.4f}')
        c[3].metric('val perplexity', f'{math.exp(evals[-1]["val_loss"]):.2f}')
    _plot_curves(run_dir)
    if running and st.button('Stop run', key=f'v5_stop_{run_dir.name}'):
        gpt.stop_run(info['pid'])
    with st.expander('Console output', expanded=not steps):
        st.code(gpt.tail(run_dir / 'stdout.log') or '(starting...)')


def render():
    st.title('05 · MiniGPT v5: Tiny Shakespeare & TinyStories')
    st.caption('Three ways: one model per corpus, or one combined GPT-2-architecture model trained on both '
               '(shared BPE, Shakespeare up-sampled in the batch mix, validation tracked per corpus).')
    st.markdown('The next version of the GPT: our own data pipeline (cleaning, de-duplication, '
                'document-level train/val/test split, leakage audit), our own tokenizers (character and '
                'byte-level BPE), hand-written causal attention, and a training engine with early stopping, '
                'checkpoint/resume and a reproducibility manifest. Trained on **both** corpora.')
    runs = v5.list_runs()
    done = [r for r in runs if (r / 'best.pt').exists()]
    run_dir = None
    if done:
        labels = {}
        for r in done:
            cfg = (v5.manifest(r) or {}).get('config', {})
            labels[f'{r.name}  ({v5.CORPORA.get(cfg.get("corpus"), "?")}, {cfg.get("tokenizer", "?")})'] = r
        run_dir = labels[st.sidebar.selectbox('v5 run', list(labels))]
    t1, t2, t3, t4, t5 = st.tabs(['Generate', 'Results', 'Training progress', 'Samples', 'Train & watch live'])
    with t1:
        if run_dir:
            _generate(run_dir)
        else:
            st.info('No trained v5 model yet - train one in the last tab.')
    with t2:
        _compare(done)
        if run_dir:
            st.divider()
            st.subheader(run_dir.name)
            _results(run_dir)
    with t3:
        if run_dir:
            _plot_curves(run_dir)
    with t4:
        if run_dir:
            md = v5.samples_md(run_dir)
            st.markdown(md) if md else st.info('No samples yet.')
    with t5:
        _train_tab()
