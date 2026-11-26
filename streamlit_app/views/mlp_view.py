import math

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from core import checkpoints, history, mlp_lm
from views.common import generate_tab, run_history


@st.cache_data
def _splits(block_size):
    data, stoi, itos = mlp_lm.splits(block_size)
    return data, stoi, itos


def _embedding_plot(C, itos):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(C[:, 0], C[:, 1], s=200)
    for i in range(C.shape[0]):
        ax.text(C[i, 0], C[i, 1], itos[i], ha='center', va='center', color='white')
    ax.grid(alpha=0.3)
    ax.set_title('Learned 2-D character embeddings')
    return fig


def render():
    st.title('03 · MLP character-level language model')
    st.markdown('Bengio et al. (2003): the previous `block_size` characters → embedding table **C** → '
                'tanh hidden layer → 27 logits → cross-entropy. Names are split 80 / 10 / 10 into '
                'train / dev / test so progress is measured on held-out names.')

    t0, t1, t2, t3 = st.tabs(['Generate', 'Train', 'Learning-rate search', 'Progress'])
    with t0:
        generate_tab('mlp', 'MLP')
    with t1:
        c1, c2, c3, c4 = st.columns(4)
        block_size = c1.number_input('Context (block_size)', 1, 10, 3)
        n_embd = c2.number_input('Embedding size', 2, 30, 2)
        n_hidden = c3.number_input('Hidden units', 10, 500, 100, step=10)
        batch = c4.number_input('Batch size', 8, 512, 32, step=8)
        c1, c2, c3, c4 = st.columns(4)
        steps = c1.number_input('Steps', 100, 200_000, 20_000, step=1000)
        lr = c2.number_input('Learning rate', 0.001, 1.0, 0.1, format='%.3f')
        decay = c3.checkbox('Divide LR by 10 for the last half', value=True)
        seed = c4.number_input('Seed', 0, 100_000, 2147483647 % 100_000)

        data, stoi, itos = _splits(int(block_size))
        n_params = 27 * n_embd + block_size * n_embd * n_hidden + n_hidden + n_hidden * 27 + 27
        st.caption(f'{n_params:,} parameters · train {data["train"][0].shape[0]:,} / dev '
                   f'{data["dev"][0].shape[0]:,} / test {data["test"][0].shape[0]:,} examples')

        if st.button('Train', type='primary', key='mlp_train'):
            params = mlp_lm.init_params(int(block_size), int(n_embd), int(n_hidden), int(seed))
            bar = st.progress(0.0)
            m1, m2, m3 = st.columns(3)
            ms = [m1.empty(), m2.empty(), m3.empty()]
            chart = st.empty()
            hist, curve, smooth = [], [], None
            eval_every = max(100, int(steps) // 40)
            for row in mlp_lm.train(params, data, int(steps), float(lr),
                                    int(steps) // 2 if decay else None, int(batch), eval_every, int(seed)):
                smooth = row['batch_loss'] if smooth is None else 0.98 * smooth + 0.02 * row['batch_loss']
                if 'dev_loss' in row:
                    pt = {'step': row['step'], 'batch loss (smoothed)': smooth,
                          'train loss': row['train_loss'], 'dev loss': row['dev_loss']}
                    curve.append(pt)
                    hist.append({'step': row['step'], 'loss': row['dev_loss'], 'train_loss': row['train_loss']})
                    bar.progress((row['step'] + 1) / steps, text=f'step {row["step"] + 1:,}/{steps:,}')
                    ms[0].metric('train loss', f'{row["train_loss"]:.4f}')
                    ms[1].metric('dev loss', f'{row["dev_loss"]:.4f}')
                    ms[2].metric('learning rate', f'{row["lr"]:g}')
                    chart.line_chart(pd.DataFrame(curve).set_index('step'))
            test_loss = mlp_lm.split_loss(params, *data['test'])
            dev_loss = hist[-1]['loss']
            samples = mlp_lm.sample_names(params, itos, int(block_size), 15)
            c1, c2 = st.columns(2)
            c1.metric('test loss', f'{test_loss:.4f}', help=f'perplexity {math.exp(test_loss):.2f}')
            c1.write('Sampled names:')
            c1.code('\n'.join(samples))
            if n_embd == 2:
                c2.pyplot(_embedding_plot(params[0].detach(), itos))
            cfg = {'block_size': int(block_size), 'n_embd': int(n_embd), 'n_hidden': int(n_hidden),
                   'steps': int(steps), 'lr': float(lr), 'params': int(n_params)}
            checkpoints.save('mlp', {'kind': 'mlp', 'params': [p.detach().clone() for p in params], 'stoi': stoi,
                                     'itos': itos, 'loss': dev_loss, 'config': cfg,
                                     'desc': f'ctx {block_size}, emb {n_embd}, hidden {n_hidden}',
                                     'metrics': {'dev_loss': dev_loss, 'test_loss': test_loss}})
            history.save_run('mlp', {'block_size': int(block_size), 'n_embd': int(n_embd),
                                     'n_hidden': int(n_hidden), 'batch': int(batch), 'steps': int(steps),
                                     'lr': float(lr), 'decay': decay, 'seed': int(seed), 'params': int(n_params)},
                             hist, {'train_loss': hist[-1]['train_loss'], 'dev_loss': dev_loss,
                                    'test_loss': test_loss}, samples)
            st.success(f'Saved run: dev {dev_loss:.4f} · test {test_loss:.4f}')

    with t2:
        st.markdown('The notebook\'s method: raise the learning rate exponentially from 10⁻³ to 10⁰ over '
                    '1,000 steps and plot the loss. A good LR sits just before the loss starts climbing.')
        if st.button('Run LR search', key='lr_search'):
            data, _, _ = _splits(3)
            with st.spinner('running 1,000 steps...'):
                pts = mlp_lm.lr_search(3, 2, 100, data)
            df = pd.DataFrame(pts, columns=['lr', 'loss'])
            df['loss (smoothed)'] = df['loss'].rolling(25, min_periods=1).mean()
            fig, ax = plt.subplots(figsize=(7, 3.5))
            ax.plot(df['lr'], df['loss'], alpha=0.3, label='loss')
            ax.plot(df['lr'], df['loss (smoothed)'], label='smoothed')
            ax.set_xscale('log')
            ax.set_xlabel('learning rate')
            ax.set_ylim(top=min(df['loss'].max(), 25))
            ax.legend()
            st.pyplot(fig)
            best = df.loc[df['loss (smoothed)'].idxmin(), 'lr']
            st.info(f'Lowest smoothed loss at lr ≈ {best:.3f}')

    with t3:
        run_history('mlp', 'loss', ['train_loss', 'dev_loss', 'test_loss'])
