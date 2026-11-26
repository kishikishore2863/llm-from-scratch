import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from core import bigram, checkpoints, history
from views.common import generate_tab, run_history


@st.cache_data
def _data():
    words = bigram.load_words()
    stoi, itos = bigram.vocab(words)
    N = bigram.count_matrix(words, stoi)
    xs, ys = bigram.bigram_dataset(words, stoi)
    return words, stoi, itos, N, xs, ys


def _heatmap(N, itos):
    fig, ax = plt.subplots(figsize=(14, 14))
    ax.imshow(N, cmap='Blues')
    for i in range(27):
        for j in range(27):
            ax.text(j, i, itos[i] + itos[j], ha='center', va='bottom', color='gray', fontsize=7)
            ax.text(j, i, N[i, j].item(), ha='center', va='top', color='gray', fontsize=7)
    ax.axis('off')
    return fig


def render():
    st.title('02 · makemore: bigram character language model')
    words, stoi, itos, N, xs, ys = _data()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('names', f'{len(words):,}')
    c2.metric('bigrams', f'{len(xs):,}')
    c3.metric('shortest / longest', f'{min(map(len, words))} / {max(map(len, words))}')
    c4.metric('vocabulary', '27 (a-z + ".")')

    if not checkpoints.list_ckpts('bigram'):            # ship a ready-to-run model, like the GPT checkpoints
        checkpoints.save('bigram', {'kind': 'bigram', 'P': bigram.count_probs(N, 1), 'stoi': stoi, 'itos': itos,
                                    'desc': 'count model, add-1 smoothing',
                                    'loss': bigram.nll(bigram.count_probs(N, 1), xs, ys),
                                    'config': {'type': 'count', 'smoothing': 1}}, name='count_model')
    t0, t1, t2, t3 = st.tabs(['Generate', 'Counting model', 'Neural model (train)', 'Progress'])
    with t0:
        generate_tab('bigram', 'Bigram')
    with t1:
        smoothing = st.slider('Add-k smoothing', 0, 10, 1, help='"fake counts" added to every bigram')
        P = bigram.count_probs(N, smoothing)
        loss = bigram.nll(P, xs, ys) if smoothing > 0 or (N > 0).all() else float('inf')
        st.metric('Average negative log-likelihood (training set)', f'{loss:.4f}')
        st.write('Names sampled from the count table:')
        st.code('\n'.join(bigram.sample_names(P, itos, 12)))
        with st.expander('27 × 27 bigram count table', expanded=False):
            st.pyplot(_heatmap(N, itos))

    with t2:
        st.markdown('`one_hot(x) @ W → exp → normalise` (softmax), trained by gradient descent on the '
                    'average NLL. With enough steps it converges to the counting model.')
        c1, c2, c3 = st.columns(3)
        steps = c1.number_input('Steps', 10, 1000, 200, step=10)
        lr = c2.number_input('Learning rate', 0.1, 200.0, 50.0)
        reg = c3.number_input('L2 regularisation', 0.0, 1.0, 0.01, format='%.3f',
                              help='plays the role of count smoothing')
        if st.button('Train', type='primary', key='bigram_train'):
            target = bigram.nll(bigram.count_probs(N, 1), xs, ys)
            bar = st.progress(0.0)
            metric = st.empty()
            chart = st.empty()
            hist = []
            W = None
            for i, loss, W in bigram.train_neural(xs, ys, int(steps), float(lr), float(reg)):
                hist.append({'step': i, 'loss': loss, 'count model': target})
                if i % max(1, int(steps) // 40) == 0 or i == steps - 1:
                    bar.progress((i + 1) / steps, text=f'step {i + 1}/{steps}')
                    metric.metric('loss', f'{loss:.4f}', delta=f'{loss - target:+.4f} vs count model',
                                  delta_color='inverse')
                    chart.line_chart(pd.DataFrame(hist).set_index('step'))
            P_nn = bigram.probs_from_W(W)
            nn_loss = bigram.nll(P_nn, xs, ys)
            samples = bigram.sample_names(P_nn, itos, 12)
            st.write('Names sampled from the trained network:')
            st.code('\n'.join(samples))
            checkpoints.save('bigram', {'kind': 'bigram', 'P': P_nn, 'stoi': stoi, 'itos': itos, 'loss': nn_loss,
                                        'desc': f'neural, {int(steps)} steps, lr {float(lr):g}',
                                        'config': {'type': 'neural', 'steps': int(steps), 'lr': float(lr),
                                                   'reg': float(reg)}})
            history.save_run('bigram', {'steps': int(steps), 'lr': float(lr), 'reg': float(reg)}, hist,
                             {'neural_loss': nn_loss, 'count_loss': target}, samples)
            st.success(f'Saved run: neural NLL {nn_loss:.4f} (count model {target:.4f})')

    with t3:
        run_history('bigram', 'loss', ['neural_loss', 'count_loss'])
