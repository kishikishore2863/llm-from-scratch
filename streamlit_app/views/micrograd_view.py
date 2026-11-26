import random

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from core import history
from core import micrograd as mg


def _derivatives():
    st.markdown('The slope of $f(x) = 3x^2 - 4x + 5$ as **rise / run** with a small step $h$, '
                'compared with the exact derivative $f\'(x) = 6x - 4$.')
    c1, c2 = st.columns(2)
    x = c1.slider('x', -5.0, 5.0, 3.0, 0.25)
    h = c2.select_slider('h', options=[1.0, 0.1, 0.01, 0.001, 0.0001], value=0.001)
    rise = mg.f(x + h) - mg.f(x)
    slope = rise / h
    m1, m2, m3 = st.columns(3)
    m1.metric('rise = f(x+h) − f(x)', f'{rise:.6f}')
    m2.metric('numerical slope = rise / h', f'{slope:.4f}')
    m3.metric("exact f'(x) = 6x − 4", f'{6 * x - 4:.4f}', delta=f'error {slope - (6 * x - 4):+.2e}',
              delta_color='off')
    xs = np.arange(-5, 5, 0.05)
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(xs, mg.f(xs), label='f(x)')
    ax.plot(xs, mg.f(x) + (6 * x - 4) * (xs - x), '--', label='tangent at x')
    ax.scatter([x], [mg.f(x)], color='red', zorder=3)
    ax.set_ylim(-10, 110)
    ax.legend()
    st.pyplot(fig)


def _graph():
    st.markdown('A single neuron `o = tanh(x1·w1 + x2·w2 + b)` built from `Value` objects. '
                '`o.backward()` fills every node\'s gradient; PyTorch is used to cross-check them.')
    cols = st.columns(5)
    vals = {}
    defaults = {'x1': 2.0, 'x2': 0.0, 'w1': -3.0, 'w2': 1.0, 'b': 6.8813735870195432}
    for col, (k, v) in zip(cols, defaults.items()):
        vals[k] = col.number_input(k, value=v, step=0.5, format='%.4f')
    o, leaves = mg.neuron_example(**vals)
    st.graphviz_chart(mg.to_dot(o), width='stretch')
    t_out, t_grads = mg.torch_neuron_grads(**vals)
    df = pd.DataFrame({'micrograd grad': {k: v.grad for k, v in leaves.items()},
                       'PyTorch grad': t_grads})
    df['match'] = np.isclose(df['micrograd grad'], df['PyTorch grad'])
    c1, c2 = st.columns([1, 2])
    c1.metric('o (micrograd)', f'{o.data:.6f}')
    c1.metric('o (PyTorch)', f'{t_out:.6f}')
    c2.dataframe(df, width='stretch')


def _train():
    st.markdown('Train the notebook\'s `MLP` (built only from `Value`) with squared-error loss and '
                'plain gradient descent. Pick the notebook\'s 4-sample toy set, or a 2-D "moons" '
                'dataset to see the decision boundary it learns.')
    c1, c2, c3, c4 = st.columns(4)
    dataset = c1.selectbox('Dataset', ['Notebook toy set (4 samples)', '2-D moons (classification)'])
    toy = dataset.startswith('Notebook')
    arch = c2.text_input('Hidden layers', '4, 4' if toy else '8, 8')
    steps = c3.number_input('Steps', 10, 2000, 150 if toy else 100, step=10)
    lr = c4.number_input('Learning rate', 0.0001, 1.0, 0.05 if toy else 0.01, format='%.4f')
    seed = st.number_input('Seed', 0, 10_000, 42)

    if not st.button('Train', type='primary', key='mg_train'):
        return
    try:
        hidden = [int(s) for s in arch.replace(' ', '').split(',') if s]
    except ValueError:
        st.error('Hidden layers must be comma-separated integers, e.g. 4, 4')
        return
    random.seed(seed)
    if toy:
        xs, ys = mg.TOY_XS, mg.TOY_YS
    else:
        xs, ys = mg.make_moons(n=60, seed=seed)
    model = mg.MLP(len(xs[0]), hidden + [1])
    st.caption(f'{len(model.parameters())} parameters (every one is a micrograd Value)')

    bar = st.progress(0.0)
    m1, m2, m3 = st.columns(3)
    s_m, l_m, a_m = m1.empty(), m2.empty(), m3.empty()
    chart = st.empty()
    hist = []
    for k, loss, acc in mg.train_mlp(model, xs, ys, int(steps), float(lr)):
        hist.append({'step': k, 'loss': loss, 'accuracy': acc})
        if k % max(1, int(steps) // 50) == 0 or k == steps - 1:
            bar.progress((k + 1) / steps, text=f'step {k + 1}/{steps}')
            s_m.metric('step', k + 1)
            l_m.metric('loss', f'{loss:.4f}')
            a_m.metric('accuracy (sign)', f'{acc:.0%}')
            chart.line_chart(pd.DataFrame(hist).set_index('step')[['loss']])

    preds = [model(x).data for x in xs]
    if toy:
        st.dataframe(pd.DataFrame({'input': [str(x) for x in xs], 'target': ys, 'prediction': preds}),
                     hide_index=True)
    else:
        gx, gy = np.meshgrid(np.linspace(-1.5, 2.5, 35), np.linspace(-1.0, 1.5, 35))
        zz = np.array([model([a, b]).data for a, b in zip(gx.ravel(), gy.ravel())]).reshape(gx.shape)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.contourf(gx, gy, zz, levels=20, cmap='coolwarm', alpha=0.6)
        arr = np.array(xs)
        ax.scatter(arr[:, 0], arr[:, 1], c=ys, cmap='coolwarm', edgecolors='k')
        ax.set_title('Decision boundary learned by the micrograd MLP')
        st.pyplot(fig)
    history.save_run('micrograd', {'dataset': dataset, 'hidden': hidden, 'steps': int(steps), 'lr': float(lr),
                                   'seed': int(seed), 'params': len(model.parameters())},
                     hist, {'final_loss': hist[-1]['loss'], 'final_accuracy': hist[-1]['accuracy']})
    st.success(f'Saved run: final loss {hist[-1]["loss"]:.4f}, accuracy {hist[-1]["accuracy"]:.0%}')


def render():
    st.title('01 · Micrograd: derivatives, backprop & a tiny neural net')
    t1, t2, t3, t4 = st.tabs(['Derivatives', 'Computation graph & backprop', 'Train an MLP', 'Progress'])
    with t1:
        _derivatives()
    with t2:
        _graph()
    with t3:
        _train()
    with t4:
        from views.common import run_history
        run_history('micrograd', 'loss', ['final_loss', 'final_accuracy'])
