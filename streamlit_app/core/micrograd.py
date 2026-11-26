"""01 - Micrograd, as a reusable module.

The Value / Neuron / Layer / MLP code is taken from 01-micrograd/01_micrograd_backprop.ipynb
(final version, after the "+= gradient accumulation" fix and the extra operators). The notebook
itself is not modified; this file only packages the same code so the dashboard can train it.
"""
import math
import random


class Value:

    def __init__(self, data, _children=(), _op='', label=''):
        self.data = data
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op
        self.label = label

    def __repr__(self):
        return f"Value(data = {self.data})"

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), '+')

        def _backward():
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), '*')

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def __neg__(self):  # -self
        return self * -1

    def __sub__(self, other):  # self - other
        return self + (-other)

    def __truediv__(self, other):  # self / other
        return self * other ** -1

    def __pow__(self, other):
        assert isinstance(other, (int, float)), "only supporting int/float powers for now"
        out = Value(self.data ** other, (self,), f'**{other}')

        def _backward():
            self.grad += other * (self.data ** (other - 1)) * out.grad
        out._backward = _backward
        return out

    def __rmul__(self, other):
        return self * other

    def __radd__(self, other):
        return self + other

    def __rsub__(self, other):  # other - self
        return other + (-self)

    def __rtruediv__(self, other):  # other / self
        return other * self ** -1

    def exp(self):
        x = self.data
        out = Value(math.exp(x), (self,), 'exp')

        def _backward():
            self.grad += out.data * out.grad
        out._backward = _backward
        return out

    def tanh(self):
        x = self.data
        t = (math.exp(2 * x) - 1) / (math.exp(2 * x) + 1)
        out = Value(t, (self,), 'tanh')

        def _backward():
            self.grad += (1 - t ** 2) * out.grad
        out._backward = _backward
        return out

    def backward(self):
        topo = []
        visited = set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        build_topo(self)
        self.grad = 1.0
        for node in reversed(topo):
            node._backward()


class Neuron:

    def __init__(self, nin):
        self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]
        self.b = Value(random.uniform(-1, 1))

    def __call__(self, x):
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        return act.tanh()

    def parameters(self):
        return self.w + [self.b]


class Layer:

    def __init__(self, nin, nout):
        self.neurons = [Neuron(nin) for _ in range(nout)]

    def __call__(self, x):
        outs = [n(x) for n in self.neurons]
        return outs[0] if len(outs) == 1 else outs

    def parameters(self):
        return [p for neuron in self.neurons for p in neuron.parameters()]


class MLP:

    def __init__(self, nin, nouts):
        sz = [nin] + nouts
        self.layers = [Layer(sz[i], sz[i + 1]) for i in range(len(nouts))]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]


# ----------------------------------------------------------------------------- dashboard helpers

def f(x):
    """The example function from the notebook's derivative section."""
    return 3 * x ** 2 - 4 * x + 5


def trace(root):
    nodes, edges = set(), set()

    def build(v):
        if v not in nodes:
            nodes.add(v)
            for child in v._prev:
                edges.add((child, v))
                build(child)
    build(root)
    return nodes, edges


def to_dot(root):
    """Same picture as the notebook's draw_dot, but returned as DOT source
    (st.graphviz_chart renders it in the browser, so no graphviz binary is needed)."""
    nodes, edges = trace(root)
    lines = ['digraph G {', 'rankdir=LR;', 'node [fontname="Helvetica", fontsize=10];']
    for n in nodes:
        uid = str(id(n))
        label = f"{{ {n.label or ' '} | data {n.data:.4f} | grad {n.grad:.4f} }}"
        lines.append(f'"{uid}" [label="{label}", shape=record];')
        if n._op:
            lines.append(f'"{uid}{n._op}" [label="{n._op}"];')
            lines.append(f'"{uid}{n._op}" -> "{uid}";')
    for n1, n2 in edges:
        lines.append(f'"{id(n1)}" -> "{id(n2)}{n2._op}";')
    lines.append('}')
    return '\n'.join(lines)


def neuron_example(x1=2.0, x2=0.0, w1=-3.0, w2=1.0, b=6.8813735870195432):
    """The single-neuron example from the notebook; returns (output, leaf dict)."""
    x1, x2 = Value(x1, label='x1'), Value(x2, label='x2')
    w1, w2 = Value(w1, label='w1'), Value(w2, label='w2')
    b = Value(b, label='b')
    x1w1 = x1 * w1; x1w1.label = 'x1*w1'
    x2w2 = x2 * w2; x2w2.label = 'x2*w2'
    x1w1x2w2 = x1w1 + x2w2; x1w1x2w2.label = 'x1*w1 + x2*w2'
    n = x1w1x2w2 + b; n.label = 'n'
    o = n.tanh(); o.label = 'o'
    o.backward()
    return o, {'x1': x1, 'x2': x2, 'w1': w1, 'w2': w2, 'b': b}


def torch_neuron_grads(x1=2.0, x2=0.0, w1=-3.0, w2=1.0, b=6.8813735870195432):
    """PyTorch cross-check (same as the notebook's 'Experimenting same idea using pytorch')."""
    import torch
    t = {k: torch.tensor([v], dtype=torch.double, requires_grad=True)
         for k, v in dict(x1=x1, x2=x2, w1=w1, w2=w2, b=b).items()}
    o = torch.tanh(t['x1'] * t['w1'] + t['x2'] * t['w2'] + t['b'])
    o.backward()
    return o.item(), {k: v.grad.item() for k, v in t.items()}


TOY_XS = [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5], [0.5, 1.0, 1.0], [1.0, 1.0, -1.0]]
TOY_YS = [1.0, -1.0, -1.0, 1.0]


def make_moons(n=60, noise=0.1, seed=0):
    """Two interleaving half circles, labels +1 / -1 (no sklearn needed)."""
    rng = random.Random(seed)
    xs, ys = [], []
    for i in range(n):
        t = math.pi * rng.random()
        if i % 2 == 0:
            x, y, lab = math.cos(t), math.sin(t), 1.0
        else:
            x, y, lab = 1 - math.cos(t), 0.5 - math.sin(t), -1.0
        xs.append([x + rng.gauss(0, noise), y + rng.gauss(0, noise)])
        ys.append(lab)
    return xs, ys


def train_mlp(model, xs, ys, steps, lr):
    """Squared-error training loop from the notebook. Yields (step, loss, accuracy) every step."""
    for k in range(steps):
        ypred = [model(x) for x in xs]
        loss = sum((yout - ygt) ** 2 for ygt, yout in zip(ys, ypred))
        for p in model.parameters():
            p.grad = 0.0
        loss.backward()
        for p in model.parameters():
            p.data += -lr * p.grad
        acc = sum((yp.data > 0) == (yt > 0) for yp, yt in zip(ypred, ys)) / len(ys)
        yield k, loss.data, acc
