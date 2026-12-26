"""DeepSurv in plain NumPy: a small neural network trained on the Cox likelihood.

A Cox model says log risk = x . beta. DeepSurv replaces the straight line with a
network and keeps the same loss, so it can learn curves and interactions.
Written out by hand so that every step can be read; there is no framework here.
"""
from __future__ import annotations

import numpy as np


def cox_loss_and_gradient(risk, time, event):
    """Negative partial log-likelihood per event, and its slope for each person.

    Breslow handling of ties: everyone still under observation at a death time is
    in the comparison set for that death.
    """
    order = np.argsort(-time, kind="stable")
    r, t, e = risk[order], time[order], event[order].astype(float)
    top = r.max()
    exp = np.exp(r - top)
    # For ties, every member of the tied block shares the block's full total.
    last = np.searchsorted(-t, -t, side="right") - 1
    first = np.searchsorted(-t, -t, side="left")
    at_risk = np.cumsum(exp)[last]
    n_events = max(e.sum(), 1.0)
    loss = -(e * (r - top - np.log(at_risk))).sum() / n_events
    # Each person appears in the comparison set of every death at or before their own time.
    share = e / at_risk
    total = np.cumsum(share[::-1])[::-1][first]
    grad = np.empty_like(r)
    grad[order] = (exp * total - e) / n_events
    return loss, grad


class DeepSurv:
    """Fully connected network with ReLU layers, dropout, weight decay and Adam."""

    def __init__(self, hidden=(32, 16), learning_rate=1e-3, weight_decay=1e-3, dropout=0.2,
                 epochs=60, batch_size=1024, seed=0):
        self.hidden, self.learning_rate, self.weight_decay = tuple(hidden), learning_rate, weight_decay
        self.dropout, self.epochs, self.batch_size, self.seed = dropout, epochs, batch_size, seed

    def _forward(self, x, rng=None):
        """Return the output and what the backward pass needs."""
        cache = [x]
        for i, (w, b) in enumerate(zip(self.w, self.b)):
            x = x @ w + b
            if i < len(self.w) - 1:
                x = np.maximum(x, 0)
                if rng is not None and self.dropout:
                    x = x * (rng.random(x.shape) >= self.dropout) / (1 - self.dropout)
                cache.append(x)
        return x[:, 0], cache

    def _backward(self, cache, grad):
        gw, gb = [None] * len(self.w), [None] * len(self.w)
        g = grad[:, None]
        for i in reversed(range(len(self.w))):
            gw[i], gb[i] = cache[i].T @ g, g.sum(0)
            if i:
                # A zero activation came from ReLU or dropout; either way no slope passes.
                g = (g @ self.w[i].T) * (cache[i] > 0)
                if self.dropout and self._training:
                    g = g / (1 - self.dropout)
        return gw, gb

    def fit(self, x, time, event):
        x, time, event = np.asarray(x, float), np.asarray(time, float), np.asarray(event, float)
        rng = np.random.default_rng(self.seed)
        sizes = [x.shape[1], *self.hidden, 1]
        self.w = [rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self.w[-1] *= 0.1
        params = self.w + self.b
        m, v = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
        step, self._training = 0, True
        for _ in range(self.epochs):
            for batch in np.array_split(rng.permutation(len(x)), max(1, len(x) // self.batch_size)):
                if event[batch].sum() == 0:
                    continue
                risk, cache = self._forward(x[batch], rng)
                _, grad = cox_loss_and_gradient(risk, time[batch], event[batch])
                gw, gb = self._backward(cache, grad)
                step += 1
                for j, (p, g) in enumerate(zip(params, gw + gb)):
                    m[j] = 0.9 * m[j] + 0.1 * g
                    v[j] = 0.999 * v[j] + 0.001 * g * g
                    p -= self.learning_rate * (m[j] / (1 - 0.9 ** step)) / (np.sqrt(v[j] / (1 - 0.999 ** step)) + 1e-8)
                    if j < len(self.w):
                        p -= self.learning_rate * self.weight_decay * p
        self._training = False
        return self

    def predict(self, x):
        return self._forward(np.asarray(x, float))[0]
