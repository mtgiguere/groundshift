"""Student's t distribution's two-sided p, cell by cell, without scipy.

A least-squares slope's test (core/imagery/restrend.py's rain fit) reads its t
against Student's t with n - 2 degrees of freedom. The two-sided p is the
regularized incomplete beta function I_x(df/2, 1/2) at x = df / (df + t²),
computed by its continued fraction with Lentz's method, read from the other side
(1 - I_{1-x}(b, a)) where x is large, as Numerical Recipes does (Press et al.,
Numerical Recipes in C, 2nd ed., 1992, sections 5.2 and 6.4). The tests check it
against the exact distributions for 1 and 2 degrees of freedom, NIST's table, and
the normal (tests/unit/core/imagery/test_student_t.py).
"""

from __future__ import annotations

import math

import numpy as np

_ITERATIONS = 300
_EPSILON = 1e-15
_TINY = 1e-300
_LGAMMA = np.vectorize(math.lgamma, otypes=[float])


def two_sided_p(t: np.ndarray, df: np.ndarray) -> np.ndarray:
    """P(|T| >= |t|) for T Student's t with df degrees of freedom, cell by cell.
    NaN where t is NaN or df is not positive."""
    t = np.abs(np.asarray(t, dtype=float))
    df = np.asarray(df, dtype=float)
    t, df = np.broadcast_arrays(t, df)
    p = np.full(t.shape, np.nan)
    valid = np.isfinite(df) & (df > 0) & ~np.isnan(t)
    endless = valid & np.isinf(t)
    p[endless] = 0.0
    finite = valid & ~endless
    if finite.any():
        nu = df[finite]
        x = nu / (nu + t[finite] ** 2)
        p[finite] = _incomplete_beta(x, nu / 2.0, np.full_like(nu, 0.5))
    return p[()] if p.ndim == 0 else p


def _incomplete_beta(x: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """I_x(a, b), each element. The continued fraction converges fast for x below
    (a + 1) / (a + b + 2); above it, I_x(a, b) = 1 - I_{1-x}(b, a)."""
    out = np.empty_like(x)
    edge0, edge1 = x <= 0, x >= 1
    out[edge0], out[edge1] = 0.0, 1.0
    inner = ~(edge0 | edge1)
    if not inner.any():
        return out
    x, a, b = x[inner], a[inner], b[inner]
    swap = x > (a + 1) / (a + b + 2)
    xs, as_, bs = np.where(swap, 1 - x, x), np.where(swap, b, a), np.where(swap, a, b)
    log_front = (
        _LGAMMA(as_ + bs) - _LGAMMA(as_) - _LGAMMA(bs) + as_ * np.log(xs) + bs * np.log1p(-xs)
    )
    value = np.exp(log_front) * _fraction(xs, as_, bs) / as_
    out[inner] = np.where(swap, 1 - value, value)
    return out


def _fraction(x: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The incomplete beta's continued fraction by Lentz's method (Numerical
    Recipes' betacf), every element at once."""
    qab, qap, qam = a + b, a + 1, a - 1
    c = np.ones_like(x)
    d = 1 - qab * x / qap
    d = 1 / np.where(np.abs(d) < _TINY, _TINY, d)
    h = d.copy()
    for m in range(1, _ITERATIONS + 1):
        m2 = 2 * m
        for aa in (
            m * (b - m) * x / ((qam + m2) * (a + m2)),
            -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2)),
        ):
            d = 1 + aa * d
            d = 1 / np.where(np.abs(d) < _TINY, _TINY, d)
            c = 1 + aa / c
            c = np.where(np.abs(c) < _TINY, _TINY, c)
            step = d * c
            h = h * step
        if np.all(np.abs(step - 1) < _EPSILON):
            break
    return h
