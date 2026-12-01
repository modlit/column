"""Curve readouts shared by ref.py and test_ref.py (mirrors cases.rs)."""

import numpy as np


def peak(t, c):
    """Parabolic interpolation around the sample maximum: (height, time)."""
    i = int(np.argmax(c))
    if 0 < i < len(c) - 1:
        a, b, d = c[i - 1], c[i], c[i + 1]
        den = a - 2 * b + d
        off = 0.5 * (a - d) / den if den != 0 else 0.0
        return float(b - 0.25 * (a - d) * off), float(t[i] + off * (t[i + 1] - t[i]))
    return float(c[i]), float(t[i])


def crossing(t, c, level):
    """Linear interpolation at the first upward crossing of level."""
    j = int(np.argmax(np.asarray(c) >= level))
    if j == 0:
        return float(t[0])
    return float(t[j - 1] + (level - c[j - 1]) / (c[j] - c[j - 1]) * (t[j] - t[j - 1]))


def area(t, c):
    return float(np.trapezoid(c, t))


def moment1(t, c):
    return float(np.trapezoid(np.asarray(c) * t, t))
