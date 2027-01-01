"""Scoring rules and significance tests for probability forecasts.

Every function takes plain arrays: ``p`` is the forecast probability and ``y`` is the 0/1 outcome.
"""

import numpy as np
from scipy.special import stdtr


def _arrays(*xs):
    return [np.asarray(x, float) for x in xs]


def brier(p, y):
    """Mean squared error of the probabilities. Lower is better; always saying 0.5 scores 0.25."""
    p, y = _arrays(p, y)
    return float(np.mean((p - y) ** 2))


def log_loss(p, y, eps=1e-6):
    p, y = _arrays(p, y)
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _bins(p, n_bins):
    edges = np.linspace(0, 1, n_bins + 1)[1:-1]
    idx = np.digitize(p, edges)
    return [idx == k for k in range(n_bins) if np.any(idx == k)]


def murphy_decomposition(p, y, n_bins=10):
    """Split the Brier score into reliability - resolution + uncertainty (Murphy 1973).

    Reliability is miscalibration (lower is better). Resolution is sharpness that tracks outcomes
    (higher is better). Binning makes the split approximate; ``gap`` is what it leaves over.
    """
    p, y = _arrays(p, y)
    base = y.mean()
    rel = res = 0.0
    for m in _bins(p, n_bins):
        w = m.mean()
        rel += w * (p[m].mean() - y[m].mean()) ** 2
        res += w * (y[m].mean() - base) ** 2
    unc = base * (1 - base)
    bs = brier(p, y)
    return {"brier": bs, "reliability": rel, "resolution": res, "uncertainty": unc, "gap": bs - (rel - res + unc)}


def expected_calibration_error(p, y, n_bins=10):
    p, y = _arrays(p, y)
    return float(sum(m.mean() * abs(p[m].mean() - y[m].mean()) for m in _bins(p, n_bins)))


def diebold_mariano(loss_a, loss_b, lag=0):
    """Test whether two forecasts are equally accurate (Diebold & Mariano 1995).

    Pass per-game losses, e.g. ``(p - y) ** 2``. A negative statistic means A was more accurate.
    Uses Newey-West variance with ``lag`` and the Harvey-Leybourne-Newbold small-sample correction.
    """
    a, b = _arrays(loss_a, loss_b)
    d = a - b
    n = len(d)
    e = d - d.mean()
    var = np.mean(e**2)
    for k in range(1, lag + 1):
        var += 2 * (1 - k / (lag + 1)) * np.sum(e[k:] * e[:-k]) / n
    if var <= 0:
        return {"stat": 0.0, "p_value": 1.0, "mean_diff": float(d.mean()), "n": n}
    stat = d.mean() / np.sqrt(var / n) * np.sqrt((n - 1) / n)
    return {
        "stat": float(stat),
        "p_value": float(2 * stdtr(n - 1, -abs(stat))),
        "mean_diff": float(d.mean()),
        "n": n,
    }


def clustered_mean(x, clusters):
    """Mean of ``x`` with a cluster-robust standard error.

    Games in the same week share news and line moves, so treating them as independent usually
    makes a result look more certain than it is. Cluster by week.
    """
    x = np.asarray(x, float)
    _, idx = np.unique(np.asarray(clusters), return_inverse=True)
    g = idx.max() + 1
    if g < 2:
        raise ValueError("need at least two clusters")
    sums = np.bincount(idx, weights=x - x.mean())
    return {
        "mean": float(x.mean()),
        "se": float(np.sqrt(g / (g - 1) * np.sum(sums**2)) / len(x)),
        "n": len(x),
        "clusters": int(g),
    }
