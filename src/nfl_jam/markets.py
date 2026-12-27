"""Helpers for comparing a forecast with betting or prediction-market prices. No data is bundled."""

import bisect

import numpy as np


def american_to_prob(moneyline):
    ml = float(moneyline)
    return 100 / (ml + 100) if ml > 0 else -ml / (-ml + 100)


def remove_vig(home_moneyline, away_moneyline):
    """Home win probability with the bookmaker's margin removed proportionally."""
    h, a = american_to_prob(home_moneyline), american_to_prob(away_moneyline)
    return h / (h + a)


def price_at(times, prices, when, max_age=None):
    """Last price at or before ``when``, or None if there wasn't one.

    ``times`` must be sorted. Returning None matters: falling back to the first quote prices a
    game at a moment when nobody could have traded it. ``max_age`` also rejects stale quotes.
    """
    i = bisect.bisect_right(times, when) - 1
    if i < 0 or (max_age is not None and when - times[i] > max_age):
        return None
    return prices[i]


def line_move(p_model, entry, exit_):
    """Price change toward the side the model preferred at entry (positive = moved your way).

    Prices are home-win probabilities. This is measured mid to mid, before spread and fees.
    """
    p, a, b = (np.asarray(v, float) for v in (p_model, entry, exit_))
    return np.where(p > a, b - a, a - b)
