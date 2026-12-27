"""Elo ratings, written so a game can never see its own result."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class EloConfig:
    k: float  # update speed
    home_field: float  # home advantage, in Elo points
    carry: float  # share of last season's gap from average that carries over
    mean: float = 1500.0
    points_per_elo: float = 25.0
    # True: a team regresses before its first game of a season.
    # False: every known team regresses once, when the season's first game is played.
    regress_on_first_game: bool = True
    seed_weight: float = 0.0  # share of each new season's rating taken from ``seed``


NFL = EloConfig(k=20.0, home_field=48.0, carry=0.75, mean=1505.0)
CFB = EloConfig(k=40.0, home_field=60.0, carry=0.55, regress_on_first_game=False, seed_weight=0.35)


def rate_games(games, cfg, seed=None):
    """Return ``games`` with ``elo_margin``, the pre-game expected home margin in points.

    ``games`` must be in the order played, with columns season, home, away, home_score,
    away_score, neutral. Games without scores get a rating but don't change anyone's.
    ``seed`` optionally maps (season, team) to an outside preseason rating. It is blended in with
    ``cfg.seed_weight`` at the start of every season, against the average for a team never seen before.
    """
    seed = seed or {}
    rating, last, season_now, out = {}, {}, None, []

    def start(team, season):
        own = cfg.mean + cfg.carry * (rating.get(team, cfg.mean) - cfg.mean)
        outside = seed.get((season, team))
        return own if outside is None else (1 - cfg.seed_weight) * own + cfg.seed_weight * outside

    for g in games.itertuples(index=False):
        if not cfg.regress_on_first_game and season_now not in (None, g.season):
            rating = {t: start(t, g.season) for t in rating}
        season_now = g.season
        for t in (g.home, g.away):
            if t not in rating or (cfg.regress_on_first_game and last[t] != g.season):
                rating[t] = start(t, g.season)
            last[t] = g.season

        diff = rating[g.home] + (0 if g.neutral else cfg.home_field) - rating[g.away]
        out.append(diff / cfg.points_per_elo)  # recorded before the result is used

        if pd.isna(g.home_score) or pd.isna(g.away_score):
            continue
        margin = g.home_score - g.away_score
        won = 1.0 if margin > 0 else 0.0 if margin < 0 else 0.5
        # Big wins count for more, but less so when the winner was already favored.
        edge = diff if margin > 0 else -diff
        mult = np.log((abs(margin) or 1) + 1) * 2.2 / (edge * 0.001 + 2.2)
        shift = cfg.k * mult * (won - 1 / (1 + 10 ** (-diff / 400)))
        rating[g.home] += shift
        rating[g.away] -= shift
    return games.assign(elo_margin=out)
