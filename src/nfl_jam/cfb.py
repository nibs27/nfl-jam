"""College football model: Elo only. Data comes from the CollegeFootballData API (free key)."""

import os
import statistics

import numpy as np
import pandas as pd
from scipy.special import ndtr

from . import elo

API = "https://api.collegefootballdata.com"
PRIOR_ELO_PER_SD = 150.0  # Elo points for one standard deviation of last year's SP+


def _get(path, key, **params):
    import requests

    r = requests.get(
        API + path, params=params, timeout=40, headers={"Authorization": f"Bearer {key}", "Accept": "application/json"}
    )
    r.raise_for_status()
    return r.json()


def load(seasons, key=None):
    """Download games and preseason priors. ``key`` defaults to the CFBD_API_KEY variable.

    Bowls are loaded for the last season only, matching how the published result was produced.
    """
    key = key or os.environ.get("CFBD_API_KEY")
    if not key:
        raise RuntimeError("Set CFBD_API_KEY. Free keys: https://collegefootballdata.com/key")
    seasons = sorted(seasons)
    rows, prior = [], {}
    for season in seasons:
        kinds = ["regular"] + (["postseason"] if season == seasons[-1] else [])
        for kind in kinds:
            for x in _get("/games", key, year=season, seasonType=kind, division="fbs"):
                rows.append(
                    {
                        "game_id": x["id"],
                        "season": season,
                        "week": x["week"],
                        "kind": kind,
                        "date": x.get("startDate") or "",
                        "home": x["homeTeam"],
                        "away": x["awayTeam"],
                        "home_score": x.get("homePoints"),
                        "away_score": x.get("awayPoints"),
                        "neutral": bool(x.get("neutralSite")),
                        "fbs": x.get("homeClassification") == x.get("awayClassification") == "fbs",
                    }
                )
        prior.update(preseason_prior(season + 1, _get("/ratings/sp", key, year=season)))
    games = pd.DataFrame(rows).sort_values(["season", "date"], kind="stable", ignore_index=True)
    undated = games[(games.date == "") & games.home_score.notna() & games.away_score.notna()]
    if len(undated):  # they would sort first and leak their results into earlier ratings
        raise ValueError(f"Played games with no startDate: {undated.game_id.tolist()}")
    return games.astype({"home_score": float, "away_score": float}), prior


def preseason_prior(season, sp_ratings):
    """Preseason Elo for ``season``, from the previous year's SP+ ratings."""
    r = {
        x["team"]: float(x["rating"])
        for x in sp_ratings
        if x.get("team") and x.get("rating") is not None and x["team"].lower() != "nationalaverages"
    }
    if not r:
        return {}
    mean, sd = statistics.mean(r.values()), statistics.pstdev(r.values()) or 1.0
    return {(season, t): elo.CFB.mean + PRIOR_ELO_PER_SD * (v - mean) / sd for t, v in r.items()}


def features(games, prior=None):
    g = elo.rate_games(games, elo.CFB, seed=prior)
    return g.assign(margin=g.home_score - g.away_score)


class Model:
    """Least-squares fit of home margin on the Elo margin, then a normal curve."""

    def fit(self, g):
        g = g.dropna(subset=["margin"])
        self.slope, self.intercept = np.polyfit(g.elo_margin, g.margin, 1)
        resid = g.margin - (self.slope * g.elo_margin + self.intercept)
        self.sd = float(np.sqrt((resid**2).sum() / (len(g) - 1)))
        return self

    def predict(self, g):
        """Home win probability for each row."""
        return ndtr((self.slope * g.elo_margin.to_numpy() + self.intercept) / self.sd)


def backtest(g, test_season):
    """Predict ``test_season`` with a model trained only on earlier seasons.

    Every game moves the ratings, but the margin fit uses only games between two FBS teams:
    mismatches against lower divisions would distort it.
    """
    test = g[(g.season == test_season) & g.margin.notna()]
    return test.assign(
        p=Model().fit(g[(g.season < test_season) & g.fbs]).predict(test), won=(test.margin > 0).astype(int)
    ).reset_index(drop=True)
