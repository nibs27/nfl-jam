"""NFL model: Elo, starting quarterback and injured reserve. Data comes from nflverse."""

import numpy as np
import pandas as pd
from scipy.special import ndtr

from . import elo

FEATURES = ["elo_margin", "qb_diff", "qb_backup_diff", "ir_diff"]
FIRST_WEEK = 4  # early-season games are left out of training and testing
MIN_DROPBACKS = 80  # a QB with fewer prior dropbacks is treated as a backup
ALPHAS = [0.5, 1, 5, 10, 25, 50, 100, 250]
# Positions counted for injured reserve (everything except specialists and fullbacks).
# fmt: off
IR_POSITIONS = {
    "QB", "RB", "WR", "TE", "T", "G", "C", "OL", "OT", "DE", "DT", "EDGE",
    "NT", "DL", "LB", "ILB", "OLB", "MLB", "CB", "S", "FS", "SS", "DB",
}
# The only play-by-play columns used. All 372 take over a gigabyte more memory for five seasons.
PBP_COLUMNS = [
    "season", "week", "season_type", "play_type", "epa", "qb_epa", "qb_dropback",
    "posteam", "order_sequence", "passer_player_id", "rusher_player_id",
]
# fmt: on


def load(seasons):
    """Download schedules, dropbacks and weekly rosters through nflreadpy."""
    import nflreadpy

    seasons = list(seasons)
    sched = nflreadpy.load_schedules(seasons).to_pandas()
    sched = sched[sched.game_type == "REG"]
    games = pd.DataFrame(
        {
            "game_id": sched.game_id,
            "season": sched.season,
            "week": sched.week,
            "home": sched.home_team,
            "away": sched.away_team,
            "home_score": sched.home_score,
            "away_score": sched.away_score,
            "neutral": False,  # the published backtest gives every listed home team the edge
            "home_moneyline": sched.home_moneyline,
            "away_moneyline": sched.away_moneyline,
        }
    ).sort_values(["season", "week", "game_id"], ignore_index=True)

    pbp = nflreadpy.load_pbp(seasons).select(PBP_COLUMNS).to_pandas()
    pbp["qb"] = pbp.passer_player_id.fillna(pbp.rusher_player_id)  # scrambles have no passer listed
    keep = (
        (pbp.season_type == "REG")
        & pbp.play_type.isin(["pass", "run"])
        & pbp.epa.notna()
        & (pbp.qb_dropback == 1)
        & pbp.qb.notna()
        & pbp.qb_epa.notna()
    )
    drops = pbp.loc[keep, ["season", "week", "posteam", "order_sequence", "qb", "qb_epa"]]
    drops = drops.rename(columns={"posteam": "team", "order_sequence": "order"})

    ros = nflreadpy.load_rosters_weekly(seasons).to_pandas()
    ros["ir"] = (ros.status == "RES") & ros.position.isin(IR_POSITIONS)
    # Counts zeros too, so a missing row means no roster was published (a bye), not a healthy team.
    ir = ros.groupby(["season", "week", "team"]).ir.sum().reset_index()
    return games, drops, ir


def quarterbacks(drops, games, known="previous"):
    """Each team's quarterback for every game, rated only on dropbacks from earlier weeks.

    ``known="previous"`` uses the quarterback who started the previous game, so nothing leaks.
    ``known="starter"`` uses whoever started this one, taken as the first to drop back (lowest
    ``order``). That is usually public before kickoff but not a week ahead.
    Games that haven't been played use the most recent quarterback either way.
    """
    if known not in ("starter", "previous"):
        raise ValueError("known must be 'starter' or 'previous'")
    keys = ["season", "week", "team"]
    first = drops.sort_values("order", kind="stable").drop_duplicates(keys)[keys + ["qb"]]
    who = pd.concat([games[["season", "week", side]].set_axis(keys, axis=1) for side in ("home", "away")])
    who = who.merge(first, on=keys, how="left").sort_values(["team", "season", "week"], ignore_index=True)
    if known == "previous":
        who["qb"] = who.groupby("team").qb.shift(1)
    who["qb"] = who.groupby("team").qb.ffill()

    t = drops.season * 100 + drops.week
    by_week = drops.groupby(["qb", t.rename("t")]).qb_epa.agg(["sum", "size"]).sort_index()
    history = {qb: h.droplevel("qb") for qb, h in by_week.groupby(level="qb").cumsum().groupby(level="qb")}
    epa, n = [], []
    for qb, now in zip(who.qb, who.season * 100 + who.week):
        h = history.get(qb)
        h = h[h.index < now] if h is not None else ()
        total, size = h.iloc[-1] if len(h) else (np.nan, 0)
        epa.append(total / size if size else np.nan)
        n.append(size)
    return who[keys].assign(qb_epa=epa, qb_n=n)


def features(games, drops, ir, known="previous"):
    """One row per game with the model inputs. Backup QBs are flagged; ``Model`` rates them.

    ``known`` sets the quarterback, as in ``quarterbacks``, and the injured reserve list: the team's
    latest from before the game week for "previous", or up to and including it for "starter".
    """
    g = elo.rate_games(games, elo.NFL)
    qb = quarterbacks(drops, games, known)
    ir = ir.astype({c: g[c].dtype for c in ("season", "week")})  # merge_asof needs matching types
    for side in ("home", "away"):
        g = g.merge(
            qb.rename(columns={"team": side, "qb_epa": f"{side}_qb_epa", "qb_n": f"{side}_qb_n"}),
            on=["season", "week", side],
            how="left",
        )
        g[f"{side}_ir"] = (
            pd.merge_asof(
                g[["season", "week", side]].reset_index().sort_values("week"),
                ir.rename(columns={"team": side}).sort_values("week"),
                on="week",
                by=["season", side],
                allow_exact_matches=known == "starter",
            )
            .set_index("index")
            .ir
        )
        g[f"{side}_backup"] = (g[f"{side}_qb_n"] < MIN_DROPBACKS) | g[f"{side}_qb_epa"].isna()
    g["qb_backup_diff"] = g.away_backup.astype(int) - g.home_backup.astype(int)
    g["ir_diff"] = g.away_ir.fillna(0) - g.home_ir.fillna(0)
    g["margin"] = g.home_score - g.away_score
    return g[g.week >= FIRST_WEEK].reset_index(drop=True)


def _ridge(x, y, alpha):
    """Ridge regression on standardized inputs. Returns slopes and an intercept for the original ones."""
    mean, sd = x.mean(axis=0), x.std(axis=0)
    sd[sd == 0] = 1  # an input can be constant in a small training set
    z = (x - mean) / sd
    coef = np.linalg.solve(z.T @ z + alpha * np.eye(z.shape[1]), z.T @ (y - y.mean()))
    slopes = coef / sd
    return slopes, y.mean() - mean @ slopes


def _cv_error(x, y, alpha, folds=5):
    """Mean squared error when each block of games is predicted from the games before it."""
    size = len(y) // (folds + 1)
    errors = []
    for i in range(len(y) - folds * size, len(y), size):
        slopes, intercept = _ridge(x[:i], y[:i], alpha)
        errors.append(np.mean((y[i : i + size] - x[i : i + size] @ slopes - intercept) ** 2))
    return np.mean(errors)


class Model:
    """Ridge regression on the home margin, turned into a win probability with a normal curve."""

    def _x(self, g):
        h = np.where(g.home_backup, self.backup_epa, g.home_qb_epa)
        a = np.where(g.away_backup, self.backup_epa, g.away_qb_epa)
        return np.asarray_chkfinite(g.assign(qb_diff=h - a)[FEATURES], float)

    def fit(self, g):
        g = g.dropna(subset=["margin"])
        rated = pd.concat([g.loc[~g.home_backup, "home_qb_epa"], g.loc[~g.away_backup, "away_qb_epa"]])
        self.backup_epa = float(np.percentile(rated, 20))  # learned from training games only
        x, y = self._x(g), g.margin.to_numpy(float)
        self.alpha = min(ALPHAS, key=lambda alpha: _cv_error(x, y, alpha))
        self.slopes, self.intercept = _ridge(x, y, self.alpha)
        self.sd = float(np.std(y - x @ self.slopes))
        return self

    def predict(self, g):
        """Home win probability for each row."""
        return ndtr((self._x(g) @ self.slopes + self.intercept) / self.sd)


def backtest(g, test_seasons):
    """Predict each season with a model trained only on earlier seasons. Ties are dropped."""
    out = []
    for s in test_seasons:
        test = g[(g.season == s) & g.margin.notna() & (g.margin != 0)]
        out.append(test.assign(p=Model().fit(g[g.season < s]).predict(test)))
    return pd.concat(out, ignore_index=True).assign(won=lambda d: (d.margin > 0).astype(int))
