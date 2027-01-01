"""NFL model: Elo, starting quarterback and injured reserve. Data comes from nflverse."""

import io
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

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
# The only play-by-play columns used, about 5% of each file. All 372 take a gigabyte more memory for five seasons.
PBP_COLUMNS = [
    "season", "week", "season_type", "play_type", "epa", "qb_epa", "qb_dropback",
    "posteam", "order_sequence", "passer_player_id", "rusher_player_id",
]
# fmt: on
ROSTER_COLUMNS = ["season", "week", "team", "status", "position"]
NFLVERSE = "https://github.com/nflverse/nflverse-data/releases/download/"


class _RemoteFile(io.RawIOBase):
    """A file on the web, read in byte ranges so that unused columns are never downloaded."""

    def __init__(self, url):
        import requests

        self.session, self.at = requests.Session(), 0
        r = self.session.head(url, allow_redirects=True, timeout=30)
        r.raise_for_status()
        self.url, self.size = r.url, int(r.headers["content-length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, offset, whence=io.SEEK_SET):
        self.at = offset + (0, self.at, self.size)[whence]
        return self.at

    def readinto(self, buffer):
        want = min(len(buffer), self.size - self.at)
        if want <= 0:
            return 0
        span = {"Range": f"bytes={self.at}-{self.at + want - 1}"}
        with self.session.get(self.url, headers=span, timeout=30, stream=True) as r:
            r.raise_for_status()
            if r.status_code != 206:  # the whole file is coming instead
                raise OSError(f"No byte ranges from {self.url}")
            buffer[:want] = r.content
        self.at += want
        return want


def _load_columns(path, columns, seasons, load_all):
    """Download only ``columns`` of one file per season. ``load_all`` is nflreadpy's loader for the same files."""
    import polars as pl
    import pyarrow.parquet as pq

    def one(season):
        try:
            return pl.from_arrow(pq.read_table(_RemoteFile(f"{NFLVERSE}{path}_{season}.parquet"), columns=columns))
        except (OSError, ValueError, KeyError):  # nflreadpy retries, and explains a season that doesn't exist
            return load_all([season]).select(columns)

    with ThreadPoolExecutor(5) as pool:  # many small requests, so the wait is latency
        return pl.concat(pool.map(one, seasons), how="diagonal_relaxed").to_pandas()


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

    pbp = _load_columns("pbp/play_by_play", PBP_COLUMNS, seasons, nflreadpy.load_pbp)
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

    ros = _load_columns("weekly_rosters/roster_weekly", ROSTER_COLUMNS, seasons, nflreadpy.load_rosters_weekly)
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


class Model:
    """Ridge regression on the home margin, turned into a win probability with a normal curve."""

    def _x(self, g):
        h = np.where(g.home_backup, self.backup_epa, g.home_qb_epa)
        a = np.where(g.away_backup, self.backup_epa, g.away_qb_epa)
        return g.assign(qb_diff=h - a)[FEATURES].to_numpy(float)

    def fit(self, g):
        g = g.dropna(subset=["margin"])
        rated = pd.concat([g.loc[~g.home_backup, "home_qb_epa"], g.loc[~g.away_backup, "away_qb_epa"]])
        self.backup_epa = float(np.percentile(rated, 20))  # learned from training games only
        x, y = self._x(g), g.margin.to_numpy(float)
        pipe = make_pipeline(StandardScaler(), Ridge())
        self.pipe = (
            GridSearchCV(pipe, {"ridge__alpha": ALPHAS}, cv=TimeSeriesSplit(5), scoring="neg_mean_squared_error")
            .fit(x, y)
            .best_estimator_
        )
        self.sd = float(np.std(y - self.pipe.predict(x)))
        return self

    def predict(self, g):
        """Home win probability for each row."""
        return norm.cdf(self.pipe.predict(self._x(g)) / self.sd)


def backtest(g, test_seasons):
    """Predict each season with a model trained only on earlier seasons. Ties are dropped."""
    out = []
    for s in test_seasons:
        test = g[(g.season == s) & g.margin.notna() & (g.margin != 0)]
        out.append(test.assign(p=Model().fit(g[g.season < s]).predict(test)))
    return pd.concat(out, ignore_index=True).assign(won=lambda d: (d.margin > 0).astype(int))
