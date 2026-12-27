import numpy as np
import pandas as pd
import pytest

from nfl_jam import cfb, elo, nfl

TEAMS = [f"T{i}" for i in range(16)]


def schedule(seasons, weeks=17, seed=1):
    """A league where T15 is the strongest team and T0 the weakest."""
    rng, rows = np.random.default_rng(seed), []
    for s in seasons:
        for w in range(1, weeks + 1):
            order = rng.permutation(16)
            for h, a in zip(order[::2], order[1::2]):
                m = round((h - a) * 1.2 + 2 + rng.normal(0, 10)) or 1
                rows.append((f"{s}_{w}_{h}_{a}", s, w, TEAMS[h], TEAMS[a], 20.0 + max(m, 0), 20.0 + max(-m, 0), False))
    return pd.DataFrame(
        rows, columns=["game_id", "season", "week", "home", "away", "home_score", "away_score", "neutral"]
    )


def dropbacks(games, seed=2):
    rng, rows = np.random.default_rng(seed), []
    for g in games.itertuples():
        for t in (g.home, g.away):
            qb = f"{t}-QB2" if g.week in (9, 10) else f"{t}-QB1"
            rows += [(g.season, g.week, t, qb, e) for e in rng.normal(int(t[1:]) / 100, 1, 35)]
    return pd.DataFrame(rows, columns=["season", "week", "team", "qb", "qb_epa"])


GAMES = schedule([2021, 2022, 2023])
DROPS = dropbacks(GAMES)
IR = pd.DataFrame(
    [(s, w, t, i % 5) for s in (2021, 2022, 2023) for w in range(1, 18) for i, t in enumerate(TEAMS)],
    columns=["season", "week", "team", "ir"],
)


@pytest.mark.parametrize("cfg", [elo.NFL, elo.CFB])
def test_elo_cannot_see_the_result_or_the_future(cfg):
    changed = GAMES.copy()
    changed.loc[200:, ["home_score", "away_score"]] = [50.0, 0.0]
    a, b = (elo.rate_games(g, cfg).elo_margin for g in (GAMES, changed))
    assert (a[:201] == b[:201]).all()
    assert (a[201:] != b[201:]).any()


def test_unplayed_games_are_rated_but_change_nothing():
    g = GAMES.copy()
    g.loc[100:107, ["home_score", "away_score"]] = np.nan
    r = elo.rate_games(g, elo.NFL).elo_margin
    assert r.notna().all()
    without = elo.rate_games(GAMES.drop(range(100, 108)), elo.NFL).elo_margin
    assert r.drop(range(100, 108)).to_numpy() == pytest.approx(without.to_numpy())


@pytest.mark.parametrize("cfg", [elo.NFL, elo.CFB])
def test_elo_treats_home_and_away_alike_at_neutral_sites(cfg):
    g = GAMES.assign(neutral=True)
    swapped = g.assign(home=g.away, away=g.home, home_score=g.away_score, away_score=g.home_score)
    a, b = (elo.rate_games(x, cfg).elo_margin.to_numpy() for x in (g, swapped))
    assert a == pytest.approx(-b)


def test_preseason_rating_is_blended_in_every_season():
    first = GAMES.index[GAMES.season == 2022][0]
    home = GAMES.home[first]

    def margin(seed):
        return elo.rate_games(GAMES, elo.CFB, seed={(2022, home): seed}).elo_margin[first]

    assert margin(1700.0) - margin(1500.0) == pytest.approx(0.35 * 200 / 25)  # not that team's first season


def test_home_field_is_dropped_at_neutral_sites():
    g = GAMES.head(1)
    home = elo.rate_games(g, elo.NFL).elo_margin[0]
    assert home == pytest.approx(48 / 25)
    assert elo.rate_games(g.assign(neutral=True), elo.NFL).elo_margin[0] == 0


def test_previous_mode_uses_nothing_from_game_week():
    later = (DROPS.season == 2023) & (DROPS.week >= 9)
    changed = DROPS.copy()
    changed.loc[later, "qb_epa"] = 5.0
    changed.loc[later, "qb"] = "someone-else"
    ir = IR.copy()
    ir.loc[(ir.season == 2023) & (ir.week >= 9), "ir"] = 20

    def pick(g):
        return g[(g.season == 2023) & (g.week == 9)].filter(regex="qb|ir_diff|elo|backup").fillna(-1)

    a = pick(nfl.features(GAMES, DROPS, IR, known="previous"))
    b = pick(nfl.features(GAMES, changed, ir, known="previous"))
    pd.testing.assert_frame_equal(a, b)
    with pytest.raises(AssertionError):  # the default mode does know that week's starter
        pd.testing.assert_frame_equal(pick(nfl.features(GAMES, DROPS, IR)), pick(nfl.features(GAMES, changed, ir)))


def test_quarterback_rating_uses_earlier_weeks_only():
    q = nfl.quarterbacks(DROPS, GAMES).set_index(["season", "week", "team"])
    d = DROPS[(DROPS.team == "T3") & (DROPS.season == 2021) & (DROPS.week < 6)]
    assert q.loc[(2021, 6, "T3"), "qb_epa"] == pytest.approx(d.qb_epa.mean())
    assert q.loc[(2021, 6, "T3"), "qb_n"] == len(d)
    assert q.loc[(2021, 9, "T3"), "qb_n"] == 0  # the backup's first start


def test_future_games_use_the_last_known_quarterback_and_injuries():
    g = GAMES.copy()
    future = (g.season == 2023) & (g.week >= 16)
    g.loc[future, ["home_score", "away_score"]] = np.nan

    def keep(t):
        return t[~((t.season == 2023) & (t.week >= 16))]

    f = nfl.features(g, keep(DROPS), keep(IR), known="previous")
    now = f[(f.season == 2023) & (f.week == 17)]
    assert not now.home_backup.any()
    assert now[["elo_margin", "ir_diff"]].notna().all().all() and (now.ir_diff != 0).any()
    p = nfl.Model().fit(f[f.season < 2023]).predict(now)
    assert ((p > 0) & (p < 1)).all()


def test_nfl_backtest_finds_the_better_team():
    b = nfl.backtest(nfl.features(GAMES, DROPS, IR), [2022, 2023])
    assert set(b.season) == {2022, 2023} and b.week.min() == nfl.FIRST_WEEK
    assert ((b.p - b.won) ** 2).mean() < 0.22


def test_cfb_end_to_end_on_a_fake_api(monkeypatch):
    g = schedule([2021, 2022, 2023])

    def fake(path, key, **q):
        if path == "/ratings/sp":
            return [{"team": t, "rating": i} for i, t in enumerate(TEAMS)] + [{"team": "nationalAverages", "rating": 0}]
        if q["seasonType"] == "postseason":
            return []
        return [
            {
                "id": r.game_id,
                "week": r.week,
                "startDate": f"{r.season}-09-01T{r.week:02d}",
                "homeTeam": r.home,
                "awayTeam": r.away,
                "homePoints": r.home_score,
                "awayPoints": r.away_score,
                "neutralSite": False,
                "homeClassification": "fbs",
                "awayClassification": "fcs" if r.away == "T0" else "fbs",
            }
            for r in g[g.season == q["year"]].itertuples()
        ]

    monkeypatch.setattr(cfb, "_get", fake)
    games, prior = cfb.load([2021, 2022, 2023], key="x")
    assert len(games) == len(g)
    assert prior[(2022, "T15")] > 1500 > prior[(2022, "T0")]
    assert games.fbs.eq(games.away != "T0").all()
    f = cfb.features(games, prior)
    b = cfb.backtest(f, 2023)
    assert ((b.p - b.won) ** 2).mean() < 0.22
    lower = (f.season < 2023) & ~f.fbs  # these games may move ratings but not the margin fit
    changed = f.assign(margin=f.margin.where(~lower, 99.0))
    assert cfb.backtest(changed, 2023).p.to_numpy() == pytest.approx(b.p.to_numpy())


def test_cfb_asks_for_a_key(monkeypatch):
    monkeypatch.delenv("CFBD_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="CFBD_API_KEY"):
        cfb.load([2024])
