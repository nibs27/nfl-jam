from types import SimpleNamespace

import numpy as np
import pandas as pd
import polars as pl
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
            rows += [(g.season, g.week, t, i, qb, e) for i, e in enumerate(rng.normal(int(t[1:]) / 100, 1, 35))]
    return pd.DataFrame(rows, columns=["season", "week", "team", "order", "qb", "qb_epa"])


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


@pytest.mark.parametrize("mode", [{"known": "previous"}, {}])  # it is also the default
def test_previous_mode_uses_nothing_from_game_week(mode):
    later = (DROPS.season == 2023) & (DROPS.week >= 9)
    changed = DROPS.copy()
    changed.loc[later, "qb_epa"] = 5.0
    changed.loc[later, "qb"] = "someone-else"
    ir = IR.copy()
    ir.loc[(ir.season == 2023) & (ir.week >= 9), "ir"] = 20

    def pick(g):
        return g[(g.season == 2023) & (g.week == 9)].filter(regex="qb|ir_diff|elo|backup").fillna(-1)

    a = pick(nfl.features(GAMES, DROPS, IR, **mode))
    b = pick(nfl.features(GAMES, changed, ir, **mode))
    pd.testing.assert_frame_equal(a, b)
    a, b = (pick(nfl.features(GAMES, d, i, known="starter")) for d, i in ((DROPS, IR), (changed, ir)))
    with pytest.raises(AssertionError):  # starter mode does know that week's quarterback
        pd.testing.assert_frame_equal(a, b)


def test_injuries_carry_over_a_bye_but_never_from_game_week_or_last_season():
    def t3(rows, known):
        f = nfl.features(GAMES, DROPS, rows, known=known)
        f = pd.concat(
            [
                f[["season", "week", s, f"{s}_ir"]].set_axis(["season", "week", "team", "ir"], axis=1)
                for s in ("home", "away")
            ]
        )
        return f[f.team == "T3"].set_index(["season", "week"]).ir.fillna(0)

    mine = IR.team == "T3"
    ir = IR.assign(ir=IR.ir.where(~mine, IR.week))  # T3 has as many players out as the week number
    ir.loc[mine & (ir.season == 2021) & (ir.week == 11), "ir"] = 0  # a healthy week
    # Nothing published in week 8 of 2021, nor before week 5 of 2022.
    ir = ir[~(mine & (((ir.season == 2021) & (ir.week == 8)) | ((ir.season == 2022) & (ir.week < 5))))]
    ir = ir.astype({"season": "int32", "week": "int32"})  # games may use another integer type
    previous, starter = t3(ir, "previous"), t3(ir, "starter")
    assert previous[2021, 9] == starter[2021, 8] == 7 and starter[2021, 9] == 9
    assert previous[2021, 12] == 0 and starter[2021, 11] == 0
    assert previous[2022, 4] == previous[2022, 5] == 0 and starter[2022, 5] == 5


def test_quarterback_rating_uses_earlier_weeks_only():
    q = nfl.quarterbacks(DROPS, GAMES, known="starter").set_index(["season", "week", "team"])
    d = DROPS[(DROPS.team == "T3") & (DROPS.season == 2021) & (DROPS.week < 6)]
    assert q.loc[(2021, 6, "T3"), "qb_epa"] == pytest.approx(d.qb_epa.mean())
    assert q.loc[(2021, 6, "T3"), "qb_n"] == len(d)
    assert q.loc[(2021, 9, "T3"), "qb_n"] == 0  # the backup's first start


def test_starter_is_the_first_to_drop_back_whatever_the_row_order():
    d = DROPS.copy()
    game = (d.season == 2021) & (d.week == 5) & (d.team == "T3")
    d.loc[game & (d.order >= 3), "qb"] = "T3-QB2"  # QB1 starts, but QB2 has more dropbacks
    for rows in (d, d[::-1]):
        q = nfl.quarterbacks(rows, GAMES, known="starter").set_index(["season", "week", "team"])
        assert q.loc[(2021, 5, "T3"), "qb_n"] == 4 * 35  # QB2 has no dropbacks before week 5
        q = nfl.quarterbacks(rows, GAMES, known="previous").set_index(["season", "week", "team"])
        assert q.loc[(2021, 6, "T3"), "qb_n"] == 4 * 35 + 3


def test_load_credits_scrambles_and_counts_injured_reserve(monkeypatch):
    sched = pd.DataFrame({"game_id": ["g"], "season": 2025, "week": 1, "game_type": "REG", "home_team": "H"}).assign(
        away_team="A", home_score=20, away_score=10, home_moneyline=-150, away_moneyline=130
    )
    pbp = pd.DataFrame(
        [
            ("pass", 1, "QB1", None, 0.1, 7),
            ("run", 1, None, "QB1", 0.7, 8),  # a scramble
            ("run", 0, None, "RB1", 0.9, 9),  # a designed run
        ],
        columns=["play_type", "qb_dropback", "passer_player_id", "rusher_player_id", "qb_epa", "order_sequence"],
    ).assign(season=2025, week=1, season_type="REG", posteam="H", epa=0.0)
    ros = pd.DataFrame(
        [(2025, 1, "H", "RES", "WR"), (2025, 1, "H", "RES", "P"), (2025, 1, "A", "ACT", "WR")],
        columns=["season", "week", "team", "status", "position"],
    )
    for name, table in (("schedules", sched), ("pbp", pbp), ("rosters_weekly", ros)):
        fake = SimpleNamespace(to_pandas=table.copy, select=lambda c, t=table: SimpleNamespace(to_pandas=t[c].copy))
        monkeypatch.setattr(f"nflreadpy.load_{name}", lambda seasons, fake=fake: fake)
    monkeypatch.setattr(nfl, "_load_columns", lambda path, cols, seasons, full: full(seasons).select(cols).to_pandas())
    _, drops, ir = nfl.load([2025])
    assert ir.set_index("team").ir.to_dict() == {"A": 0, "H": 1}
    assert drops[["team", "order", "qb", "qb_epa"]].values.tolist() == [["H", 7, "QB1", 0.1], ["H", 8, "QB1", 0.7]]


@pytest.mark.parametrize("ranges", [True, False])
def test_only_the_needed_columns_are_downloaded(monkeypatch, tmp_path, ranges):
    table = pl.DataFrame({"season": [2025] * 50_000, "junk": np.random.default_rng(0).random(50_000)})
    table.write_parquet(tmp_path / "t.parquet")
    data, sent, fell_back = (tmp_path / "t.parquet").read_bytes(), [], []

    class Response(SimpleNamespace):
        url, headers = "u", {"content-length": str(len(data))}
        raise_for_status = __enter__ = lambda self: self

        def __exit__(self, *exc):
            pass

    def get(self, url, headers, **kw):
        first, last = map(int, headers["Range"].removeprefix("bytes=").split("-"))
        sent.append(last + 1 - first)
        return Response(status_code=206, content=data[first : last + 1]) if ranges else Response(status_code=200)

    def load_all(seasons):
        fell_back.extend(seasons)
        return table

    monkeypatch.setattr("requests.Session.head", lambda self, url, **kw: Response())
    monkeypatch.setattr("requests.Session.get", get)
    got = nfl._load_columns("t", ["season"], [2024, 2025], load_all)
    assert got.columns.tolist() == ["season"] and len(got) == 100_000
    assert sorted(fell_back) == ([] if ranges else [2024, 2025])
    assert not ranges or sum(sent) < len(data) / 2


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


@pytest.mark.parametrize("points, fails", [(21, True), (None, False)])
def test_cfb_refuses_a_played_game_with_no_date(monkeypatch, points, fails):
    game = {"id": 7, "week": 10, "homeTeam": "T1", "awayTeam": "T2", "homePoints": points, "awayPoints": points}
    monkeypatch.setattr(cfb, "_get", lambda path, key, **q: [game] if q.get("seasonType") == "regular" else [])
    if fails:
        with pytest.raises(ValueError, match=r"no startDate: \[7\]"):
            cfb.load([2024], key="x")
    else:  # an unplayed game has no result to leak
        assert len(cfb.load([2024], key="x")[0]) == 1
