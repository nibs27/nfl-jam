"""Command line: ``nfl-jam nfl`` or ``nfl-jam cfb``."""

import argparse

import numpy as np

from . import cfb, markets, metrics, nfl


def _score(name, p, won):
    print(
        f"  {name:<34} n={len(won):<5} Brier {metrics.brier(p, won):.4f}  "
        f"log loss {metrics.log_loss(p, won):.4f}  picks {np.mean((np.asarray(p) > 0.5) == won):.1%}"
    )


def _table(g, p):
    print(f"  {'game':<12}{'home win':>9}")
    for a, h, q in zip(g.away, g.home, p):
        print(f"  {a + ' @ ' + h:<12}{q:>9.0%}")


def run_nfl(args):
    if args.week:
        data = nfl.load(range(args.season - 5, args.season + 1))
        g = nfl.features(*data, known="previous")
        now = g[(g.season == args.season) & (g.week == args.week)]
        if now.empty:
            raise SystemExit(f"No games for {args.season} week {args.week} (weeks start at {nfl.FIRST_WEEK}).")
        print(f"NFL {args.season} week {args.week}, using the last starting QB for each team")
        _table(now, nfl.Model().fit(g[g.season < args.season]).predict(now))
        return
    first = args.season - 3
    data = nfl.load(range(first - 1, args.season + 1))
    print(f"NFL {first}-{args.season}, each season predicted from earlier seasons only")
    for known, label in (
        ("previous", "QB and injuries from the week before"),
        ("starter", "QB and injuries from game week"),
    ):
        b = nfl.backtest(nfl.features(*data, known=known), range(first, args.season + 1))
        _score(label, b.p, b.won)
    b = b.dropna(subset=["home_moneyline", "away_moneyline"])
    _score("betting market", [markets.remove_vig(h, a) for h, a in zip(b.home_moneyline, b.away_moneyline)], b.won)


def run_cfb(args):
    games, prior = cfb.load(range(args.season - 4, args.season + 1))
    b = cfb.backtest(cfb.features(games, prior), args.season)
    print(f"College football {args.season}, trained on {args.season - 4}-{args.season - 1}")
    _score("Elo, all games", b.p, b.won)
    _score("Elo, FBS vs FBS only", b.p[b.fbs], b.won[b.fbs])


def main(argv=None):
    ap = argparse.ArgumentParser(prog="nfl-jam", description=__doc__)
    sub = ap.add_subparsers(required=True)
    p = sub.add_parser("nfl", help="backtest, or predict one week with --week")
    p.add_argument("--season", type=int, default=2025)
    p.add_argument("--week", type=int)
    p.set_defaults(run=run_nfl)
    p = sub.add_parser("cfb", help="score one season (needs CFBD_API_KEY)")
    p.add_argument("--season", type=int, default=2025)
    p.set_defaults(run=run_cfb)
    args = ap.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
