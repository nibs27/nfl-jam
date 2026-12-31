# nfl-jam

Win probabilities for NFL and college football games, with the statistical tests to check whether they're any good.

Three rules shape the code:

1. **Nothing sees the future.** Each season is predicted by a model trained only on earlier seasons, and tests check that a game's own result can't reach its prediction.
2. **The market is the benchmark.** Beating a coin flip is easy. The betting line is the real comparison.
3. **Bad news stays in.** The model does not beat the betting market, and the table below shows by how much.

## Results

NFL, 2022-2025 regular seasons, weeks 4 and later, 893 games. Lower Brier and log loss are better.

| Forecast | Brier | Log loss | Winners picked |
|---|---|---|---|
| Betting market, vig removed | **0.2056** | **0.5973** | **68.9%** |
| Model, given that week's QB and injured reserve | 0.2168 | 0.6226 | 65.5% |
| Model, using only the week before's QB and injuries | 0.2204 | 0.6304 | 64.5% |
| Coin flip | 0.2500 | 0.6931 | 50.0% |

Use the third row to judge a forecast made days ahead. The second row knows who started at quarterback and who was on injured reserve that week, which is usually public by kickoff but not a week earlier. The market is significantly better than both (Diebold-Mariano p < 0.001).

College football, 2026 season through December 26, trained on 2022-2025: Brier 0.1753, log loss 0.5235, 74.2% of winners across 3,820 games. This covers every division the data source returns, including many lopsided games, so don't compare it with the NFL numbers. The command below also prints the score for FBS games alone.

## Install

```bash
pip install git+https://github.com/nibs27/nfl-jam
```

## Use it from the command line

```bash
nfl-jam nfl                          # reproduce the NFL table
nfl-jam nfl --season 2026 --week 17  # predict one week
export CFBD_API_KEY=...                       # free: https://collegefootballdata.com/key
nfl-jam cfb --season 2026
```

NFL data needs no key.

## Use it from Python

```python
from nfl_jam import metrics, nfl

games, dropbacks, injured = nfl.load(range(2021, 2026))
g = nfl.features(games, dropbacks, injured, known="previous")
result = nfl.backtest(g, [2024, 2025])

metrics.brier(result.p, result.won)
metrics.murphy_decomposition(result.p, result.won)
```

The scoring tools work on any probability forecast, not just football:

| Function | What it answers |
|---|---|
| `metrics.murphy_decomposition` | Is the forecast badly calibrated, or just not sharp? |
| `metrics.diebold_mariano` | Is one forecast really more accurate than another? |
| `metrics.clustered_mean` | How uncertain is an average when games in a week move together? |
| `markets.remove_vig` | What probability does a pair of moneylines imply? |
| `markets.price_at` | What was the price at this moment, without inventing one? |

## How the models work

**NFL:** ridge regression on the home margin, turned into a probability with a normal curve. Inputs are the Elo gap, the gap in quarterback EPA per dropback, a flag for backup quarterbacks, and the gap in players on injured reserve.

**College:** Elo with home field and margin of victory, blended each season with last year's SP+ ratings, then a straight-line fit to the margin that uses only games between two FBS teams.

Play-by-play team ratings, rest days, the weekly injury report and isotonic calibration were also tried for the NFL. None improved out-of-sample accuracy, so they were left out.

## Known limits

- NFL predictions start in week 4.
- NFL games at neutral sites still give the listed home team its usual advantage.
- The college results have no market benchmark in this repo.
- The Elo settings are fixed by hand and were not re-tuned for each test season.
- This is a forecasting project. It is not betting advice.

## Data

No data is stored in this repo. NFL data comes from [nflverse](https://github.com/nflverse) through [nflreadpy](https://github.com/nflverse/nflreadpy). College data comes from [CollegeFootballData.com](https://collegefootballdata.com) with your own key.

## Contributing

Bug reports and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for setup and starter tasks.

MIT licensed.
