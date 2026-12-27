# Contributing

## Setup

```bash
git clone https://github.com/nibs27/nfl-jam
cd nfl-jam
pip install -e ".[dev]"
pytest
ruff check .
```

The tests use made-up leagues, so they need no network or API key.

## Ground rules

- A prediction may only use information from before that game. If you add an input, add a test like `test_previous_mode_uses_nothing_from_game_week`.
- If you change a model, run `nfl-jam nfl` before and after, and put both results in the pull request. A change that makes no difference is still worth reporting.
- Never commit API keys, odds data or other data you can't share.

## Starter tasks

- Use the neutral-site flag for NFL games played abroad.
- Add a market benchmark to the college results, as the NFL table has.
- Add an example notebook that scores a different forecast with `metrics`.
