import numpy as np
import pytest

from nfl_jam import markets, metrics

rng = np.random.default_rng(0)
P = rng.uniform(0.05, 0.95, 4000)
Y = (rng.random(4000) < P).astype(int)


def test_scores_match_hand_calculation():
    assert metrics.brier([0.8, 0.4], [1, 0]) == pytest.approx((0.04 + 0.16) / 2)
    assert metrics.log_loss([0.8, 0.4], [1, 0]) == pytest.approx(-(np.log(0.8) + np.log(0.6)) / 2)


def test_murphy_parts_add_up_and_calibrated_forecast_is_reliable():
    d = metrics.murphy_decomposition(P, Y)
    assert d["brier"] == pytest.approx(d["reliability"] - d["resolution"] + d["uncertainty"] + d["gap"])
    assert abs(d["gap"]) < 0.005
    assert d["reliability"] < 0.002
    assert metrics.expected_calibration_error(P, Y) < 0.03


def test_diebold_mariano_sign_and_symmetry():
    good, bad = (P - Y) ** 2, (1 - P - Y) ** 2
    r = metrics.diebold_mariano(good, bad)
    assert r["stat"] < 0 and r["p_value"] < 1e-6
    assert metrics.diebold_mariano(bad, good)["stat"] == pytest.approx(-r["stat"])
    assert metrics.diebold_mariano(good, good)["p_value"] == 1.0


def test_clustering_stops_copies_from_looking_like_new_evidence():
    x = rng.normal(size=30)
    once = metrics.clustered_mean(x, np.arange(30))
    copied = metrics.clustered_mean(np.repeat(x, 10), np.repeat(np.arange(30), 10))
    assert copied["se"] == pytest.approx(once["se"])
    assert once["se"] == pytest.approx(x.std(ddof=1) / 30**0.5)


def test_remove_vig():
    assert markets.remove_vig(-110, -110) == pytest.approx(0.5)
    assert markets.remove_vig(-200, 170) == pytest.approx((2 / 3) / (2 / 3 + 100 / 270))


def test_price_at_never_invents_an_early_price():
    t, p = [10, 20, 30], [0.4, 0.5, 0.6]
    assert markets.price_at(t, p, 25) == 0.5
    assert markets.price_at(t, p, 30) == 0.6
    assert markets.price_at(t, p, 9) is None
    assert markets.price_at(t, p, 100, max_age=5) is None
    assert markets.price_at([], [], 5) is None


def test_line_move_follows_the_side_the_model_liked():
    assert markets.line_move([0.7, 0.3], [0.5, 0.5], [0.6, 0.6]) == pytest.approx([0.1, -0.1])
