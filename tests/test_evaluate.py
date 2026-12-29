"""Stages 4 and 5: the measures, the pieces and the cost model."""
import numpy as np
import pytest

from atomarrays.dataset import load
from atomarrays import choose
from atomarrays.evaluate import auc, halves, rule_quality, threshold
from atomarrays.pieces import Pieces, noisy_scores
from atomarrays.simulate import Simulator, random_pulse
from scripts.run_decision_rule import Costs

RECORDS = load("data/arrays.jsonl")


def test_auc_against_definition():
    rng = np.random.default_rng(0)
    s, g = rng.integers(0, 6, 40).astype(float), rng.random(40) < 0.4
    w = rng.integers(0, 4, (3, 40)).astype(float)
    for row, value in zip(w, auc(s, g, w)):
        num = den = 0
        for i in np.flatnonzero(g):
            for j in np.flatnonzero(~g):
                num += row[i] * row[j] * ((s[i] < s[j]) + 0.5 * (s[i] == s[j]))
                den += row[i] * row[j]
        assert value == pytest.approx(num / den)


def test_threshold_is_the_largest_that_keeps_the_precision():
    s = np.arange(10.0)
    g = np.array([1, 1, 1, 0, 1, 1, 1, 1, 1, 0], bool)
    assert threshold(s, g, 0.85) == 8 and rule_quality(s, g, 8) == (pytest.approx(8 / 9), 0.9)
    assert threshold(s, ~np.ones(10, bool)) == -np.inf
    # Tied signals are accepted or refused together.
    assert threshold(np.zeros(4), np.array([1, 1, 0, 0], bool), 0.9) == -np.inf


def test_halves_share_no_array():
    for fit, held in halves((10, 12), 5):
        assert not (fit.any(0) & held.any(0)).any() and not (fit.any(1) & held.any(1)).any()


def test_pieces_equal_exact_when_they_cover_the_array():
    rng = np.random.default_rng(0)
    for r in [r for r in RECORDS if r["n"] == 10][::20]:
        theta = random_pulse(rng)
        a, b = Simulator(r["positions"], np.pi), Pieces(r["positions"], np.pi, 10)
        (fa, ga), (fb, gb) = a.score_and_gradient(theta), b.score_and_gradient(theta)
        assert fb == pytest.approx(fa, abs=1e-5) and gb == pytest.approx(ga, abs=1e-4)


def test_noise_is_a_small_change():
    rng, r = np.random.default_rng(0), next(r for r in RECORDS if r["n"] == 6)
    theta = random_pulse(rng)
    exact = Simulator(r["positions"], np.pi).score(theta)
    assert noisy_scores(r["positions"], np.pi, [theta], 200, rng)[0] == pytest.approx(exact, abs=0.05)


def test_cost_model():
    c = Costs.__new__(Costs)
    c.tau, c.loss = 0.05, np.array([0.02, 0.2, 0.2])
    c.best = np.full((3, 150), 0.9)
    c.best[:, 0] = 1 - c.loss
    c.best[1, 3:] = 0.96                              # the second pair reaches the target at 4
    c.length = np.array([20, 20, 30])                 # the third never does
    c.new, c.new_hit, c.new_quality = np.full(3, 50.0), np.full(3, 10.0), np.full(3, 0.97)
    reached = c.best >= 0.95
    c.k_tune = np.where(reached.any(1), reached.argmax(1) + 1, 10**6)
    no, yes = np.zeros(3, bool), np.ones(3, bool)
    assert c.play(yes, no, None)[0].tolist() == [0, 0, 0]
    assert c.play(no, no, None)[0].tolist() == [50, 50, 50]
    assert c.play(no, yes, None)[0].tolist() == [1, 4, 30]
    cost, quality = c.play(c.loss < 0.05, yes, 10)
    assert cost.tolist() == [0, 4, 60] and quality == pytest.approx([0.98, 0.96, 0.97])
    assert c.best_k_stop(yes) == 4


def test_lists_of_candidates():
    loss = np.array([[0.01, 0.2, 0.3], [0.2, 0.02, 0.1], [0.3, 0.1, 0.04]])
    near = choose.nearest(1 - np.eye(3), k=3)
    assert near[:, 0].tolist() == [0, 1, 2]
    assert choose.best_of(loss, near, 1).tolist() == [0.01, 0.02, 0.04]
    # A forbidden source is never the first choice.
    assert (choose.nearest(1 - np.eye(3), ~np.eye(3, dtype=bool), 3)[:, 0] != np.arange(3)).all()
    # Source 1 is best on average; source 0 then helps most.
    assert choose.fixed_list(loss, 2) == [1, 0]
    # Without target 2, source 0 is best on average, although it is the worst for target 2.
    left = choose.fixed_list_left_out(loss, 1)
    assert choose.best_of(loss, left, 1).tolist() == [0.2, 0.02, 0.3]
    both = choose.with_generic(near, left)
    assert both[:, 0].tolist() == left[:, 0].tolist() and all(len(set(r)) == 3 for r in both.tolist())
    table = choose.compare({"D0": loss[:, 0], "x": loss[:, 1]}, 0.05)
    assert table["x"]["extra_loss_vs_D0"][0] == pytest.approx((loss[:, 1] - loss[:, 0]).mean())


def test_progress_counts_every_evaluation_once():
    # Three candidates are tried, then tuning starts from the second, the best.
    best, spent = choose.progress(np.array([0.5, 0.8, 0.6]), np.array([0.8, 0.7, 0.96, np.nan]))
    assert spent == 5 and best[:5].tolist() == [0.5, 0.8, 0.8, 0.8, 0.96] and len(best) == choose.BUDGET
    assert choose.cost(best, spent, 0.95) == (5, True) and choose.cost(best, spent, 0.99) == (5, False)
    assert choose.cost(best, spent, 0.45) == (1, True)
