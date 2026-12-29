"""Stage 6: environments on the grid agree with envdist.py, and the predictor finds what was planted."""
import numpy as np

from atomarrays import grid
from atomarrays.envdist import Environments


def points(mask):
    k = np.flatnonzero([(int(mask) >> b) & 1 for b in range(49)])
    return np.c_[k % 7 - 3, k // 7 - 3]


def test_environments_match_envdist():
    rng = np.random.default_rng(0)
    for m in (3, 6):
        shot = (rng.random(grid.SITES) < 0.5).astype(np.uint8)
        pos = grid.positions(shot) / 9.7                       # any common unit of length
        ref = Environments(pos, m)
        for i, site in enumerate(np.flatnonzero(shot)):
            envs = grid.site_environments(shot, site, m)
            assert all(len(points(e)) == m - 1 for e in envs)
            r = np.linalg.norm(np.concatenate([points(e) for e in envs]), axis=1)
            K = (lambda V: V / (1 + V))((9.7 / 6 / r) ** 6)
            assert np.isclose(K.sum() / len(envs), ref.share[i] @ (ref.k[:, 0].sum(1) - 1), atol=1e-6)
            assert len(set(envs.tolist())) == (ref.share[i] > 0).sum()


def test_symmetric_neighbours_are_one_environment():
    keys = set()
    for d in (1, -1, grid.COLS, -grid.COLS):
        shot = np.zeros(grid.SITES, np.uint8)
        site = 5 * grid.COLS + 9
        shot[[site, site + d]] = 1
        keys.add(int(grid.site_environments(shot, site, 2)[0]))
    assert len(keys) == 1


def planted(rule, shots=3000, seed=1):
    rng = np.random.default_rng(seed)
    load = (rng.random((shots, grid.SITES)) < 0.5).astype(np.uint8)
    g = np.pad(load.reshape(shots, grid.ROWS, grid.COLS), ((0, 0), (3, 3), (3, 3)))
    hit = (rng.random(load.shape) < rule(g)[:, 3:-3, 3:-3].reshape(load.shape)) & (load == 1)
    return load, hit.astype(np.uint8), grid.folds(2200, shots - 2200)


def total(p, load, hit, train):
    t = train == 0
    return grid.shot_loss(p[t], load[t], hit[t]).sum()


def test_predictor_finds_a_planted_dependence_on_the_nearest_neighbours():
    near = lambda g: sum(np.roll(g, s, a) for s in (1, -1) for a in (1, 2))  # noqa: E731
    load, hit, train = planted(lambda g: np.array([0.8, 0.5, 0.3, 0.2, 0.1])[near(g)])
    site = total(grid.calibrate(None, load, hit, train), load, hit, train)
    prev = np.full(load.shape, hit.sum() / load.sum(), np.float32)
    for m in (2, 3, 4, 6):                         # step by step, as in run_stage6.py
        rate, _ = grid.environment_rate(load, hit, train, m, 30, prev)
        prev = rate
    truth = np.array([0.8, 0.5, 0.3, 0.2, 0.1])[near(np.pad(load.reshape(-1, 11, 18), ((0, 0), (3, 3), (3, 3))))]
    best = total(truth[:, 3:-3, 3:-3].reshape(load.shape), load, hit, train)
    got = total(grid.calibrate(rate, load, hit, train), load, hit, train)
    assert (site - got) > 0.9 * (site - best)


def test_no_gain_where_there_is_nothing_to_find():
    load, hit, train = planted(lambda g: np.full(g.shape, 0.4))
    site = total(grid.calibrate(None, load, hit, train), load, hit, train)
    prev = np.full(load.shape, hit.sum() / load.sum(), np.float32)
    rate, _ = grid.environment_rate(load, hit, train, 6, 100, prev)
    atoms = load[train == 0].sum()
    assert (site - total(grid.calibrate(rate, load, hit, train), load, hit, train)) / atoms < 2e-4
    assert (site - total(grid.calibrate(grid.degree_rate(load, hit, train), load, hit, train), load, hit, train)) / atoms < 2e-4


def test_reach():
    assert grid.reach([0, 5, 9, 9.5, 10, 10, 10]) == 3
    assert 3 < grid.reach([0, 1, 5, 9.5, 10, 10, 10]) < 4


def test_copied_and_empty_shots_never_cross_the_split():
    from scripts.run_stage6 import split
    rng = np.random.default_rng(3)
    filled = (rng.random((900, grid.SITES)) < 0.5).astype(np.uint8)
    filled = np.r_[filled, filled[-300:], np.zeros((50, grid.SITES), np.uint8)]
    parts = split(18, filled)
    assert sum(map(len, parts)) == 900
    seen = [set(map(bytes, filled[p])) for p in parts]
    assert not (seen[0] & seen[1] or seen[0] & seen[2] or seen[1] & seen[2])
