import numpy as np
import pytest

from mathsims import galaxy, gray_scott, physarum


def test_physarum_step_moves_agents_and_keeps_them_on_grid():
    rng = np.random.default_rng(0)
    s0 = physarum.init(n=30, agents=200, rng=rng)
    s1 = physarum.step(s0, rng)
    assert s1.step == 1 and s0.step == 0
    assert (s1.pos >= 0).all() and (s1.pos < 30).all()
    moved = (s1.pos - s0.pos + 15) % 30 - 15  # shortest way round the wrapped grid
    np.testing.assert_allclose(np.hypot(*moved.T), 1, atol=1e-6)
    assert s1.trail.sum() > 0 and s0.trail.sum() == 0


def test_physarum_trail_stays_non_negative():
    rng = np.random.default_rng(1)
    s = physarum.init(n=24, agents=100, rng=rng)
    for _ in range(20):
        s = physarum.step(s, rng)
    assert s.trail.min() >= 0


def test_galaxy_accel_points_toward_core():
    a = galaxy.accel(np.array([[1.0, 0.0]]))
    assert a[0, 0] > 0 and a[0, 1] == 0


def test_galaxy_disk_stars_orbit_their_core():
    rng = np.random.default_rng(0)
    core = np.array([2.0, -1.0])
    pos, vel = galaxy.disk(core, np.zeros(2), 100, rng)
    r = pos - core
    assert np.hypot(*r.T).max() <= 1 + 1e-9
    np.testing.assert_allclose(np.sum(r * vel, axis=1), 0, atol=1e-12)  # tangential


def test_galaxy_flyby_conserves_core_momentum():
    snaps, tag = galaxy.flyby(n=10, steps=400, record_every=100)
    assert len(snaps) == 4 and tag.tolist() == [0] * 10 + [1] * 10
    centres = [cores.mean(0) for _, cores, _ in snaps]
    drift = np.diff(centres, axis=0)
    np.testing.assert_allclose(drift - drift[0], 0, atol=1e-9)  # centre of mass moves uniformly


def test_gray_scott_uniform_state_is_steady():
    U, V = np.ones((8, 8)), np.zeros((8, 8))
    U2, V2 = gray_scott.step(U, V)
    np.testing.assert_allclose(U2, 1)
    np.testing.assert_allclose(V2, 0)


def test_gray_scott_patterns_persist_and_stay_bounded():
    U, V = gray_scott.run(*gray_scott.init(n=64, seeds=3, size=5), 500)
    assert 0 <= U.min() and U.max() <= 1.1
    assert 0 <= V.min() and V.max() <= 1
    assert (V > 0.1).mean() > 0.01


def test_gray_scott_rejects_tiny_grid():
    with pytest.raises(ValueError, match="too small"):
        gray_scott.init(n=10, size=5)
