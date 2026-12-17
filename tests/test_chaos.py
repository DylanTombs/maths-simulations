import numpy as np
import pytest

from mathsims import aizawa, double_pendulum, lorenz


def test_lorenz_fixed_point_is_stationary():
    c = np.sqrt(lorenz.BETA * (lorenz.RHO - 1))
    fixed = np.array([[c, c, lorenz.RHO - 1]])
    np.testing.assert_allclose(lorenz.rhs(fixed), 0, atol=1e-12)


def test_lorenz_trajectories_diverge_but_stay_bounded():
    traj = lorenz.trajectories(n=4, steps=4000)
    assert traj.shape == (4000, 4, 3)
    widths = lorenz.spread(traj)
    assert widths[-1] > 1000 * widths[0]
    assert np.abs(traj).max() < 60


def test_lorenz_is_deterministic_for_a_seed():
    np.testing.assert_array_equal(lorenz.trajectories(steps=50), lorenz.trajectories(steps=50))


def test_double_pendulum_conserves_energy():
    states = double_pendulum.simulate(n=3, steps=1000)
    e = double_pendulum.energy(states)
    assert np.abs(e - e[0]).max() < 1e-4


def test_double_pendulum_rest_state_stays_at_rest():
    rest = np.zeros((1, 4))
    np.testing.assert_allclose(double_pendulum.rhs(rest), 0, atol=1e-12)


def test_double_pendulum_tips_lie_within_reach():
    x1, y1, x2, y2 = double_pendulum.tips(double_pendulum.simulate(n=5, steps=200))
    np.testing.assert_allclose(np.hypot(x1, y1), 1)
    assert np.hypot(x2, y2).max() <= 2 + 1e-9


def test_initial_states_spread_first_angle_only():
    s = double_pendulum.initial_states(n=5, spread=1e-3)
    assert s[:, 0].max() - s[:, 0].min() == pytest.approx(1e-3)
    assert np.ptp(s[:, 1:], axis=0).max() == 0


def test_aizawa_cloud_settles_on_bounded_attractor():
    p = aizawa.cloud(n=500, burn_in=800)
    assert p.shape == (500, 3)
    assert np.isfinite(p).all()
    assert np.abs(p[:, :2]).max() < 2.5
    assert -1.5 < p[:, 2].min() and p[:, 2].max() < 2.5


def test_aizawa_step_returns_new_array():
    p = np.zeros((2, 3))
    q = aizawa.step(p)
    assert q is not p and (p == 0).all()
