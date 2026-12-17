import numpy as np
import pytest

from mathsims.integrate import integrate, rk4_step


def test_rk4_matches_exponential_decay():
    f = lambda y: -y  # noqa: E731
    out = integrate(f, np.array([1.0]), 0.01, 100)
    assert out.shape == (100, 1)
    assert out[-1, 0] == pytest.approx(np.exp(-1.0), rel=1e-8)


def test_rk4_step_does_not_mutate_state():
    state = np.array([1.0, 2.0])
    rk4_step(lambda y: y, state, 0.1)
    np.testing.assert_array_equal(state, [1.0, 2.0])


def test_integrate_rejects_zero_steps():
    with pytest.raises(ValueError, match="steps"):
        integrate(lambda y: y, np.zeros(1), 0.1, 0)
