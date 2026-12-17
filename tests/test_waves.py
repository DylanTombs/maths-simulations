import numpy as np
import pytest

from mathsims import epicycles, membrane, ripple_tank


def test_membrane_edges_are_clamped():
    _, _, Z = membrane.displacement(0.37, n=30)
    for edge in (Z[0], Z[-1], Z[:, 0], Z[:, -1]):
        np.testing.assert_allclose(edge, 0, atol=1e-12)


def test_membrane_starts_at_full_amplitude():
    _, _, Z = membrane.displacement(0.0, n=3, modes=((1.0, 1, 1),))
    assert Z[1, 1] == pytest.approx(1.0)


def test_ripple_tank_edges_fixed_and_waves_spread():
    frames = ripple_tank.simulate(n=60, steps=90, record_every=10)
    assert len(frames) == 9
    last = frames[-1]
    assert np.all(last[[0, -1], :] == 0) and np.all(last[:, [0, -1]] == 0)
    assert np.abs(last).max() > 0.01


def test_ripple_tank_is_symmetric_between_mirror_sources():
    u = ripple_tank.simulate(n=61, steps=40, sources=((0.5, 0.3), (0.5, 0.7)))[-1]
    np.testing.assert_allclose(u, u[:, ::-1], atol=1e-2)


def test_ripple_tank_rejects_unstable_courant_number():
    with pytest.raises(ValueError, match="CFL"):
        ripple_tank.simulate(n=10, steps=1, c2=0.8)


def test_glyph_outline_is_centred_and_normalised():
    z = epicycles.glyph_outline(samples=256)
    assert z.shape == (256,)
    assert abs(z.mean()) < 1e-9
    assert np.abs(z).max() == pytest.approx(1.0)


def test_all_terms_reconstruct_the_outline_exactly():
    z = epicycles.glyph_outline(samples=64)
    coeffs, freqs = epicycles.coefficients(z, terms=64)
    pen = [epicycles.joints(coeffs, freqs, k / 64)[-1] for k in range(64)]
    np.testing.assert_allclose(pen, z, atol=1e-9)


def test_coefficients_are_sorted_by_size():
    coeffs, _ = epicycles.coefficients(epicycles.glyph_outline(samples=128), terms=20)
    assert np.all(np.diff(np.abs(coeffs)) <= 1e-15)


def test_coefficients_validate_term_count():
    with pytest.raises(ValueError):
        epicycles.coefficients(np.zeros(8, complex), terms=9)
