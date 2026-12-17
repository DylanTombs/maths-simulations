import numpy as np
import pytest

from mathsims import julia, mandelbrot


def test_julia_origin_stays_bounded_for_c_zero():
    field = julia.escape_time(0j, width=41, height=41, max_iter=50, span=2.0)
    assert field[20, 20] == 0  # |z| < 1 never escapes when c = 0
    assert field[20, 32] > 0  # z0 = 1.2 escapes after a few squarings


def test_julia_c_sweeps_a_circle():
    for f in range(0, 240, 37):
        assert abs(julia.c_at(f, 240)) == pytest.approx(0.7885)


def test_mandelbrot_main_cardioid_is_inside():
    field = mandelbrot.escape_time(-0.25, 0.0, 0.2, width=21, height=21, max_iter=100)
    assert field[10, 10] == 0


def test_mandelbrot_far_points_escape_with_values_in_unit_range():
    field = mandelbrot.escape_time(3.0, 3.0, 0.5, width=10, height=10, max_iter=50)
    assert (field > 0).mean() > 0.9
    assert field.min() >= 0 and field.max() <= 1


def test_zoom_is_geometric():
    spans = [mandelbrot.span_at(f, 5) for f in range(5)]
    ratios = np.array(spans[1:]) / np.array(spans[:-1])
    np.testing.assert_allclose(ratios, ratios[0])
    assert spans[0] == pytest.approx(1.5) and spans[-1] == pytest.approx(6e-4)


def test_iterations_grow_with_zoom():
    assert mandelbrot.iterations_for(1) == 150
    assert mandelbrot.iterations_for(1000) == 150 + 360
