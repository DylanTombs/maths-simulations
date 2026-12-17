"""An exponential zoom into Seahorse Valley on the Mandelbrot set."""

import numpy as np
from matplotlib.animation import FuncAnimation

from .figures import caption, full_frame

SEAHORSE = (-0.743643887, 0.131825904)
ESCAPE_RADIUS = 4.0


def escape_time(cx: float, cy: float, span: float, width=960, height=540, max_iter=400):
    """Banded smooth colouring in [0, 1]; 0 inside the set."""
    x = np.linspace(cx - span, cx + span, width)
    y = np.linspace(cy - span * height / width, cy + span * height / width, height)
    c = x[None, :] + 1j * y[:, None]
    z = np.zeros_like(c)
    smooth = np.zeros(c.shape)
    alive = np.ones(c.shape, bool)
    for i in range(max_iter):
        z[alive] = z[alive] ** 2 + c[alive]
        escaped = alive & (np.abs(z) > ESCAPE_RADIUS)
        smooth[escaped] = i + 1 - np.log2(np.log(np.abs(z[escaped])))
        alive &= ~escaped
    return np.where(alive, 0.0, np.sin(np.log1p(np.maximum(smooth, 0)) * 2.2) ** 2)


def span_at(f: int, frames: int, span0: float = 1.5, span1: float = 6e-4) -> float:
    """Geometric interpolation, so every frame zooms by the same factor."""
    return span0 * (span1 / span0) ** (f / max(frames - 1, 1))


def iterations_for(zoom: float, base: int = 150, per_decade: int = 120) -> int:
    """Deeper zooms need more iterations to resolve the boundary."""
    return int(base + per_decade * np.log10(max(zoom, 1.0)))


def animate(frames: int = 240, width: int = 960, height: int = 540, base_iter: int = 150):
    cx, cy = SEAHORSE
    fig, ax = full_frame((12.8, 7.2))
    img = ax.imshow(
        escape_time(cx, cy, span_at(0, frames), width, height, base_iter),
        cmap="magma",
        vmin=0,
        vmax=1,
        aspect="auto",
    )
    label = caption(fig)

    def update(f: int):
        span = span_at(f, frames)
        zoom = span_at(0, frames) / span
        img.set_data(escape_time(cx, cy, span, width, height, iterations_for(zoom, base_iter)))
        label.set_text(f"Mandelbrot  |  Seahorse Valley  |  zoom ×{zoom:,.0f}")
        return [img]

    return FuncAnimation(fig, update, frames=frames)


def build(fast: bool = False) -> FuncAnimation:
    if fast:
        return animate(frames=4, width=64, height=36, base_iter=30)
    return animate()
