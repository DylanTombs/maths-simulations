"""Julia sets for z → z² + c, with c sweeping round a circle in the complex plane."""

import numpy as np
from matplotlib.animation import FuncAnimation

from .figures import caption, full_frame

ESCAPE_RADIUS = 2.0


def escape_time(c: complex, width=800, height=450, max_iter=160, span=1.6) -> np.ndarray:
    """Smoothed escape-time field; 0 marks points that never escape (the filled set)."""
    x = np.linspace(-span, span, width)
    y = np.linspace(-span * height / width, span * height / width, height)
    z = x[None, :] + 1j * y[:, None]
    smooth = np.zeros(z.shape)
    alive = np.ones(z.shape, bool)
    for i in range(max_iter):
        z[alive] = z[alive] ** 2 + c
        escaped = alive & (np.abs(z) > ESCAPE_RADIUS)
        smooth[escaped] = i + 1 - np.log2(np.log(np.abs(z[escaped])))
        alive &= ~escaped
    return np.sqrt(np.maximum(smooth, 0))


def c_at(f: int, frames: int, radius=0.7885, centre=2.5, swing=0.45) -> complex:
    """c on the circle |c| = radius, its angle swinging through the most intricate band."""
    return radius * np.exp(1j * (centre + swing * np.sin(2 * np.pi * f / frames)))


def animate(frames: int = 240, width: int = 800, height: int = 450, max_iter=160):
    fig, ax = full_frame((12.8, 7.2))
    field = escape_time(c_at(0, frames), width, height, max_iter)
    img = ax.imshow(field, cmap="magma", vmin=0, vmax=np.sqrt(max_iter), aspect="auto")
    label = caption(fig)

    def update(f: int):
        c = c_at(f, frames)
        img.set_data(escape_time(c, width, height, max_iter))
        label.set_text(f"Julia set  z → z² + c  |  c = {c.real:+.4f} {c.imag:+.4f}i")
        return [img]

    return FuncAnimation(fig, update, frames=frames)


def build(fast: bool = False) -> FuncAnimation:
    if fast:
        return animate(frames=4, width=64, height=36, max_iter=30)
    return animate()
