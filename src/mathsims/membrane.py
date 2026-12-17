"""A square drumhead: the 2D wave equation solved exactly as a sum of normal modes."""

import numpy as np
from matplotlib import cm
from matplotlib.animation import FuncAnimation

from .figures import axes_3d

# (amplitude, m, k) for each mode sin(mπx) sin(kπy)
MODES = ((1.0, 1, 1), (0.6, 2, 3), (0.45, 3, 1), (0.3, 4, 4), (0.25, 1, 5))


def displacement(t: float, n: int = 90, modes=MODES, c: float = 1.0):
    """u(x, y, t) = Σ A sin(mπx) sin(kπy) cos(cπ√(m² + k²) t) on the unit square."""
    x = np.linspace(0, 1, n)
    X, Y = np.meshgrid(x, x)
    Z = sum(
        a * np.sin(m * np.pi * X) * np.sin(k * np.pi * Y) * np.cos(c * np.pi * np.hypot(m, k) * t)
        for a, m, k in modes
    )
    return X, Y, Z


def animate(frames: int = 240, duration: float = 4.0, n: int = 90) -> FuncAnimation:
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(11, 8))
    ax = axes_3d(fig)
    surface = {"artist": None}

    def update(f: int):
        t = duration * f / frames
        X, Y, Z = displacement(t, n)
        if surface["artist"] is not None:
            surface["artist"].remove()
        surface["artist"] = ax.plot_surface(
            X,
            Y,
            Z,
            cmap=cm.RdPu_r,
            vmin=-2,
            vmax=2,
            rstride=2,
            cstride=2,
            linewidth=0.2,
            edgecolor=(1, 1, 1, 0.12),
        )
        ax.set_zlim(-2.4, 2.4)
        ax.view_init(elev=28, azim=-60 + 40 * np.sin(2 * np.pi * f / frames))
        ax.set_title(f"2D wave equation: vibrating membrane  |  t = {t:.3f}", color="w")
        return [surface["artist"]]

    return FuncAnimation(fig, update, frames=frames)


def build(fast: bool = False) -> FuncAnimation:
    return animate(frames=3, n=12) if fast else animate()
