"""Figure helpers shared by the animations."""

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.text import Text


def full_frame(size: tuple[float, float]) -> tuple[Figure, Axes]:
    """A figure whose single axes fills the canvas, with no ticks or frame."""
    fig = plt.figure(figsize=size)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_axis_off()
    return fig, ax


def axes_3d(fig: Figure, inset: float = 0.08, show_axes: bool = True) -> Axes:
    """3D axes that overflow the canvas slightly, with faint panes and grid."""
    ax = fig.add_axes((-inset, -inset, 1 + 2 * inset, 1 + 2 * inset), projection="3d")
    if not show_axes:
        ax.set_axis_off()
        return ax
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((0, 0, 0, 0))
        axis._axinfo["grid"].update(color=(1, 1, 1, 0.08))
        axis.set_tick_params(colors=(1, 1, 1, 0.3), labelsize=7)
    return ax


def caption(fig: Figure) -> Text:
    """Top-left status line, updated each frame."""
    return fig.text(0.015, 0.975, "", color="w", va="top", fontsize=10)
