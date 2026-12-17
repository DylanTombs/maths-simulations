"""The shared dark look. Call apply_style() once before building figures."""

import matplotlib.pyplot as plt

BG = "#05060a"
EDGE = "#2a2d36"
GRID = "#16181f"


def apply_style() -> None:
    plt.style.use("dark_background")
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": BG,
            "axes.edgecolor": EDGE,
            "grid.color": GRID,
            "font.family": "monospace",
            "font.size": 9,
        }
    )
