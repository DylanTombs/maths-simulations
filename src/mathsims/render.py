"""Write animations to mp4 with the ffmpeg bundled by imageio-ffmpeg."""

from pathlib import Path

import imageio_ffmpeg
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation


def save(anim: FuncAnimation, path: Path | str, fps: int = 30, dpi: int = 100) -> Path:
    """Render every frame of anim to path (an .mp4) and close its figure."""
    path = Path(path)
    if path.suffix.lower() != ".mp4":
        raise ValueError(f"expected an .mp4 path, got {path}")
    if fps < 1:
        raise ValueError(f"fps must be positive, got {fps}")
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    writer = FFMpegWriter(fps=fps, bitrate=8000, extra_args=["-pix_fmt", "yuv420p"])
    try:
        anim.save(path, writer=writer, dpi=dpi)
    finally:
        plt.close(anim._fig)
    return path
