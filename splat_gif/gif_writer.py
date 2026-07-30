"""Save rendered frames as a quantized GIF."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional

from PIL import Image


def save_gif(
    frames: List[Image.Image],
    output_path: Path,
    *,
    fps: float = 20.0,
    colors: int = 256,
    loop: int = 0,
    optimize: bool = True,
) -> Path:
    if not frames:
        raise ValueError("No frames to save")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    colors = int(max(2, min(colors, 256)))
    fps = max(float(fps), 1e-3)
    duration_ms = max(int(round(1000.0 / fps)), 1)

    quantized: List[Image.Image] = []
    for frame in frames:
        rgb = frame.convert("RGB")
        # Adaptive palette keeps orbit shading cleaner than web palette.
        q = rgb.quantize(colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG)
        quantized.append(q)

    quantized[0].save(
        output_path,
        save_all=True,
        append_images=quantized[1:],
        duration=duration_ms,
        loop=loop,
        optimize=optimize,
        disposal=2,
    )
    return output_path
