"""Save rendered frames as GIF / WebP (GIF supports 1-bit transparency)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image


def _duration_ms(fps: float) -> int:
    return max(int(round(1000.0 / max(float(fps), 1e-3))), 1)


def _has_alpha(frames: List[Image.Image]) -> bool:
    return any(frame.mode == "RGBA" for frame in frames)


def _quantize_opaque(frame: Image.Image, colors: int) -> Image.Image:
    return frame.convert("RGB").quantize(
        colors=colors,
        method=Image.Quantize.MEDIANCUT,
        dither=Image.Dither.FLOYDSTEINBERG,
    )


def _quantize_with_transparency(
    frame: Image.Image,
    colors: int,
    alpha_threshold: int,
) -> Image.Image:
    """
    GIF only supports binary transparency (one palette index).

    Soft gaussian edges are thresholded. Prefer ``.webp`` for true alpha.
    """
    rgba = np.asarray(frame.convert("RGBA"), dtype=np.uint8)
    opaque = rgba[..., 3] >= int(alpha_threshold)

    rgb = rgba[..., :3].copy()
    rgb[~opaque] = 0
    n_colors = int(max(2, min(colors, 255)))
    quantized = Image.fromarray(rgb, mode="RGB").quantize(
        colors=n_colors,
        method=Image.Quantize.MEDIANCUT,
        dither=Image.Dither.FLOYDSTEINBERG,
    )

    # Reserve palette index 0 for transparency; shift other indices by +1.
    indices = np.asarray(quantized, dtype=np.int16)
    indices = np.minimum(indices + 1, 255).astype(np.uint8)
    indices[~opaque] = 0

    pal = bytearray(quantized.getpalette() or [])
    if len(pal) < 768:
        pal.extend([0] * (768 - len(pal)))
    new_pal = bytearray(768)
    new_pal[0:3] = b"\x00\x00\x00"
    new_pal[3:768] = pal[0:765]

    out = Image.fromarray(indices, mode="P")
    out.putpalette(new_pal)
    out.info["transparency"] = 0
    return out


def save_gif(
    frames: List[Image.Image],
    output_path: Path,
    *,
    fps: float = 20.0,
    colors: int = 256,
    loop: int = 0,
    optimize: bool = True,
    alpha_threshold: int = 10,
) -> Path:
    if not frames:
        raise ValueError("No frames to save")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    colors = int(max(2, min(colors, 256)))
    duration_ms = _duration_ms(fps)
    transparent = _has_alpha(frames)

    quantized = [
        (
            _quantize_with_transparency(frame, colors, alpha_threshold)
            if transparent
            else _quantize_opaque(frame, colors)
        )
        for frame in frames
    ]

    kwargs = dict(
        save_all=True,
        append_images=quantized[1:],
        duration=duration_ms,
        loop=loop,
        optimize=optimize,
        disposal=2,
    )
    if transparent:
        kwargs["transparency"] = 0

    quantized[0].save(output_path, **kwargs)
    return output_path


def save_webp(
    frames: List[Image.Image],
    output_path: Path,
    *,
    fps: float = 20.0,
    quality: int = 80,
    loop: int = 0,
) -> Path:
    if not frames:
        raise ValueError("No frames to save")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    converted = [
        f.convert("RGBA") if f.mode == "RGBA" else f.convert("RGB") for f in frames
    ]
    converted[0].save(
        output_path,
        save_all=True,
        append_images=converted[1:],
        duration=_duration_ms(fps),
        loop=loop,
        quality=quality,
        method=6,
    )
    return output_path


def save_animation(
    frames: List[Image.Image],
    output_path: Path,
    *,
    fps: float = 20.0,
    colors: int = 256,
    loop: int = 0,
    optimize: bool = True,
    alpha_threshold: int = 10,
) -> Tuple[Path, str]:
    output_path = Path(output_path)
    if output_path.suffix.lower() == ".webp":
        return save_webp(frames, output_path, fps=fps, loop=loop), "webp"
    return (
        save_gif(
            frames,
            output_path,
            fps=fps,
            colors=colors,
            loop=loop,
            optimize=optimize,
            alpha_threshold=alpha_threshold,
        ),
        "gif",
    )
