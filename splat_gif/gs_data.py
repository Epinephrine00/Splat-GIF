"""Load official-style 3D Gaussian Splatting PLY into numpy arrays."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

try:
    from plyfile import PlyData
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "plyfile 패키지가 필요합니다. pip install plyfile 후 다시 실행하세요."
    ) from exc

_SH_C0 = 0.28209479177387814


@dataclass
class GaussianCloud:
    """Activated (linear) Gaussian attributes ready for rendering."""

    means: np.ndarray  # (N, 3) float32
    quats: np.ndarray  # (N, 4) float32, wxyz
    scales: np.ndarray  # (N, 3) float32, linear
    opacities: np.ndarray  # (N,) float32, [0, 1]
    f_dc: np.ndarray  # (N, 3) float32, SH DC
    f_rest: Optional[np.ndarray] = None  # (N, K, 3) or None

    @property
    def count(self) -> int:
        return int(self.means.shape[0])

    @property
    def center(self) -> np.ndarray:
        """Stable framing center: AABB mid of sufficiently opaque gaussians."""
        return self.framing_center()

    def framing_center(self, opacity_floor: float = 0.05) -> np.ndarray:
        """
        Look-at target that keeps the visible object near image center.

        Opacity-weighted means bias toward dense bases and leave thin parts
        (necks/legs) clipped. Use a percentile-trimmed AABB center of opaque
        gaussians so tall objects stay framed.
        """
        opac = self.opacities.astype(np.float64)
        means = self.means.astype(np.float64)
        mask = opac >= float(opacity_floor)
        if int(mask.sum()) < 32:
            mask = opac >= float(np.quantile(opac, 0.5))
        pts = means[mask]
        if pts.shape[0] == 0:
            return means.mean(axis=0)

        lo = np.percentile(pts, 2, axis=0)
        hi = np.percentile(pts, 98, axis=0)
        return (0.5 * (lo + hi)).astype(np.float64)

    @property
    def extent(self) -> float:
        opac = self.opacities.astype(np.float64)
        means = self.means.astype(np.float64)
        mask = opac >= 0.05
        pts = means[mask] if np.any(mask) else means
        lo = np.percentile(pts, 5, axis=0)
        hi = np.percentile(pts, 95, axis=0)
        return float(max(np.linalg.norm(hi - lo), 1e-6))

    def colors_dc(self) -> np.ndarray:
        return np.clip(self.f_dc * _SH_C0 + 0.5, 0.0, 1.0).astype(np.float32)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _rotation_matrix_xyz(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    rx, ry, rz = np.deg2rad([rx_deg, ry_deg, rz_deg])
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    rx_m = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    ry_m = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    rz_m = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return rz_m @ ry_m @ rx_m


def _mat_to_quat_wxyz(r: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to unit quaternion (w, x, y, z)."""
    m = np.asarray(r, dtype=np.float64)
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0:
        s = 0.5 / np.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (m[2, 1] - m[1, 2]) * s
        y = (m[0, 2] - m[2, 0]) * s
        z = (m[1, 0] - m[0, 1]) * s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    return (q / max(np.linalg.norm(q), 1e-12)).astype(np.float32)


def _quat_multiply_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product for batches; both (..., 4) in wxyz."""
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    ).astype(np.float32)


def apply_model_rotation(
    cloud: GaussianCloud,
    rotate_xyz_deg: Tuple[float, float, float],
) -> GaussianCloud:
    rx, ry, rz = rotate_xyz_deg
    if rx == 0.0 and ry == 0.0 and rz == 0.0:
        return cloud

    r = _rotation_matrix_xyz(rx, ry, rz)
    center = cloud.center
    means = ((cloud.means.astype(np.float64) - center) @ r.T + center).astype(np.float32)
    q_r = _mat_to_quat_wxyz(r)
    quats = _quat_multiply_wxyz(np.broadcast_to(q_r, cloud.quats.shape), cloud.quats)
    # Renormalize
    quats = quats / np.clip(np.linalg.norm(quats, axis=1, keepdims=True), 1e-12, None)
    return GaussianCloud(
        means=means,
        quats=quats.astype(np.float32),
        scales=cloud.scales,
        opacities=cloud.opacities,
        f_dc=cloud.f_dc,
        f_rest=cloud.f_rest,
    )


def load_gaussian_ply(path: Path) -> GaussianCloud:
    """Load a 3DGS PLY (Inria / common exporters)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")

    ply = PlyData.read(str(path))
    vertex = ply["vertex"]
    names = set(vertex.data.dtype.names or [])

    required = {"x", "y", "z", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"}
    missing = required - names
    if missing:
        raise ValueError(
            f"3D Gaussian Splatting PLY에 필요한 속성이 없습니다: {sorted(missing)}. "
            f"일반 포인트클라우드라면 --force-point-cloud 를 사용하세요."
        )

    means = np.stack([vertex["x"], vertex["y"], vertex["z"]], axis=1).astype(np.float32)
    scales = np.exp(
        np.stack([vertex["scale_0"], vertex["scale_1"], vertex["scale_2"]], axis=1).astype(np.float32)
    )
    opacities = _sigmoid(np.asarray(vertex["opacity"], dtype=np.float32).reshape(-1))
    quats = np.stack(
        [vertex["rot_0"], vertex["rot_1"], vertex["rot_2"], vertex["rot_3"]],
        axis=1,
    ).astype(np.float32)
    quats = quats / np.clip(np.linalg.norm(quats, axis=1, keepdims=True), 1e-12, None)

    if {"f_dc_0", "f_dc_1", "f_dc_2"} <= names:
        f_dc = np.stack([vertex["f_dc_0"], vertex["f_dc_1"], vertex["f_dc_2"]], axis=1).astype(
            np.float32
        )
    elif {"red", "green", "blue"} <= names:
        rgb = np.stack([vertex["red"], vertex["green"], vertex["blue"]], axis=1).astype(np.float32)
        if rgb.max() > 1.0:
            rgb = rgb / 255.0
        f_dc = ((rgb - 0.5) / _SH_C0).astype(np.float32)
    else:
        f_dc = np.zeros((means.shape[0], 3), dtype=np.float32)

    # Optional higher-order SH (f_rest_0 ...), stored as (N, 45) for degree 3 etc.
    rest_names = sorted(
        [n for n in names if n.startswith("f_rest_")],
        key=lambda s: int(s.split("_")[-1]),
    )
    f_rest = None
    if rest_names:
        rest = np.stack([vertex[n] for n in rest_names], axis=1).astype(np.float32)
        # Common layout: (N, 3 * ((deg+1)^2 - 1)) interleaved by coefficient then RGB,
        # or (N, ((deg+1)^2-1), 3). Keep flat; renderer may use DC only for now.
        f_rest = rest

    return GaussianCloud(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        f_dc=f_dc,
        f_rest=f_rest,
    )


def pack_gaussian_ssbo(cloud: GaussianCloud) -> Tuple[np.ndarray, int]:
    """
    Pack into flat float32 buffer:
    [pos3, rot4, scale3, opacity1, sh_dc3] per gaussian -> 14 floats
    Returns (buffer, sh_dim).
    """
    n = cloud.count
    sh_dim = 3
    total_dim = 3 + 4 + 3 + 1 + sh_dim
    buf = np.empty((n, total_dim), dtype=np.float32)
    buf[:, 0:3] = cloud.means
    buf[:, 3:7] = cloud.quats
    buf[:, 7:10] = cloud.scales
    buf[:, 10] = cloud.opacities
    buf[:, 11:14] = cloud.f_dc
    return buf.reshape(-1), sh_dim
