"""Load 3D Gaussian Splatting / generic PLY files into Open3D geometries."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np
import open3d as o3d

# SH C0 constant used by 3DGS to convert DC coefficients to RGB.
_SH_C0 = 0.28209479177387814


def supports_native_gaussian_splat() -> bool:
    """Return True if this Open3D build can render with the gaussianSplat shader."""
    return hasattr(o3d.io, "CONTAINS_GAUSSIAN_SPLATS")


def _sh_dc_to_rgb(f_dc: np.ndarray) -> np.ndarray:
    rgb = f_dc * _SH_C0 + 0.5
    return np.clip(rgb, 0.0, 1.0).astype(np.float32)


def _tensor_attr_numpy(point_map: Any, name: str) -> Optional[np.ndarray]:
    """Safely read a tensor PointCloud attribute as numpy."""
    try:
        return point_map[name].numpy()
    except Exception:
        pass
    try:
        value = getattr(point_map, name)
        if hasattr(value, "numpy"):
            return value.numpy()
    except Exception:
        pass
    return None


def _extract_colors_from_tensor_pcd(t_pcd: Any, n_points: int) -> np.ndarray:
    point = t_pcd.point

    f_dc = _tensor_attr_numpy(point, "f_dc")
    if f_dc is None:
        parts = []
        for i in range(3):
            part = _tensor_attr_numpy(point, f"f_dc_{i}")
            if part is None:
                parts = []
                break
            parts.append(np.asarray(part).reshape(-1, 1))
        if parts:
            f_dc = np.concatenate(parts, axis=1)

    if f_dc is not None:
        f_dc = np.asarray(f_dc)
        if f_dc.ndim == 1:
            f_dc = f_dc.reshape(-1, 3)
        return _sh_dc_to_rgb(f_dc)

    colors = _tensor_attr_numpy(point, "colors")
    if colors is not None:
        colors = np.asarray(colors, dtype=np.float32)
        if colors.max() > 1.0:
            colors = colors / 255.0
        return np.clip(colors, 0.0, 1.0)

    return np.full((n_points, 3), 0.7, dtype=np.float32)


def _apply_model_rotation(
    geometry: Any,
    rotate_xyz_deg: Tuple[float, float, float],
    center: np.ndarray,
) -> None:
    rx, ry, rz = rotate_xyz_deg
    if rx == 0.0 and ry == 0.0 and rz == 0.0:
        return
    rotation = np.asarray(
        o3d.geometry.get_rotation_matrix_from_xyz(
            np.deg2rad(np.array([rx, ry, rz], dtype=np.float64))
        ),
        dtype=np.float64,
    )
    geometry.rotate(rotation, center.astype(np.float64))


def _load_native_gaussian_splat(
    path: Path,
    rotate_xyz_deg: Tuple[float, float, float],
    antialias: bool,
) -> Tuple[Any, o3d.visualization.rendering.MaterialRecord, np.ndarray, float]:
    pcd = o3d.t.io.read_point_cloud(str(path))
    positions = pcd.point.positions.numpy()
    center = positions.mean(axis=0).astype(np.float64)
    extent = float(np.linalg.norm(positions.max(axis=0) - positions.min(axis=0)))
    _apply_model_rotation(pcd, rotate_xyz_deg, center)

    positions = pcd.point.positions.numpy()
    center = positions.mean(axis=0).astype(np.float64)
    extent = float(np.linalg.norm(positions.max(axis=0) - positions.min(axis=0)))

    mat = o3d.visualization.rendering.MaterialRecord()
    mat.shader = "gaussianSplat"
    if antialias and hasattr(mat, "gaussian_splat_antialias"):
        mat.gaussian_splat_antialias = True
    return pcd, mat, center, max(extent, 1e-6)


def _load_as_colored_point_cloud(
    path: Path,
    rotate_xyz_deg: Tuple[float, float, float],
) -> Tuple[o3d.geometry.PointCloud, o3d.visualization.rendering.MaterialRecord, np.ndarray, float]:
    """Fallback: load PLY attributes and paint from SH DC / vertex colors."""
    positions: Optional[np.ndarray] = None
    colors: Optional[np.ndarray] = None

    try:
        t_pcd = o3d.t.io.read_point_cloud(str(path))
        positions = t_pcd.point.positions.numpy().astype(np.float64)
        colors = _extract_colors_from_tensor_pcd(t_pcd, positions.shape[0])
    except Exception:
        positions = None

    pcd = o3d.geometry.PointCloud()
    if positions is not None and positions.size > 0:
        pcd.points = o3d.utility.Vector3dVector(positions)
        pcd.colors = o3d.utility.Vector3dVector(colors.astype(np.float64))
    else:
        pcd = o3d.io.read_point_cloud(str(path))
        if not pcd.has_colors():
            pcd.paint_uniform_color([0.7, 0.7, 0.7])

    points = np.asarray(pcd.points)
    if points.size == 0:
        raise ValueError(f"No points found in PLY file: {path}")

    center = points.mean(axis=0).astype(np.float64)
    extent = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
    _apply_model_rotation(pcd, rotate_xyz_deg, center)

    points = np.asarray(pcd.points)
    center = points.mean(axis=0).astype(np.float64)
    extent = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))

    mat = o3d.visualization.rendering.MaterialRecord()
    mat.shader = "defaultUnlit"
    mat.point_size = 2.0
    return pcd, mat, center, max(extent, 1e-6)


def load_splat_geometry(
    path: Path,
    rotate_xyz_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    antialias: bool = False,
    force_point_cloud: bool = False,
) -> Tuple[Any, o3d.visualization.rendering.MaterialRecord, np.ndarray, float, str]:
    """
    Load a PLY (or compatible splat) file.

    Returns
    -------
    geometry, material, center, extent, mode
        mode is \"gaussianSplat\" or \"pointCloud\".
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")

    if not force_point_cloud and supports_native_gaussian_splat():
        gtype = o3d.io.read_file_geometry_type(str(path))
        if gtype & o3d.io.CONTAINS_GAUSSIAN_SPLATS:
            geom, mat, center, extent = _load_native_gaussian_splat(
                path, rotate_xyz_deg, antialias
            )
            return geom, mat, center, extent, "gaussianSplat"

    geom, mat, center, extent = _load_as_colored_point_cloud(path, rotate_xyz_deg)
    return geom, mat, center, extent, "pointCloud"
