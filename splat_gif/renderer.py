"""Orbit-camera offscreen rendering for Gaussian splat / point cloud scenes."""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
import open3d as o3d
from PIL import Image


def _parse_color(color: Sequence[float] | str) -> np.ndarray:
    if isinstance(color, str):
        text = color.strip().lstrip("#")
        if text.lower().startswith("0x"):
            text = text[2:]
        if len(text) == 6:
            vals = [int(text[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
            return np.array(vals, dtype=np.float64)
        raise ValueError(f"Invalid hex color: {color}")
    vals = [float(c) for c in color]
    if len(vals) not in (3, 4):
        raise ValueError("Background color must be RGB or RGBA")
    rgb = vals[:3]
    if any(v > 1.0 for v in rgb):
        rgb = [v / 255.0 for v in rgb]
    return np.array(rgb, dtype=np.float64)


def _parse_bg_rgba(color: Sequence[float] | str) -> List[float]:
    if isinstance(color, str):
        rgb = _parse_color(color)
        return [float(rgb[0]), float(rgb[1]), float(rgb[2]), 1.0]
    vals = [float(c) for c in color]
    if len(vals) == 3:
        vals.append(1.0)
    if len(vals) != 4:
        raise ValueError("Background color must be RGB or RGBA")
    if any(v > 1.0 for v in vals[:3]):
        vals = [v / 255.0 if i < 3 else v for i, v in enumerate(vals)]
    return vals


def _orbit_eye(
    center: np.ndarray,
    distance: float,
    azimuth_deg: float,
    elevation_deg: float,
) -> np.ndarray:
    az = np.deg2rad(azimuth_deg)
    el = np.deg2rad(elevation_deg)
    offset = np.array(
        [
            distance * np.cos(el) * np.sin(az),
            distance * np.sin(el),
            distance * np.cos(el) * np.cos(az),
        ],
        dtype=np.float64,
    )
    return center + offset


def _make_gizmo(size: float, origin: np.ndarray) -> o3d.geometry.TriangleMesh:
    gizmo = o3d.geometry.TriangleMesh.create_coordinate_frame(size=size, origin=[0, 0, 0])
    gizmo.translate(origin.astype(np.float64))
    return gizmo


def _to_legacy_point_cloud(geometry: Any) -> o3d.geometry.PointCloud:
    """Convert tensor / legacy geometry into a legacy PointCloud for Visualizer."""
    if isinstance(geometry, o3d.geometry.PointCloud):
        return geometry

    # Tensor PointCloud (Open3D t.geometry)
    if hasattr(geometry, "point") and hasattr(geometry.point, "positions"):
        positions = geometry.point.positions.numpy().astype(np.float64)
        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(positions))

        colors = None
        point = geometry.point

        def _get(name: str):
            if hasattr(point, name):
                try:
                    return getattr(point, name).numpy()
                except Exception:
                    pass
            try:
                return point[name].numpy()
            except Exception:
                return None

        f_dc = _get("f_dc")
        if f_dc is not None:
            if f_dc.ndim == 1:
                f_dc = f_dc.reshape(-1, 3)
            colors = np.clip(f_dc * 0.28209479177387814 + 0.5, 0.0, 1.0)
        else:
            colors_attr = _get("colors")
            if colors_attr is not None:
                colors = colors_attr.astype(np.float64)
                if colors.max() > 1.0:
                    colors = colors / 255.0

        if colors is None:
            colors = np.full((positions.shape[0], 3), 0.7, dtype=np.float64)
        pcd.colors = o3d.utility.Vector3dVector(colors.astype(np.float64))
        return pcd

    raise TypeError(f"Unsupported geometry type for Visualizer fallback: {type(geometry)}")


def _camera_position(ctr: Any) -> np.ndarray:
    ext = np.asarray(ctr.convert_to_pinhole_camera_parameters().extrinsic, dtype=np.float64)
    r = ext[:3, :3]
    t = ext[:3, 3]
    return -r.T @ t


def _set_visualizer_camera(
    ctr: Any,
    center: np.ndarray,
    eye: np.ndarray,
    up: Sequence[float],
    zoom_unit_distance: float,
) -> None:
    """Set Visualizer camera using lookat/front/up/zoom.

    Open3D Visualizer maps zoom roughly linearly to camera distance for a given
    scene. ``zoom_unit_distance`` is the world distance observed at zoom=1.
    """
    center = np.asarray(center, dtype=np.float64)
    eye = np.asarray(eye, dtype=np.float64)
    front = eye - center
    norm = np.linalg.norm(front)
    if norm < 1e-12:
        front = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        norm = 1.0
    distance = float(norm)
    zoom = distance / max(zoom_unit_distance, 1e-6)
    zoom = float(np.clip(zoom, 1e-4, 100.0))

    ctr.set_lookat(center.tolist())
    ctr.set_up(list(up))
    ctr.set_front(front.tolist())
    ctr.set_zoom(zoom)


def _measure_zoom_unit_distance(
    ctr: Any,
    center: np.ndarray,
    direction: np.ndarray,
    up: Sequence[float],
) -> float:
    direction = np.asarray(direction, dtype=np.float64)
    if np.linalg.norm(direction) < 1e-12:
        direction = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    ctr.set_lookat(center.tolist())
    ctr.set_up(list(up))
    ctr.set_front(direction.tolist())
    ctr.set_zoom(1.0)
    cam = _camera_position(ctr)
    return max(float(np.linalg.norm(cam - center)), 1e-6)


def _render_with_offscreen(
    geometry: Any,
    material: o3d.visualization.rendering.MaterialRecord,
    center: np.ndarray,
    frames_meta: dict,
) -> Optional[List[Image.Image]]:
    """Try Filament OffscreenRenderer (works on some Linux setups)."""
    import sys

    # Windows Open3D builds do not support EGL headless OffscreenRenderer.
    if sys.platform.startswith("win"):
        return None

    try:
        renderer = o3d.visualization.rendering.OffscreenRenderer(
            frames_meta["width"], frames_meta["height"]
        )
    except Exception:
        return None

    try:
        renderer.scene.set_background(_parse_bg_rgba(frames_meta["bg_color"]))
        if hasattr(material, "point_size"):
            material.point_size = float(frames_meta["point_size"])
        renderer.scene.add_geometry("splat", geometry, material)

        if frames_meta["show_gizmo"]:
            gizmo = _make_gizmo(frames_meta["gizmo_size"], center)
            gizmo_mat = o3d.visualization.rendering.MaterialRecord()
            gizmo_mat.shader = "defaultUnlit"
            renderer.scene.add_geometry("gizmo", gizmo, gizmo_mat)

        frames: List[Image.Image] = []
        for i in range(frames_meta["num_frames"]):
            t = i / frames_meta["num_frames"] if frames_meta["num_frames"] else 0.0
            azimuth = frames_meta["start_azimuth_deg"] + frames_meta["orbit_degrees"] * t
            eye = _orbit_eye(
                center,
                frames_meta["distance"],
                azimuth,
                frames_meta["elevation_deg"],
            )
            renderer.setup_camera(
                float(frames_meta["fov_deg"]),
                center.tolist(),
                eye.tolist(),
                list(frames_meta["up"]),
            )
            arr = np.asarray(renderer.render_to_image())
            if arr.ndim == 2:
                arr = np.stack([arr] * 3, axis=-1)
            if arr.shape[-1] == 4:
                arr = arr[..., :3]
            frames.append(Image.fromarray(arr.astype(np.uint8), mode="RGB"))
        return frames
    finally:
        del renderer


def _render_with_visualizer(
    geometry: Any,
    center: np.ndarray,
    frames_meta: dict,
) -> List[Image.Image]:
    """Cross-platform path using Open3D Visualizer (hidden window)."""
    pcd = _to_legacy_point_cloud(geometry)
    width = frames_meta["width"]
    height = frames_meta["height"]

    vis = o3d.visualization.Visualizer()
    created = vis.create_window(
        window_name="splat-gif",
        width=width,
        height=height,
        visible=False,
    )
    if not created:
        raise RuntimeError("Failed to create Open3D Visualizer window")

    try:
        vis.add_geometry(pcd)
        if frames_meta["show_gizmo"]:
            vis.add_geometry(_make_gizmo(frames_meta["gizmo_size"], center))

        opt = vis.get_render_option()
        opt.background_color = _parse_color(frames_meta["bg_color"])
        opt.point_size = float(frames_meta["point_size"])

        ctr = vis.get_view_control()
        # FOV: Open3D ViewControl exposes change_field_of_view relative to current.
        # Approximate absolute FOV by resetting then applying delta from default (~60deg).
        try:
            current_fov = ctr.get_field_of_view()
            ctr.change_field_of_view(frames_meta["fov_deg"] - current_fov)
        except Exception:
            pass

        ref_dir = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        zoom_unit = _measure_zoom_unit_distance(ctr, center, ref_dir, frames_meta["up"])
        # Apply measurement with a poll so internal matrices settle.
        vis.poll_events()
        vis.update_renderer()
        zoom_unit = _measure_zoom_unit_distance(ctr, center, ref_dir, frames_meta["up"])

        frames: List[Image.Image] = []
        for i in range(frames_meta["num_frames"]):
            t = i / frames_meta["num_frames"] if frames_meta["num_frames"] else 0.0
            azimuth = frames_meta["start_azimuth_deg"] + frames_meta["orbit_degrees"] * t
            eye = _orbit_eye(
                center,
                frames_meta["distance"],
                azimuth,
                frames_meta["elevation_deg"],
            )
            _set_visualizer_camera(ctr, center, eye, frames_meta["up"], zoom_unit)
            vis.poll_events()
            vis.update_renderer()
            arr = np.asarray(vis.capture_screen_float_buffer(do_render=True))
            arr = np.clip(arr, 0.0, 1.0)
            frames.append(Image.fromarray((arr * 255.0).astype(np.uint8), mode="RGB"))
        return frames
    finally:
        vis.destroy_window()


def render_orbit_frames(
    geometry: Any,
    material: o3d.visualization.rendering.MaterialRecord,
    center: np.ndarray,
    *,
    width: int = 512,
    height: int = 512,
    distance: Optional[float] = None,
    extent: float = 1.0,
    distance_scale: float = 1.5,
    elevation_deg: float = 20.0,
    start_azimuth_deg: float = 0.0,
    orbit_degrees: float = 360.0,
    num_frames: int = 60,
    fov_deg: float = 60.0,
    bg_color: Sequence[float] | str = (0.0, 0.0, 0.0),
    show_gizmo: bool = False,
    gizmo_size: Optional[float] = None,
    point_size: float = 2.0,
    up: Sequence[float] = (0.0, 1.0, 0.0),
) -> Tuple[List[Image.Image], str]:
    """
    Render an orbit animation around ``center``.

    Returns (frames, backend) where backend is \"offscreen\" or \"visualizer\".
    """
    if distance is None:
        distance = max(extent * distance_scale, 1e-3)

    if gizmo_size is None:
        gizmo_size = max(extent * 0.25, distance * 0.1)

    frames_meta = {
        "width": int(width),
        "height": int(height),
        "distance": float(distance),
        "elevation_deg": float(elevation_deg),
        "start_azimuth_deg": float(start_azimuth_deg),
        "orbit_degrees": float(orbit_degrees),
        "num_frames": int(num_frames),
        "fov_deg": float(fov_deg),
        "bg_color": bg_color,
        "show_gizmo": bool(show_gizmo),
        "gizmo_size": float(gizmo_size),
        "point_size": float(point_size),
        "up": tuple(float(v) for v in up),
    }

    frames = _render_with_offscreen(geometry, material, center, frames_meta)
    if frames is not None:
        return frames, "offscreen"

    frames = _render_with_visualizer(geometry, center, frames_meta)
    return frames, "visualizer"


def estimate_num_frames(
    duration_sec: float,
    fps: float,
    speed_deg_per_sec: Optional[float],
    orbit_degrees: float,
) -> int:
    """Derive frame count from duration/fps or angular speed."""
    if speed_deg_per_sec is not None and speed_deg_per_sec > 0:
        duration_sec = abs(orbit_degrees) / speed_deg_per_sec
    duration_sec = max(float(duration_sec), 1e-3)
    fps = max(float(fps), 1e-3)
    return max(int(round(duration_sec * fps)), 1)
