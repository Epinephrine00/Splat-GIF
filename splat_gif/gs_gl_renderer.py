"""OpenGL (ModernGL) 3D Gaussian Splatting orbit renderer."""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from splat_gif.gs_data import GaussianCloud, pack_gaussian_ssbo

_VERT_SHADER = """
#version 430

#define SH_C0 0.28209479177387814

layout(location = 0) in vec2 position;

layout (std430, binding=0) buffer gaussian_data {
    float g_data[];
};
layout (std430, binding=1) buffer gaussian_order {
    int gi[];
};

uniform mat4 view_matrix;
uniform mat4 projection_matrix;
uniform vec3 hfovxy_focal;
uniform int sh_dim;
uniform float scale_modifier;

out vec3 color;
out float alpha;
out vec3 conic;
out vec2 coordxy;

mat3 computeCov3D(vec3 scale, vec4 q)
{
    // Identical to limacv/GaussianSplattingViewer (proven OpenGL path).
    mat3 S = mat3(0.f);
    S[0][0] = scale.x;
    S[1][1] = scale.y;
    S[2][2] = scale.z;
    float r = q.x;
    float x = q.y;
    float y = q.z;
    float z = q.w;
    mat3 R = mat3(
        1.f - 2.f * (y * y + z * z), 2.f * (x * y - r * z), 2.f * (x * z + r * y),
        2.f * (x * y + r * z), 1.f - 2.f * (x * x + z * z), 2.f * (y * z - r * x),
        2.f * (x * z - r * y), 2.f * (y * z + r * x), 1.f - 2.f * (x * x + y * y)
    );
    mat3 M = S * R;
    return transpose(M) * M;
}

vec3 computeCov2D(vec4 mean_view, float focal_x, float focal_y, float tan_fovx, float tan_fovy, mat3 cov3D, mat4 viewmatrix)
{
    // Identical to limacv/GaussianSplattingViewer.
    vec4 t = mean_view;
    float limx = 1.3f * tan_fovx;
    float limy = 1.3f * tan_fovy;
    float txtz = t.x / t.z;
    float tytz = t.y / t.z;
    t.x = min(limx, max(-limx, txtz)) * t.z;
    t.y = min(limy, max(-limy, tytz)) * t.z;

    mat3 J = mat3(
        focal_x / t.z, 0.0f, -(focal_x * t.x) / (t.z * t.z),
        0.0f, focal_y / t.z, -(focal_y * t.y) / (t.z * t.z),
        0, 0, 0
    );
    mat3 W = transpose(mat3(viewmatrix));
    mat3 T = W * J;
    mat3 cov = transpose(T) * transpose(cov3D) * T;
    cov[0][0] += 0.3f;
    cov[1][1] += 0.3f;
    return vec3(cov[0][0], cov[0][1], cov[1][1]);
}

vec3 get_vec3(int offset)
{
    return vec3(g_data[offset], g_data[offset + 1], g_data[offset + 2]);
}
vec4 get_vec4(int offset)
{
    return vec4(g_data[offset], g_data[offset + 1], g_data[offset + 2], g_data[offset + 3]);
}

void main()
{
    int boxid = gi[gl_InstanceID];
    int total_dim = 3 + 4 + 3 + 1 + sh_dim;
    int start = boxid * total_dim;

    vec4 g_pos = vec4(get_vec3(start + 0), 1.f);
    vec4 g_pos_view = view_matrix * g_pos;

    // Camera looks down -Z in this convention; discard behind camera.
    if (g_pos_view.z > -0.01f) {
        gl_Position = vec4(-100.0, -100.0, -100.0, 1.0);
        return;
    }

    vec4 g_pos_screen = projection_matrix * g_pos_view;
    g_pos_screen.xyz = g_pos_screen.xyz / g_pos_screen.w;
    g_pos_screen.w = 1.f;
    if (any(greaterThan(abs(g_pos_screen.xyz), vec3(1.3)))) {
        gl_Position = vec4(-100.0, -100.0, -100.0, 1.0);
        return;
    }

    vec4 g_rot = get_vec4(start + 3);
    vec3 g_scale = get_vec3(start + 7);
    float g_opacity = g_data[start + 10];

    mat3 cov3d = computeCov3D(g_scale * scale_modifier, g_rot);
    vec2 wh = 2.0 * hfovxy_focal.xy * hfovxy_focal.z;
    vec3 cov2d = computeCov2D(
        g_pos_view,
        hfovxy_focal.z,
        hfovxy_focal.z,
        hfovxy_focal.x,
        hfovxy_focal.y,
        cov3d,
        view_matrix
    );

    float det = (cov2d.x * cov2d.z - cov2d.y * cov2d.y);
    if (det <= 0.0f) {
        gl_Position = vec4(-100.0, -100.0, -100.0, 1.0);
        return;
    }
    float det_inv = 1.f / det;
    conic = vec3(cov2d.z * det_inv, -cov2d.y * det_inv, cov2d.x * det_inv);

    vec2 quadwh_scr = vec2(3.f * sqrt(cov2d.x), 3.f * sqrt(cov2d.z));
    vec2 quadwh_ndc = quadwh_scr / wh * 2.0;
    g_pos_screen.xy = g_pos_screen.xy + position * quadwh_ndc;
    coordxy = position * quadwh_scr;
    gl_Position = g_pos_screen;

    alpha = g_opacity;
    color = SH_C0 * get_vec3(start + 11) + 0.5f;
}
"""

_FRAG_SHADER = """
#version 430

in vec3 color;
in float alpha;
in vec3 conic;
in vec2 coordxy;

out vec4 FragColor;

void main()
{
    float power = -0.5f * (
        conic.x * coordxy.x * coordxy.x +
        conic.z * coordxy.y * coordxy.y
    ) - conic.y * coordxy.x * coordxy.y;
    if (power > 0.f)
        discard;
    float opacity = min(0.99f, alpha * exp(power));
    if (opacity < 1.f / 255.f)
        discard;
    FragColor = vec4(color, opacity);
}
"""

_GIZMO_VERT = """
#version 330
in vec3 in_pos;
in vec3 in_color;
uniform mat4 mvp;
out vec3 v_color;
void main() {
    v_color = in_color;
    gl_Position = mvp * vec4(in_pos, 1.0);
}
"""

_GIZMO_FRAG = """
#version 330
in vec3 v_color;
out vec4 FragColor;
void main() {
    FragColor = vec4(v_color, 1.0);
}
"""


def _parse_bg(color: Sequence[float] | str) -> Tuple[float, float, float, float]:
    """Parse background as RGBA floats in 0..1."""
    if isinstance(color, str):
        text = color.strip().lstrip("#")
        if len(text) == 6:
            rgb = [int(text[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
            return float(rgb[0]), float(rgb[1]), float(rgb[2]), 1.0
        if len(text) == 8:
            rgba = [int(text[i : i + 2], 16) / 255.0 for i in (0, 2, 4, 6)]
            return float(rgba[0]), float(rgba[1]), float(rgba[2]), float(rgba[3])
        raise ValueError(f"Invalid hex color: {color} (use #RRGGBB or #RRGGBBAA)")

    vals = [float(c) for c in color]
    if len(vals) == 3:
        vals.append(1.0)
    if len(vals) != 4:
        raise ValueError("Background color must be RGB or RGBA")
    # Allow 0..255 channel inputs (common CLI habit).
    if any(v > 1.0 for v in vals):
        vals = [v / 255.0 for v in vals]
    vals = [float(np.clip(v, 0.0, 1.0)) for v in vals]
    return vals[0], vals[1], vals[2], vals[3]


def bg_wants_transparency(color: Sequence[float] | str) -> bool:
    return _parse_bg(color)[3] < 1.0 - 1e-6


def _orbit_eye(
    center: np.ndarray,
    distance: float,
    azimuth_deg: float,
    elevation_deg: float,
    up: Sequence[float] = (0.0, 1.0, 0.0),
) -> np.ndarray:
    """Place the camera on a sphere around ``center``, relative to ``up``."""
    up_n = np.asarray(up, dtype=np.float64)
    up_n = up_n / max(np.linalg.norm(up_n), 1e-12)

    # Build an orthonormal basis with `up` as the polar axis.
    helper = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(np.dot(up_n, helper)) > 0.9:
        helper = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    east = np.cross(up_n, helper)
    east = east / max(np.linalg.norm(east), 1e-12)
    north = np.cross(east, up_n)
    north = north / max(np.linalg.norm(north), 1e-12)

    # Keep away from exact poles so the look-at basis stays well-defined.
    el = float(np.clip(elevation_deg, -89.0, 89.0))
    az = np.deg2rad(azimuth_deg)
    elr = np.deg2rad(el)
    offset = (
        (distance * np.cos(elr) * np.sin(az)) * east
        + (distance * np.sin(elr)) * up_n
        + (distance * np.cos(elr) * np.cos(az)) * north
    )
    return center + offset


def _look_at(eye: np.ndarray, center: np.ndarray, up: np.ndarray) -> np.ndarray:
    """OpenGL view matrix: camera looks down -Z, Y up. Stable near elevation poles."""
    eye = np.asarray(eye, dtype=np.float64)
    center = np.asarray(center, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)
    up_n = up / max(np.linalg.norm(up), 1e-12)

    f = center - eye
    f = f / max(np.linalg.norm(f), 1e-12)

    s = np.cross(f, up_n)
    s_norm = np.linalg.norm(s)
    if s_norm < 1e-6:
        # Viewing nearly along up — pick a fallback axis.
        alt = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if abs(np.dot(f, alt)) > 0.9:
            alt = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        s = np.cross(f, alt)
        s_norm = np.linalg.norm(s)
    s = s / max(s_norm, 1e-12)
    u = np.cross(s, f)
    u = u / max(np.linalg.norm(u), 1e-12)

    m = np.eye(4, dtype=np.float64)
    m[0, :3] = s
    m[1, :3] = u
    m[2, :3] = -f
    m[0, 3] = -np.dot(s, eye)
    m[1, 3] = -np.dot(u, eye)
    m[2, 3] = np.dot(f, eye)
    return m.astype(np.float32)


def _perspective(fov_y_deg: float, aspect: float, znear: float, zfar: float) -> np.ndarray:
    f = 1.0 / np.tan(np.deg2rad(fov_y_deg) / 2.0)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (zfar + znear) / (znear - zfar)
    m[2, 3] = (2.0 * zfar * znear) / (znear - zfar)
    m[3, 2] = -1.0
    return m


class GaussianSplatGLRenderer:
    """Hidden-window ModernGL renderer for orbit GIF frames."""

    def __init__(self, width: int, height: int):
        import glfw
        import moderngl

        if not glfw.init():
            raise RuntimeError("glfw.init() failed")

        glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 4)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        # Forward compatible can break SSBO on some drivers; keep off.
        self._window = glfw.create_window(width, height, "splat-gif", None, None)
        if not self._window:
            glfw.terminate()
            raise RuntimeError("Failed to create OpenGL 4.3 window for Gaussian rendering")
        glfw.make_context_current(self._window)

        self.ctx = moderngl.create_context()
        self.width = width
        self.height = height
        self._glfw = glfw
        self._moderngl = moderngl

        self.prog = self.ctx.program(vertex_shader=_VERT_SHADER, fragment_shader=_FRAG_SHADER)
        # Quad corners in [-1,1]
        quad = np.array(
            [
                [-1.0, -1.0],
                [1.0, -1.0],
                [1.0, 1.0],
                [-1.0, -1.0],
                [1.0, 1.0],
                [-1.0, 1.0],
            ],
            dtype=np.float32,
        )
        self.quad_vbo = self.ctx.buffer(quad.tobytes())
        self.gau_buffer = None
        self.order_buffer = None
        self.vao = None
        self.n_gauss = 0
        self.sh_dim = 3
        self.means_world = None

        self.gizmo_prog = self.ctx.program(vertex_shader=_GIZMO_VERT, fragment_shader=_GIZMO_FRAG)
        self.gizmo_vao = None

        self.fbo = self.ctx.framebuffer(
            color_attachments=[self.ctx.texture((width, height), 4)],
            depth_attachment=self.ctx.depth_renderbuffer((width, height)),
        )

    def close(self) -> None:
        try:
            self.fbo.release()
        except Exception:
            pass
        try:
            self.ctx.release()
        except Exception:
            pass
        if self._window is not None:
            self._glfw.destroy_window(self._window)
            self._window = None
        self._glfw.terminate()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def upload_cloud(self, cloud: GaussianCloud) -> None:
        packed, sh_dim = pack_gaussian_ssbo(cloud)
        self.n_gauss = cloud.count
        self.sh_dim = sh_dim
        self.means_world = cloud.means.astype(np.float32).copy()

        if self.gau_buffer is not None:
            self.gau_buffer.release()
        if self.order_buffer is not None:
            self.order_buffer.release()

        self.gau_buffer = self.ctx.buffer(packed.astype(np.float32).tobytes())
        order = np.arange(self.n_gauss, dtype=np.int32)
        self.order_buffer = self.ctx.buffer(order.tobytes())
        self.gau_buffer.bind_to_storage_buffer(0)
        self.order_buffer.bind_to_storage_buffer(1)

        self.vao = self.ctx.vertex_array(
            self.prog,
            [(self.quad_vbo, "2f", "position")],
        )
        self.prog["sh_dim"].value = int(self.sh_dim)

    def _setup_gizmo(self, center: np.ndarray, size: float) -> None:
        c = center.astype(np.float32)
        s = float(size)
        # Line endpoints: origin->axes in RGB
        verts = np.array(
            [
                [*c, 1, 0, 0],
                [c[0] + s, c[1], c[2], 1, 0, 0],
                [*c, 0, 1, 0],
                [c[0], c[1] + s, c[2], 0, 1, 0],
                [*c, 0, 0, 1],
                [c[0], c[1], c[2] + s, 0, 0, 1],
            ],
            dtype=np.float32,
        )
        vbo = self.ctx.buffer(verts.tobytes())
        self.gizmo_vao = self.ctx.vertex_array(
            self.gizmo_prog,
            [(vbo, "3f 3f", "in_pos", "in_color")],
        )

    def render_view(
        self,
        eye: np.ndarray,
        center: np.ndarray,
        up: Sequence[float],
        fov_deg: float,
        bg_color: Sequence[float] | str,
        scale_modifier: float = 1.0,
        show_gizmo: bool = False,
        gizmo_size: Optional[float] = None,
    ) -> Image.Image:
        assert self.vao is not None and self.means_world is not None

        view = _look_at(eye, center, np.asarray(up, dtype=np.float64))
        aspect = self.width / max(self.height, 1)
        proj = _perspective(fov_deg, aspect, 0.01, 1000.0)

        # Back-to-front sort: OpenGL camera looks down -Z, so farther = smaller z.
        means_h = np.concatenate(
            [self.means_world, np.ones((self.n_gauss, 1), dtype=np.float32)],
            axis=1,
        )
        cam = (view @ means_h.T).T
        order = np.argsort(cam[:, 2]).astype(np.int32)
        self.order_buffer.write(order.tobytes())

        tan_fovx = np.tan(np.deg2rad(fov_deg) / 2.0) * aspect
        tan_fovy = np.tan(np.deg2rad(fov_deg) / 2.0)
        focal = self.height / (2.0 * tan_fovy)

        bg = _parse_bg(bg_color)
        transparent = bg[3] < 1.0 - 1e-6
        # Transparent background: clear to zero alpha. RGB of bg is ignored.
        if transparent:
            clear_rgba = (0.0, 0.0, 0.0, 0.0)
        else:
            clear_rgba = bg

        self.fbo.use()
        self.ctx.viewport = (0, 0, self.width, self.height)
        self.ctx.clear(*clear_rgba)
        self.ctx.enable(self._moderngl.BLEND)
        self.ctx.disable(self._moderngl.DEPTH_TEST)
        # Straight-alpha over; works for both opaque and transparent clears.
        self.ctx.blend_func = (
            self._moderngl.SRC_ALPHA,
            self._moderngl.ONE_MINUS_SRC_ALPHA,
        )

        self.gau_buffer.bind_to_storage_buffer(0)
        self.order_buffer.bind_to_storage_buffer(1)
        self.prog["view_matrix"].write(view.T.tobytes())
        self.prog["projection_matrix"].write(proj.T.tobytes())
        self.prog["hfovxy_focal"].value = (float(tan_fovx), float(tan_fovy), float(focal))
        self.prog["scale_modifier"].value = float(scale_modifier)

        self.vao.render(mode=self._moderngl.TRIANGLES, instances=self.n_gauss)

        if show_gizmo:
            size = gizmo_size if gizmo_size is not None else float(np.linalg.norm(eye - center) * 0.15)
            self._setup_gizmo(center, size)
            mvp = (proj @ view).astype(np.float32)
            self.ctx.disable(self._moderngl.BLEND)
            self.ctx.enable(self._moderngl.DEPTH_TEST)
            self.gizmo_prog["mvp"].write(mvp.T.tobytes())
            self.gizmo_vao.render(mode=self._moderngl.LINES)

        if transparent:
            data = self.fbo.read(components=4, alignment=1)
            arr = np.frombuffer(data, dtype=np.uint8).reshape(self.height, self.width, 4)
            arr = np.flipud(arr)
            return Image.fromarray(arr.copy(), mode="RGBA")

        data = self.fbo.read(components=3, alignment=1)
        arr = np.frombuffer(data, dtype=np.uint8).reshape(self.height, self.width, 3)
        arr = np.flipud(arr)
        return Image.fromarray(arr.copy(), mode="RGB")


def render_orbit_gaussian_frames(
    cloud: GaussianCloud,
    *,
    width: int = 512,
    height: int = 512,
    distance: Optional[float] = None,
    distance_scale: float = 1.5,
    elevation_deg: float = 20.0,
    start_azimuth_deg: float = 0.0,
    orbit_degrees: float = 360.0,
    num_frames: int = 60,
    fov_deg: float = 60.0,
    bg_color: Sequence[float] | str = "#000000",
    show_gizmo: bool = False,
    gizmo_size: Optional[float] = None,
    scale_modifier: float = 1.0,
    up: Sequence[float] = (0.0, 1.0, 0.0),
    target_shift: Sequence[float] = (0.0, 0.0, 0.0),
) -> List[Image.Image]:
    center = cloud.center + np.asarray(target_shift, dtype=np.float64)
    extent = cloud.extent
    if distance is None:
        distance = max(extent * distance_scale, 1e-3)

    frames: List[Image.Image] = []
    with GaussianSplatGLRenderer(width, height) as renderer:
        renderer.upload_cloud(cloud)
        for i in range(num_frames):
            t = i / num_frames if num_frames else 0.0
            azimuth = start_azimuth_deg + orbit_degrees * t
            eye = _orbit_eye(center, distance, azimuth, elevation_deg, up=up)
            frames.append(
                renderer.render_view(
                    eye=eye,
                    center=center,
                    up=up,
                    fov_deg=fov_deg,
                    bg_color=bg_color,
                    scale_modifier=scale_modifier,
                    show_gizmo=show_gizmo,
                    gizmo_size=gizmo_size,
                )
            )
    return frames
