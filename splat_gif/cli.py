"""Command-line interface for splat-gif."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

from splat_gif import __version__
from splat_gif.gif_writer import save_animation
from splat_gif.gs_data import apply_model_rotation, load_gaussian_ply
from splat_gif.gs_gl_renderer import render_orbit_gaussian_frames
from splat_gif.ply_loader import load_splat_geometry
from splat_gif.renderer import estimate_num_frames, render_orbit_frames


def _default_output_path(input_path: Path, output_dir: Path) -> Path:
    return output_dir / f"{input_path.stem}_orbit.gif"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="splat-gif",
        description=(
            "Gaussian Splatting PLY(또는 호환 splat) 파일을 로드해 "
            "물체 주위를 orbit하며 촬영한 GIF를 생성합니다."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "input",
        type=Path,
        help="입력 PLY / splat 파일 경로",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="출력 GIF 경로 (기본: output/<입력파일명>_orbit.gif)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output"),
        help="--output 미지정 시 GIF를 저장할 디렉터리",
    )

    # Camera / orbit
    cam = parser.add_argument_group("카메라 / 궤도")
    cam.add_argument(
        "--distance",
        type=float,
        default=None,
        help="카메라와 물체 중심 사이 거리 (미지정 시 extent * --distance-scale)",
    )
    cam.add_argument(
        "--distance-scale",
        type=float,
        default=1.5,
        help="--distance 미지정 시 bbox extent에 곱할 배율",
    )
    cam.add_argument(
        "--elevation",
        type=float,
        default=20.0,
        help="카메라 고도각 (도). 0이면 수평, 양수는 위에서 내려봄",
    )
    cam.add_argument(
        "--azimuth",
        type=float,
        default=0.0,
        help="시작 방위각 (도)",
    )
    cam.add_argument(
        "--orbit-degrees",
        type=float,
        default=360.0,
        help="전체 궤도 회전량 (도). 360이면 한 바퀴",
    )
    cam.add_argument(
        "--fov",
        type=float,
        default=60.0,
        help="수직 시야각 FOV (도)",
    )
    cam.add_argument(
        "--up",
        type=float,
        nargs=3,
        default=(0.0, 1.0, 0.0),
        metavar=("X", "Y", "Z"),
        help="카메라 up 벡터",
    )
    cam.add_argument(
        "--target-shift",
        type=float,
        nargs=3,
        default=(0.0, 0.0, 0.0),
        metavar=("X", "Y", "Z"),
        help="look-at 타겟을 월드 좌표로 이동 (프레이밍 미세 조정)",
    )

    # Animation timing
    anim = parser.add_argument_group("애니메이션")
    anim.add_argument(
        "--fps",
        type=float,
        default=20.0,
        help="GIF 프레임 레이트",
    )
    anim.add_argument(
        "--duration",
        type=float,
        default=3.0,
        help="전체 궤도 재생 시간(초). --speed가 있으면 무시됨",
    )
    anim.add_argument(
        "--speed",
        type=float,
        default=None,
        help="회전 속도 (도/초). 지정 시 duration = orbit-degrees / speed",
    )
    anim.add_argument(
        "--frames",
        type=int,
        default=None,
        help="프레임 수 직접 지정 (미지정 시 duration/fps 또는 speed로 계산)",
    )

    # Model transform
    model = parser.add_argument_group("모델 변환")
    model.add_argument(
        "--rotate-x",
        type=float,
        default=0.0,
        help="모델을 X축 기준으로 회전 (도)",
    )
    model.add_argument(
        "--rotate-y",
        type=float,
        default=0.0,
        help="모델을 Y축 기준으로 회전 (도)",
    )
    model.add_argument(
        "--rotate-z",
        type=float,
        default=0.0,
        help="모델을 Z축 기준으로 회전 (도)",
    )

    # Gizmo / look
    look = parser.add_argument_group("표시 / 외형")
    look.add_argument(
        "--gizmo",
        action="store_true",
        help="월드 축 gizmo(좌표축)를 표시",
    )
    look.add_argument(
        "--gizmo-size",
        type=float,
        default=None,
        help="gizmo 크기 (미지정 시 장면 크기에 맞춰 자동)",
    )
    look.add_argument(
        "--bg-color",
        type=str,
        default="#000000",
        help='배경색 hex "#RRGGBB" 또는 "#RRGGBBAA". PowerShell에서는 따옴표 필수',
    )
    look.add_argument(
        "--bg-rgba",
        nargs="+",
        default=None,
        metavar="C",
        help=(
            "배경 R G B [A]. 0~1 또는 0~255. "
            "A<1(또는 0~255에서 A<255)이면 투명 배경. 예: --bg-rgba 0 0 0 0"
        ),
    )
    look.add_argument(
        "--transparent",
        action="store_true",
        help="투명 배경 강제 (GIF는 1비트 투명, 부드러운 알파는 -o out.webp 권장)",
    )
    look.add_argument(
        "--alpha-threshold",
        type=int,
        default=10,
        help="GIF 투명 판정 임계값 (0~255). 이보다 낮은 알파 픽셀을 투명 처리",
    )
    look.add_argument(
        "--scale-modifier",
        type=float,
        default=1.0,
        help="가우시안 스케일 배율 (클수록 스플랫이 커짐)",
    )
    look.add_argument(
        "--point-size",
        type=float,
        default=2.0,
        help="--force-point-cloud 사용 시 점 크기",
    )
    look.add_argument(
        "--force-point-cloud",
        action="store_true",
        help="가우시안 렌더 대신 컬러 포인트클라우드로 렌더 (디버그용)",
    )

    # Output quality
    out = parser.add_argument_group("출력 GIF")
    out.add_argument(
        "--width",
        type=int,
        default=512,
        help="출력 가로 해상도(px)",
    )
    out.add_argument(
        "--height",
        type=int,
        default=512,
        help="출력 세로 해상도(px)",
    )
    out.add_argument(
        "--resolution",
        type=int,
        nargs=2,
        default=None,
        metavar=("W", "H"),
        help="--width/--height 대신 WxH를 한 번에 지정",
    )
    out.add_argument(
        "--colors",
        type=int,
        default=256,
        help="GIF 팔레트 색상 개수 (2~256)",
    )
    out.add_argument(
        "--loop",
        type=int,
        default=0,
        help="GIF 루프 횟수 (0=무한)",
    )
    out.add_argument(
        "--no-optimize",
        action="store_true",
        help="GIF optimize 비활성화",
    )

    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="진행 메시지 최소화",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    input_path = Path(args.input)
    if not input_path.is_file():
        parser.error(f"입력 파일을 찾을 수 없습니다: {input_path}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.output is None:
        output_path = _default_output_path(input_path, output_dir)
    else:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

    if args.resolution is not None:
        width, height = int(args.resolution[0]), int(args.resolution[1])
    else:
        width, height = int(args.width), int(args.height)
    if width < 1 or height < 1:
        parser.error("해상도는 1 이상이어야 합니다")

    colors = int(args.colors)
    if colors < 2 or colors > 256:
        parser.error("--colors 는 2~256 사이여야 합니다")

    if args.frames is not None:
        num_frames = max(int(args.frames), 1)
    else:
        num_frames = estimate_num_frames(
            duration_sec=args.duration,
            fps=args.fps,
            speed_deg_per_sec=args.speed,
            orbit_degrees=args.orbit_degrees,
        )

    if args.transparent:
        bg_color = [0.0, 0.0, 0.0, 0.0]
    elif args.bg_rgba is not None:
        try:
            bg_color = [float(v) for v in args.bg_rgba]
        except ValueError:
            parser.error(
                "--bg-rgba 는 숫자만 받습니다. 예: --bg-rgba 0 0 0 0  "
                'hex는 --bg-color "#00000000" 를 쓰세요 (PowerShell에선 따옴표 필요).'
            )
        if len(bg_color) not in (3, 4):
            parser.error("--bg-rgba 는 R G B 또는 R G B A (3~4개)여야 합니다")
    else:
        bg_color = args.bg_color

    # Infer transparency for logging / webp suggestion.
    from splat_gif.gs_gl_renderer import bg_wants_transparency

    wants_alpha = bool(args.transparent) or bg_wants_transparency(bg_color)

    if not args.quiet:
        backend_name = "pointcloud" if args.force_point_cloud else "gaussian-opengl"
        print(f"[splat-gif] 렌더 모드: {backend_name}")
        print(f"[splat-gif] 입력: {input_path}")
        print(f"[splat-gif] 출력: {output_path}")
        print(f"[splat-gif] 해상도: {width}x{height}, 프레임: {num_frames}, fps: {args.fps}, 색상: {colors}")

    if args.force_point_cloud:
        geometry, material, center, extent, mode = load_splat_geometry(
            input_path,
            rotate_xyz_deg=(args.rotate_x, args.rotate_y, args.rotate_z),
            force_point_cloud=True,
        )
        if not args.quiet:
            print(f"[splat-gif] 로드 완료 (mode={mode}, extent~={extent:.4f})")
        frames, backend = render_orbit_frames(
            geometry,
            material,
            center,
            width=width,
            height=height,
            distance=args.distance,
            extent=extent,
            distance_scale=args.distance_scale,
            elevation_deg=args.elevation,
            start_azimuth_deg=args.azimuth,
            orbit_degrees=args.orbit_degrees,
            num_frames=num_frames,
            fov_deg=args.fov,
            bg_color=bg_color,
            show_gizmo=args.gizmo,
            gizmo_size=args.gizmo_size,
            point_size=args.point_size,
            up=tuple(args.up),
        )
    else:
        cloud = load_gaussian_ply(input_path)
        cloud = apply_model_rotation(
            cloud, (args.rotate_x, args.rotate_y, args.rotate_z)
        )
        if not args.quiet:
            print(
                f"[splat-gif] 로드 완료 (gaussians={cloud.count}, extent~={cloud.extent:.4f})"
            )
        frames = render_orbit_gaussian_frames(
            cloud,
            width=width,
            height=height,
            distance=args.distance,
            distance_scale=args.distance_scale,
            elevation_deg=args.elevation,
            start_azimuth_deg=args.azimuth,
            orbit_degrees=args.orbit_degrees,
            num_frames=num_frames,
            fov_deg=args.fov,
            bg_color=bg_color,
            show_gizmo=args.gizmo,
            gizmo_size=args.gizmo_size,
            scale_modifier=args.scale_modifier,
            up=tuple(args.up),
            target_shift=tuple(args.target_shift),
        )
        backend = "gaussian-opengl"

    if not args.quiet:
        print(f"[splat-gif] 렌더 백엔드: {backend}")

    if wants_alpha and output_path.suffix.lower() == ".gif" and not args.quiet:
        print(
            "[splat-gif] 투명 배경: GIF는 완전 투명/불투명만 지원합니다. "
            "부드러운 알파가 필요하면 -o output/name.webp 를 사용하세요."
        )

    saved, fmt = save_animation(
        frames,
        output_path,
        fps=args.fps,
        colors=colors,
        loop=args.loop,
        optimize=not args.no_optimize,
        alpha_threshold=max(0, min(int(args.alpha_threshold), 255)),
    )

    if not args.quiet:
        print(f"[splat-gif] {fmt.upper()} 저장 완료: {saved.resolve()}")
    else:
        print(str(saved.resolve()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
