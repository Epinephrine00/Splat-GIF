# splat-gif

### * 바이브코딩된 프로젝트

Cursor / Grok 4.5 이용. 사내 주간 정기회의 보고용 발표자료 제작을 목적으로 개발됨.

아래는 모두 에이전트가 작성한 내용임.

Gaussian Splatting 결과물(`.ply` 등)을 불러와 **물체 주위를 orbit하며 촬영한 GIF**를 만드는 CLI 도구입니다.

입력 파일만 지정해도 기본값으로 바로 실행되고, gizmo 표시·모델 회전·거리·속도·해상도·팔레트 색상 등을 옵션으로 세밀하게 조절할 수 있습니다.

## 요구 사항

- Python 3.9+
- GPU/디스플레이 드라이버 (Open3D OffscreenRenderer 사용)
- Windows / macOS / Linux

## 설치

```bash
# 저장소 클론 후
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
# source venv/bin/activate

pip install -U pip
pip install -r requirements.txt
```

### (선택) 네이티브 Gaussian Splat 렌더링

안정판 Open3D(예: 0.19)에는 `gaussianSplat` 셰이더가 없을 수 있습니다. 그 경우 이 도구는 **SH DC 색상을 입힌 포인트클라우드**로 자동 폴백합니다.

진짜 3DGS 렌더링이 필요하면 Open3D 개발(devel) 휠을 설치하세요 (보통 Python 3.10+):

```bash
pip install -U -f https://www.open3d.org/docs/latest/getting_started.html --only-binary=:all: open3d
```

## 빠른 시작

```bash
# 가장 단순: 입력 파일만 지정
python -m splat_gif path/to/model.ply

# 결과물 기본 경로: output/<파일명>_orbit.gif
# output 폴더가 없으면 자동 생성됩니다.

# 폴더 일괄 처리: data/ 안 모든 .ply/.splat/.spz
# 결과는 output/data/<파일명>_orbit.gif
python -m splat_gif data/ --rotate-x 270 --transparent

# 하위 폴더까지 재귀 + webp
python -m splat_gif data/ -r --ext .webp
```

Windows에서 venv를 쓰는 경우:

```bash
.\venv\Scripts\python.exe -m splat_gif data\my_scene.ply
```

## 자주 쓰는 예시

```bash
# 해상도 / 색상 수 / 거리 / 속도 조절
python -m splat_gif scene.ply --resolution 720 720 --colors 128 --distance 3.5 --speed 90

# gizmo 표시 + 모델을 X축 90도 회전
python -m splat_gif scene.ply --gizmo --rotate-x 90

# 출력 경로 직접 지정, 배경색/고도각/프레임 수 지정
python -m splat_gif scene.ply -o output/demo.gif --bg-color "#1a1a1a" --elevation 30 --frames 90 --fps 24

# 배경색 (PowerShell에서는 # 앞에 따옴표 필수!)
python -m splat_gif scene.ply --bg-color "#202020"
python -m splat_gif scene.ply --bg-rgba 0.1 0.1 0.1 1
python -m splat_gif scene.ply --bg-rgba 32 32 32

# 투명 배경 (A=0). GIF는 1비트 투명만 지원 → 부드러운 알파는 webp 권장
python -m splat_gif scene.ply --transparent
python -m splat_gif scene.ply --bg-rgba 0 0 0 0 -o output/out.gif
python -m splat_gif scene.ply --transparent -o output/out.webp
```

## CLI 옵션

| 옵션 | 기본값 | 설명 |
| --- | --- | --- |
| `input` | (필수) | 입력 PLY/splat 경로 |
| `-o`, `--output` | `output/<name>_orbit.gif` | 출력 GIF 경로 |
| `--output-dir` | `output` | `--output` 미지정 시 저장 폴더 |
| `--distance` | 자동 (`extent * 1.5`) | 카메라–물체 거리 |
| `--distance-scale` | `1.5` | 거리 자동 계산 배율 |
| `--elevation` | `20` | 카메라 고도각(도) |
| `--azimuth` | `0` | 시작 방위각(도) |
| `--orbit-degrees` | `360` | 전체 궤도 회전량(도) |
| `--fov` | `60` | 시야각(도) |
| `--up X Y Z` | `0 1 0` | 카메라 up 벡터 |
| `--target-shift X Y Z` | `0 0 0` | look-at 타겟 월드 오프셋 (프레이밍 미세 조정) |
| `--fps` | `20` | GIF FPS |
| `--duration` | `3` | 전체 재생 시간(초) |
| `--speed` | 없음 | 회전 속도(도/초). 지정 시 duration 대체 |
| `--frames` | 자동 | 프레임 수 직접 지정 |
| `--rotate-x/y/z` | `0` | 모델 축별 회전(도) |
| `--gizmo` | off | 좌표축 gizmo 표시 |
| `--gizmo-size` | 자동 | gizmo 크기 |
| `--bg-color` | `#000000` | 배경 hex `#RRGGBB` / `#RRGGBBAA`. PowerShell은 따옴표 필요 |
| `--bg-rgba` | 없음 | 배경 `R G B [A]` (0~1 또는 0~255). `A=0`이면 투명 배경 |
| `--transparent` | off | 투명 배경 강제 |
| `--alpha-threshold` | `10` | GIF에서 투명으로 볼 알파 임계값 (0~255) |
| `--scale-modifier` | `1.0` | 가우시안 스케일 배율 |
| `--point-size` | `2` | `--force-point-cloud` 시 점 크기 |
| `--force-point-cloud` | off | 가우시안 대신 포인트클라우드 강제 |
| `--width` / `--height` | `512` / `512` | 해상도 |
| `--resolution W H` | 없음 | 해상도 일괄 지정 |
| `--colors` | `256` | GIF 팔레트 색상 수 (2–256) |
| `--loop` | `0` | GIF 루프 (0=무한) |
| `--no-optimize` | off | GIF optimize 끄기 |
| `-q`, `--quiet` | off | 로그 최소화 |

도움말:

```bash
python -m splat_gif -h
```

## 폴더 구조

```
splat-gif/
├── splat_gif/          # 패키지 코드
├── requirements.txt
├── README.md
├── .gitignore
├── data/               # (로컬) 입력 PLY 보관용 — git 무시
└── output/             # 실행 시 자동 생성, GIF 출력 — git 무시
```

`data/`와 `output/`은 `.gitignore`에 포함되어 저장소에 올라가지 않습니다.

## 동작 방식

1. 3DGS PLY를 `plyfile`로 로드하고 scale/opacity를 activate(`exp` / `sigmoid`)합니다.
2. **ModernGL + OpenGL 4.3**로 EWA 가우시안 스플랫을 렌더합니다 (깊이 정렬 + 알파 블렌딩).
3. 카메라를 orbit하며 프레임을 캡처한 뒤 Pillow로 GIF를 저장합니다. `output/`이 없으면 자동 생성합니다.

디버그용으로 포인트클라우드 렌더가 필요하면 `--force-point-cloud`를 사용하세요.

스플랫 크기감이 너무 얇으면 `--scale-modifier 1.5`처럼 배율을 올려보세요.

## 라이선스

개인/프로젝트 용도로 자유롭게 사용하세요.
