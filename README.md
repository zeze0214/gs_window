# gs_window: 모니터를 창문으로

모니터를 "창문"처럼 보이게 하는 프로젝트입니다. 실제 책상 장면을 3D Gaussian Splatting(3DGS) 맵으로 만들어 두고, 보는 사람의 눈 위치를 얼굴 추적으로 구해, 그 눈에서 모니터 너머를 볼 때 보여야 할 장면을 실시간으로 그립니다. 머리를 움직이면 창밖 풍경처럼 장면이 따라 달라집니다.

얼굴 추적(NPU)과 렌더링(GPU)은 모두 Rubik Pi 3 보드 한 대에서 돕니다. KAIST 온디바이스AI개론(AIS405) 팀 프로젝트입니다.

## 데모

눈이 움직일 때 모니터에 그려지는 화면입니다(10만 Gaussian 맵, 눈 위치는 정해진 경로).

| 좌우로 움직일 때 | 위아래로 움직일 때 | 다가갔다 물러날 때 |
|---|---|---|
| ![좌우](docs/media/window_left_right.gif) | ![위아래](docs/media/window_up_down.gif) | ![앞뒤](docs/media/window_near_far.gif) |

원본 영상: [좌우](docs/media/scene_100k_lr_h264.mp4) · [위아래](docs/media/scene_100k_vertical_h264.mp4) · [앞뒤](docs/media/scene_100k_fb_h264.mp4)

**3DGS 맵** (30만 Gaussian, 웹 뷰어 화면)

![3DGS 맵](docs/media/map_viewer.jpg)

**관람자 화면**: 체험자 말고 다른 사람들이 빔 프로젝터로 보는 화면입니다. 맵 위에 체험자의 눈(주황), 모니터(노랑), 보이는 범위(파랑)가 실시간으로 그려지고, 오른쪽 아래에 체험자가 보는 화면이 같이 나옵니다.

![관람자 화면](docs/media/audience_view.jpg)

**얼굴 추적 연결 시험**: 정해진 경로를 움직이는 합성 얼굴을 넣었을 때, 정답 눈 위치에서 그린 화면(왼쪽)과 추적된 눈 위치에서 그린 화면(가운데), 둘의 차이를 4배 키운 것(오른쪽)입니다.

![정답 눈 위치와 추적된 눈 위치의 화면 비교](docs/media/headtrack_true_vs_tracked.jpg)

![정답 경로와 렌더러가 받은 눈 위치](docs/media/headtrack_eye_path.png)

## 전체 구성

```mermaid
flowchart LR
  subgraph PC["데스크탑 (한 번만)"]
    A[D455 촬영<br>capture/] --> B[3DGS 맵 만들기<br>phaseB/]
    B --> C[보드용 장면 파일<br>renderer/pack.py]
  end
  subgraph BOARD["Rubik Pi 3 (실시간)"]
    D[USB 웹캠] --> E[얼굴 랜드마크 · NPU<br>headtrack/tracker.py]
    E --> F[눈 3D 위치 + 칼만 예측<br>headtrack/geometry.py]
    F -- "UDP: 눈 위치" --> G[off-axis 3DGS 렌더러 · GPU<br>renderer/]
    G --> H[HDMI 모니터 = 창문]
    G -- "UDP: 프레임 정보" --> I[관람자 화면 서버<br>renderer/tools/audience/]
  end
  C --> G
  I -- "HTTP" --> J[노트북 브라우저 → 빔 프로젝터]
```

## 어떻게 동작하나

**1. 맵 만들기 (`capture/`, `phaseB/`)**
RealSense D455로 책상 장면을 찍고, 책상에 놓은 AprilTag 4장으로 좌표계와 실제 크기(m)를 맞춥니다. 그 위에서 3DGS를 학습한 뒤, 창문으로 볼 범위만 잘라내고 Gaussian 수를 30만 · 10만 · 5만 개로 줄인 맵을 만듭니다. 맵 좌표계는 태그 ID0 중심이 원점이고 +x 오른쪽, +y 관람자에서 멀어지는 쪽, +z 위입니다.

**2. 눈 위치 구하기 (`headtrack/`)**
웹캠 영상에서 얼굴 랜드마크 모델(MediaPipe face landmark, 보드에서는 LiteRT + QNN으로 NPU 실행)이 눈 위치를 찾습니다. 화면에 찍힌 두 눈 사이의 픽셀 거리로 눈까지의 거리를 계산하고, 고개를 돌렸을 때 생기는 오차는 머리 회전을 구해 보정합니다. 칼만 필터로 떨림을 줄이고, 화면에 그려질 시점(약 40 ms 뒤)의 위치를 예측해 보냅니다. `headtrack/eye_sender.py`가 이 결과를 렌더러로 보냅니다.

**3. 창문처럼 그리기 (`renderer/`)**
C++17과 OpenGL ES 3.0으로 만든 3DGS 렌더러입니다. 눈 위치를 꼭짓점으로 하고 모니터 네 모서리를 지나는 비대칭 시야(off-axis frustum)로 맵을 그립니다. 그래서 눈이 오른쪽으로 가면 창문 너머의 왼쪽이 더 보입니다. 보드에서는 화면 관리자 없이 HDMI로 직접 출력하며(EGL + GBM + KMS), 10만 Gaussian 맵을 1280×720에서 60 fps로 그립니다.

**4. 관람자 화면 (`renderer/tools/audience/`)**
보드에서 도는 작은 웹 서버가 렌더러의 눈 위치를 받아 브라우저에 전달합니다. 같은 네트워크의 노트북에서 `http://<보드 주소>:8080/`을 열면 위 그림의 화면이 나옵니다.

### 두 프로그램이 주고받는 것

- 화면 좌표계(얼굴 추적과 렌더러 공통): 원점 = 화면 중심, +x 오른쪽, +y 위, +z 화면에서 관람자 쪽.
- 눈 위치: UDP 포트 47800, 프레임마다 JSON 한 개. `{"t": 시각, "eye": [x, y, z], "valid": true}` (단위 m, 두 눈의 중점). 얼굴을 놓치면 `valid: false`를 보내고 렌더러는 마지막 화면을 유지합니다.

## 폴더

| 폴더 | 내용 |
|---|---|
| `capture/` | D455 촬영 도구, AprilTag 인쇄물 |
| `phaseB/` | 맵을 만드는 Python 코드: SfM(`sfm.py`), 좌표계 정렬(`align.py`), 학습(`train.py`), 잘라내기와 줄이기(`make_regions.py`, `variants.py`), 내보내기(`export.py`, `export_web.py`) |
| `renderer/` | 렌더러 소스(`src/`), 셰이더, 장면 파일 변환(`pack.py`), 보드용 교차 빌드 설정(`cross/`), 실행 스크립트와 관람자 화면(`tools/`) |
| `headtrack/` | 얼굴 추적 코드와 렌더러 연결 파일(`eye_sender.py`). 자세한 설치와 보정은 `headtrack/README.md` |
| `out/<세션>/` | 맵 설명 파일(`scene_meta.json`)과 웹 뷰어 페이지 |
| `docs/media/` | 이 문서의 그림과 영상 |
| `tools/` | 보드 시리얼 콘솔 등 보조 스크립트 |

맵 파일(`*.ply`), 보드용 장면 파일(`*.gsw`), 얼굴 모델(`*.tflite`, `*.task`), 교차 빌드 docker 이미지는 용량이 커서 저장소에 없습니다. 팀 외장하드의 `gs_window/handoff_2026-11-16/`에 있습니다.

## 실행

### 보드에서 데모

보드의 `~/gs_window/renderer/`에 실행 파일, `shaders/`, `device_profile.yaml`, `*.gsw`, `run_demo.sh`를 둡니다. 화면은 HDMI로 바로 나가고 Ctrl+C로 끝냅니다.

```bash
cd ~/gs_window/renderer
./run_demo.sh            # 정해진 눈 경로를 반복 (얼굴 추적 없이 화면만 확인)
./run_demo.sh track      # 웹캠 + NPU 얼굴 추적과 렌더러를 한 번에 실행 (CAMERA=N 으로 웹캠 번호)
./run_demo.sh udp        # 다른 기기가 보내는 눈 위치를 받기 (UDP 47800)
./run_demo.sh fps        # 화면 fps 측정
SCENE=300k QUAD=full ./run_demo.sh   # 맵 크기와 splat 크기 바꾸기
```

`run_demo.sh`는 관람자 화면 서버도 같이 띄우고 접속 주소를 출력합니다. 보드의 `~/gs_window/audience/`에 `renderer/tools/audience/`의 두 파일과 `scene_meta.json`, `scene_*_sh0.bin`(`phaseB/export_web.py` 출력)이 있어야 합니다.

`track` 모드는 보드의 `~/headtrack/`에 `headtrack/`의 `.py` 파일, 얼굴 모델, `calib.json`이 있어야 합니다. `calib.json`의 화면 크기는 실제 모니터와 맵의 `scene_meta.json`에 맞춰야 하고, 웹캠 초점거리 보정이 필요합니다(`headtrack/README.md` 6장).

### 카메라 없이 연결만 시험

```bash
# 터미널 1: 렌더러 (Linux PC)
./renderer/build/gs_window_renderer --scene scene_100k_sh0.gsw --shader-dir renderer/shaders \
    --profile renderer/device_profile.yaml --eye-source udp
# 터미널 2: 정해진 경로를 움직이는 합성 얼굴
python3 headtrack/eye_sender.py --synth --duration 20
```

### 보드용 렌더러 빌드 (docker)

```bash
docker load -i gswin-cross.tar            # 또는: docker build -t gswin-cross:22.04 renderer/cross
cd renderer
docker run --rm -u $(id -u):$(id -g) -v "$PWD":/src -w /src gswin-cross:22.04 bash -c \
  'cmake -S . -B build_arm64 -DCMAKE_TOOLCHAIN_FILE=/src/cross/toolchain-aarch64.cmake -DCMAKE_BUILD_TYPE=Release && cmake --build build_arm64 -j 8'
```

결과물은 `renderer/build_arm64/gs_window_renderer`입니다. Windows PowerShell에서는 `-u $(id -u):$(id -g)`를 빼고 `-v "${PWD}:/src"`로 씁니다(Windows에서는 실행해 보지 않았습니다).

### PC에서 렌더러 빌드 (Linux)

`cmake`, C++17 컴파일러, `libsdl2-dev`, `libgles-dev`가 필요합니다. 빌드와 옵션은 `renderer/README.md`를 따릅니다.

### 맵을 보드용 장면 파일로 바꾸기

```bash
python renderer/pack.py --ply scene_100k_sh0.ply --meta out/2026-11-13_classroom/scene_meta.json \
    --profile renderer/device_profile.yaml --out scene_100k_sh0.gsw
```

### 맵을 처음부터 다시 만들기

NVIDIA GPU가 있는 Linux가 필요합니다. Python 3.12 가상환경에 `requirements-phaseB.lock.txt`의 패키지를 설치합니다(torch 2.7.0+cu128, gsplat 1.5.3, pycolmap 4.2.1). `env.sh`의 경로는 원래 데스크탑 기준이므로 새 PC에 맞게 고쳐야 합니다.

## 보드 접속

- 보드가 Wi-Fi 핫스팟 `gswin-board`를 엽니다(보드 주소 10.42.0.1). PC가 거기에 붙고 자기 SSH 공개키를 보드의 `~/.ssh/authorized_keys`에 등록하면 `ssh ubuntu@10.42.0.1`로 들어갑니다.
- 디버그 UART(CH343, 115200)는 `tools/board_serial.sh`로 읽습니다.
- 보드가 응급 모드로 켜지면 콘솔에서 `udevadm trigger --action=change /dev/sda2; systemctl default`를 실행합니다.

## 현재 상태

- 맵, 렌더러, 관람자 화면은 보드에서 동작을 확인했습니다.
- 얼굴 추적과 렌더러의 연결은 합성 얼굴로만 확인했습니다. 실제 웹캠과 NPU 모델을 붙여 보드에서 같이 돌리는 시험은 남아 있습니다.
- 모니터의 크기와 위치는 임시 값입니다. 데모에 쓸 모니터가 정해지면 `scene_meta.json`과 `calib.json`을 실측값으로 바꿉니다.
