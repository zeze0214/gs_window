# gs_window: 모니터를 창문으로

D455로 찍은 탁상 장면을 3DGS 맵으로 만들고(Phase B), Rubik Pi 3에서 머리 위치에 맞춰 off-axis로 렌더합니다(Phase C). 진행 기록은 `LOG.md`와 `renderer/LOG.md`, 결과 설명은 `out/2026-11-13_classroom/README.md`에 있습니다.

## 저장소에 있는 것과 없는 것

| 폴더 | 내용 | 저장소 |
|---|---|---|
| `phaseB/` | 맵을 만드는 Python 코드 (SfM, 정렬, 학습, 변형, 평가, 내보내기) | 포함 |
| `renderer/` | 렌더러 소스(C++17, OpenGL ES 3.0), 셰이더, `pack.py`, 교차 빌드 설정 | 포함 |
| `capture/` | 촬영 도구 (Phase A) | 포함 |
| `tools/` | 보드 시리얼 콘솔, 노션 업로드 스크립트 | 포함 |
| `out/<세션>/` | 설명 문서와 `scene_meta.json`, 평가 표만 포함. PLY는 제외 | 일부 |
| `data/`, `work/`, `cache/`, `.venv/` | 원본 bag, 중간 산출물, 로컬 도구 | 제외 |

맵 파일(`scene_*.ply`), 보드용 장면(`*.gsw`), 교차 빌드 docker 이미지는 용량이 커서 외장하드의 `gs_window/handoff_2026-11-16/`에 따로 둡니다.

## 다른 PC에서 쓰기

### 보드용 렌더러 빌드 (docker만 있으면 됨)

```bash
# 이미지: 외장하드의 gswin-cross.tar를 불러오거나, 인터넷이 되면 새로 만든다
docker load -i gswin-cross.tar            # 또는: docker build -t gswin-cross:22.04 renderer/cross

cd renderer
docker run --rm -u $(id -u):$(id -g) -v "$PWD":/src -w /src gswin-cross:22.04 bash -c \
  'cmake -S . -B build_arm64 -DCMAKE_TOOLCHAIN_FILE=/src/cross/toolchain-aarch64.cmake -DCMAKE_BUILD_TYPE=Release && cmake --build build_arm64 -j 8'
```

Windows PowerShell에서는 `-u $(id -u):$(id -g)`를 빼고 `-v "${PWD}:/src"`로 씁니다(Windows에서는 실행해 보지 않았습니다). 결과물은 `renderer/build_arm64/gs_window_renderer`입니다.

### 맵을 보드용 장면 파일로 바꾸기 (Python + numpy, plyfile, pyyaml)

```bash
python renderer/pack.py --ply scene_100k_sh0.ply --meta scene_meta.json \
    --profile renderer/device_profile.yaml --out scene_100k_sh0.gsw
```

### 보드에서 실행

보드의 `~/gs_window/renderer/`에 실행 파일, `shaders/`, `device_profile.yaml`, `*.gsw`를 둡니다. 보드에서는 `GSW_PLATFORM=egl`이 필요합니다(SDL 경로는 Adreno 드라이버에서 죽습니다). 화면 관리자(weston) 없이 HDMI에 직접 출력하므로 키보드 입력은 없고, Ctrl+C로 끝냅니다.

```bash
cd ~/gs_window/renderer
./run_demo.sh            # 정해진 눈 궤적을 반복 (10만 개, 작은 quad, 60 fps). Ctrl+C로 종료
./run_demo.sh udp        # 눈 위치를 네트워크(UDP 47800)로 받기
./run_demo.sh local      # 같은 보드의 얼굴 추적 프로그램에서 받기 (127.0.0.1:47800)
./run_demo.sh track      # 보드의 웹캠 + NPU 얼굴 추적(~/headtrack)과 렌더러를 한 번에 실행
./run_demo.sh ab         # 기본 quad와 작은 quad를 차례로 보여주기
./run_demo.sh fps        # 실제 화면 fps 측정
SCENE=300k QUAD=full ./run_demo.sh   # 장면과 quad 크기 바꾸기
```

`run_demo.sh`는 관람자 화면 서버도 같이 띄웁니다. 같은 네트워크의 노트북 브라우저에서 `http://<보드 주소>:8080/`을 열면 맵 위에 체험자의 눈 위치와 시야가 실시간으로 보입니다(빔 프로젝터용, `renderer/tools/audience/`). 보드의 `~/gs_window/audience/`에 `audience_server.py`, `audience.html`, `scene_meta.json`, `scene_*_sh0.bin`(`phaseB/export_web.py` 출력)이 있어야 합니다.

스크립트 원본은 `renderer/tools/run_demo.sh`입니다. 눈 위치 시험 송신은 `python3 send_eye_udp.py --host <보드 주소>`입니다.

눈 위치를 네트워크로 받는 방법과 나머지 옵션은 `renderer/README.md`에 있습니다.

### 얼굴 추적 연결 (`headtrack/`)

`headtrack/`는 팀원의 얼굴 추적 코드(원본 그대로)이고, `headtrack/eye_sender.py`만 연결용으로 추가한 파일입니다. 카메라 → 랜드마크 → 눈 위치 → 칼만 예측까지 `demo.py`와 같은 계산을 하고, 눈 위치(두 눈의 중점, 화면 좌표계, m)를 렌더러에 UDP로 보냅니다. 두 쪽의 화면 좌표계는 같습니다(원점 화면 중심, +x 오른쪽, +y 위, +z 관람자 쪽).

```bash
# 보드: ~/headtrack 에 headtrack/ 의 .py 와 모델, calib.json 을 두고
./run_demo.sh track                      # 추적 + 렌더러 (CAMERA=N 으로 웹캠 번호)
# 카메라 없이 연결만 시험 (정해진 경로를 움직이는 합성 얼굴)
python3 headtrack/eye_sender.py --synth --duration 10      # 렌더러는 --eye-source udp 로 실행
```

`calib.json`의 화면 크기는 맵의 `scene_meta.json`과 같아야 합니다(`setup_screen.py --size 531x299 --res 1280x720 --cam-above <mm>`). `eye_sender.py --scene-meta <파일>`이 다르면 경고합니다.

### PC 화면에서 렌더러 실행 (Linux)

`cmake`, C++17 컴파일러, `libsdl2-dev`, `libgles-dev`가 필요합니다. 빌드와 실행은 `renderer/README.md`를 따릅니다.

### 맵을 처음부터 다시 만들기

NVIDIA GPU가 있는 Linux가 필요합니다. Python 3.12 가상환경에 `requirements-phaseB.lock.txt`의 패키지를 설치합니다(torch 2.7.0+cu128, gsplat 1.5.3, pycolmap 4.2.1). gsplat은 처음 실행할 때 CUDA 12.8 컴파일러로 확장 모듈을 빌드합니다. `env.sh`의 경로는 원래 데스크탑 기준이므로 새 PC에 맞게 고쳐야 합니다. 실행 순서는 `out/2026-11-13_classroom/README.md`의 "다시 만들기"에 있습니다.

## 보드 접속 (원래 데스크탑 기준)

- 보드가 Wi-Fi 핫스팟 `gswin-board`를 엽니다(보드 주소 10.42.0.1). PC가 거기에 붙고 자기 SSH 공개키를 보드의 `~/.ssh/authorized_keys`에 등록하면 `ssh ubuntu@10.42.0.1`로 들어갑니다.
- 디버그 UART(CH343, 115200)는 `tools/board_serial.sh`로 읽습니다.
- 보드가 응급 모드로 켜지면 콘솔에서 `udevadm trigger --action=change /dev/sda2; systemctl default`를 실행합니다.
