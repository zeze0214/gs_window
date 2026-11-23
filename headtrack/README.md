# headtrack — 머리 추적 off-axis 렌더링

웹캠으로 얼굴을 추적해 **눈의 3D 위치**를 구하고, 그 위치에 맞는 **off-axis frustum**으로 화면을 그려 모니터가 창문처럼 보이게 하는 코드입니다. 노트북에서는 CPU(MediaPipe)로, Rubik Pi 3에서는 NPU(LiteRT + QNN)로 얼굴을 추적합니다.

```
카메라 → 얼굴 랜드마크(tracker.py) → 눈 3D 위치 → 칼만 예측 → frustum(geometry.py) → 렌더링(demo.py)
```

---

## 1. 파일 목록

### zip에 들어 있는 것

| 파일 | 하는 일 | 노트북 | 보드 |
| --- | --- | :---: | :---: |
| `config.py` | 화면 · 카메라 · 눈 사이 거리 기본값, `calib.json` 읽기/쓰기 | ✓ | ✓ |
| `geometry.py` | 눈 3D 위치, 칼만 필터 · 예측, off-axis frustum | ✓ | ✓ |
| `tracker.py` | 얼굴 랜드마크 백엔드 (MediaPipe CPU / LiteRT NPU) | ✓ | ✓ |
| `demo.py` | 메인 루프: 캡처 → 추적 → 계산 → 렌더, 보정 · 측정 | ✓ | ✓ |
| `viz.py` | 화면 위 시각화: 눈 상자 · 눈 사이 선, 위 · 옆에서 본 frustum 지도와 눈 궤적, 지연 막대 | ✓ | ✓ |
| `netcam.py` | 노트북 ↔ 보드 프레임 전송 (TCP), 시계 맞추기로 한 방향 지연 측정 | ✓ | ✓ |
| `remote_view.py` | 노트북 웹캠을 보드로 보내고, 보드가 준 눈 위치로 화면 그리기 | ✓ | |
| `bench_model.py` | 카메라 없이 모델 추론 시간 측정 (CPU vs NPU) | | ✓ |
| `test_geometry.py` | 합성 데이터로 계산 검증 (카메라 불필요) | ✓ | ✓ |
| `setup_screen.py` | 새 컴퓨터 · 모니터 규격으로 `calib.json` 만들기 | ✓ | ✓ |
| `touch_view.py` | 보드 화면(HDMI 캡처 동글, 또는 `--stream` 으로 네트워크 수신)을 전체 화면으로 띄우고, 터치 · 드래그를 보드 렌더러로 보내 Rubik Pi 상자를 옮김 | ✓ | |
| `requirements-laptop.txt` | 노트북 파이썬 패키지 | ✓ | |
| `requirements-board.txt` | 보드 파이썬 패키지 | | ✓ |
| `docs/headtrack_code_structure.pptx` | 코드 구조 · 물체 옮기기 계획 발표 자료 | | |

### 직접 받아야 하는 것 (zip에 없음)

| 파일 | 어디서 | 받는 법 |
| --- | --- | --- |
| `face_landmarker.task` (약 3.6 MB) | 노트북 | 4-3 참고. 없으면 `demo.py`가 첫 실행 때 받으려고 시도 |
| `face_landmark_detector.tflite` | 보드 | 5-4 참고 (Qualcomm AI Hub, INT8) |

### 옮기지 않는 것

- **`calib.json`** — 화면 크기와 웹캠 보정값이 들어 있어 **컴퓨터 · 모니터 · 웹캠 조합마다 새로 만들어야** 합니다. 6장 참고.
- **직접 만든 변형 파일** (예: `demo_comcam.py`, `demo_board.py`) — 이 zip에 없으니 필요하면 원래 컴퓨터나 보드에서 따로 복사하세요.

---

## 2. 실행 구성 세 가지

| 구성 | 카메라 | 얼굴 추적 | 화면 | 용도 |
| --- | --- | --- | --- | --- |
| **A. 노트북 단독** | 노트북 웹캠 | 노트북 CPU | 노트북 | 개발, 효과 확인 |
| **B. 노트북 웹캠 → 보드** | 노트북 웹캠 | 보드 NPU (와이파이) | 노트북 | NPU 동작 확인. 와이파이 왕복 때문에 약 10 fps |
| **C. 보드 + USB 웹캠** | 보드의 USB 웹캠 | 보드 NPU | 보드 HDMI 모니터 | 최종 시연, 성능 측정 |

---

## 3. 디렉토리 구조

**모든 `.py` 파일은 한 폴더 안에 같이 있어야** 합니다. 파이썬은 실행한 파일과 같은 폴더에서 `viz.py`, `netcam.py` 같은 다른 파일을 찾기 때문에, 하위 폴더나 다른 위치에 두면 `ModuleNotFoundError: No module named 'viz'`가 납니다. 폴더 이름은 무엇이든 됩니다 (예: `headtrack`, `AI project`).

**노트북 (Windows)**

```
C:\Users\<사용자>\Documents\headtrack\      ← 또는 기존 "AI project" 폴더
├── demo.py  remote_view.py  viz.py  netcam.py
├── config.py  geometry.py  tracker.py
├── setup_screen.py  test_geometry.py  bench_model.py
├── requirements-laptop.txt
├── face_landmarker.task        ← 직접 받음 (4-3)
└── calib.json                  ← setup_screen.py · 보정이 만듦
```

**보드 (Rubik Pi 3, Ubuntu)**

```
~/headtrack/
├── demo.py  viz.py  netcam.py
├── config.py  geometry.py  tracker.py
├── setup_screen.py  test_geometry.py  bench_model.py
├── requirements-board.txt
├── face_landmark_detector.tflite  ← 직접 받음 (5-4)
└── calib.json                  ← 구성에 따라 만들거나 노트북에서 복사 (6장)

~/qai/                          ← 파이썬 가상환경 (이미 있으면 그대로 사용)
```

### 실행 파일별로 같은 폴더에 있어야 하는 파일

| 실행하는 파일 | 함께 있어야 하는 파일 |
| --- | --- |
| `demo.py` | `config.py` `geometry.py` `tracker.py` `viz.py` (`--listen`이면 `netcam.py`도) |
| `remote_view.py` | `demo.py` `config.py` `geometry.py` `tracker.py` `viz.py` `netcam.py` |
| `test_geometry.py` | `config.py` `geometry.py` |
| `setup_screen.py` | `config.py` |
| `bench_model.py` | 없음 |

헷갈리면 **`.py` 파일 전부를 한 폴더에** 두면 됩니다. 확인:

```powershell
dir *.py          # 노트북 (PowerShell)
```

```bash
ls ~/headtrack/*.py   # 보드
```

### 기존 폴더에 새 버전을 덮어쓸 때

새 zip을 다른 곳에 풀었다면 둘 중 하나를 하세요.

- **기존 폴더에 덮어쓰기:** zip 안의 `.py` 파일을 기존 폴더(예: `AI project`)에 복사합니다. 모델 파일과 `calib.json`이 그대로 남아 있어 가장 간단합니다.
- **새 폴더로 옮기기:** 기존 폴더의 `face_landmarker.task`와 `calib.json`을 새 폴더로 복사한 뒤 새 폴더에서 실행합니다.

노트북과 보드의 `netcam.py` · `demo.py` · `viz.py`는 **항상 같은 버전**이어야 합니다. 한쪽만 바꾸면 연결 직후 멈춥니다. 노트북에서 보드로 한 번에 보내기:

```powershell
scp *.py ubuntu@<보드IP>:~/headtrack/
```

직접 고친 파일(예: `demo_comcam.py`, `demo_board.py`)은 새 버전으로 덮어써지지 않으니, 새 `demo.py`를 쓰거나 바뀐 부분을 옮겨 고치세요 (9장 "no face" 항목 참고).

---

## 4. 노트북 설치 (Windows · PowerShell)

### 4-1. 폴더 만들고 zip 풀기

```powershell
cd $HOME\Documents
Expand-Archive headtrack.zip -DestinationPath .
cd headtrack
dir
```

### 4-2. 파이썬 확인 후 패키지 설치

MediaPipe는 **파이썬 3.9~3.12**에서 설치됩니다 (3.11에서 테스트함).

```powershell
python --version
python -m pip install -r requirements-laptop.txt
```

- `python`을 찾을 수 없다고 나오면 [python.org](https://www.python.org/downloads/)에서 3.11 또는 3.12를 설치하고, 설치 화면에서 **Add python.exe to PATH**를 체크하세요.
- 다른 프로젝트와 섞이지 않게 하려면 가상환경을 써도 됩니다:
  `python -m venv .venv` → 이후 `python` 대신 `.venv\Scripts\python.exe` 사용

### 4-3. 얼굴 모델 받기

파이썬이 학교 · 회사 네트워크에서 다운로드에 실패하는 경우가 있어 PowerShell로 받습니다.

```powershell
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task" -OutFile face_landmarker.task
dir face_landmarker.task
```

### 4-4. 화면 규격 설정 → 테스트 → 실행 → 보정

```powershell
python setup_screen.py --diag 15.6 --res 1920x1080     # 6장 참고, 내 화면 값으로
python test_geometry.py                                # 1~4번이 오류 없이 나오면 OK
python demo.py --windowed
```

`demo.py`가 뜨면 **화면에서 정확히 50 cm 떨어져 정면을 보고 `c` 키**를 누릅니다. 웹캠 초점거리가 `calib.json`에 저장됩니다. 이후에는 `--windowed` 없이 전체 화면으로 실행하세요 (전체 화면이어야 원근이 정확).

---

## 5. 보드 설치 (Rubik Pi 3 · Ubuntu)

### 5-1. 폴더 만들기 (보드에서)

```bash
mkdir -p ~/headtrack
```

### 5-2. 파일 복사 (노트북 PowerShell에서)

```powershell
cd $HOME\Documents\headtrack
scp *.py requirements-board.txt ubuntu@<보드IP>:~/headtrack/
```

보드 IP는 보드에서 `hostname -I`의 첫 번째 주소입니다.

### 5-3. 파이썬 환경

`~/qai` 가상환경이 이미 있으면 그대로 씁니다 (QNN이 동작하는 환경).

```bash
ls ~/qai/bin/python && echo "있음"
```

없으면 새로 만듭니다. Ubuntu 24.04는 시스템 파이썬에 바로 `pip install`이 막혀 있어 가상환경이 필요합니다.

```bash
sudo apt install -y python3-venv python3-pip v4l-utils
python3 -m venv ~/qai --system-site-packages
```

패키지 설치:

```bash
cd ~/headtrack
~/qai/bin/pip install -r requirements-board.txt
```

이후 모든 명령은 `~/qai/bin/python`으로 실행합니다. 매번 쓰기 번거로우면 `source ~/qai/bin/activate` 후 `python`만 써도 됩니다.

### 5-4. NPU용 얼굴 모델 받기

Qualcomm AI Hub의 MediaPipe-Face-Detection (QCS6490용 INT8) 묶음입니다. 보드에서 바로 받습니다.

```bash
cd ~/headtrack
wget -O mediapipe_face.zip "https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/mediapipe_face/releases/v0.66.0/mediapipe_face-tflite-w8a8.zip"
~/qai/bin/python -m zipfile -e mediapipe_face.zip mediapipe_face
find mediapipe_face -name "*.tflite"
```

목록에서 **landmark** 쪽 파일을 골라 이름을 바꿔 복사합니다.

```bash
cp mediapipe_face/<경로>/<landmark 파일>.tflite face_landmark_detector.tflite
```

### 5-5. NPU 동작 확인

```bash
~/qai/bin/python bench_model.py --model face_landmark_detector.tflite
```

정상이면 이런 값이 나옵니다 (지난번 실측):

```
입력 : [  1 192 192   3] uint8
출력 : landmarks  [  1 468   3]  (원소 1404개)
CPU 4스레드  중앙값 8.456 ms
NPU (QNN HTP) 중앙값 0.558 ms
NPU 속도 향상: 15.2배
```

`fastrpc ... ERROR`, `dummy call to rpcmem_init` 같은 줄은 NPU 드라이버 로그라 무시해도 됩니다.

---

## 6. 컴퓨터 규격에 맞추기 (`calib.json`)

### 6-1. 무엇이 들어 있나

| 값 | 의미 | 정하는 법 |
| --- | --- | --- |
| `screen.width_mm`, `height_mm` | **그림이 나오는 부분**의 가로 · 세로 (테두리 제외) | 자로 재거나 대각 인치로 계산 |
| `screen.res_x`, `res_y` | 화면 해상도 | Windows 설정 → 디스플레이 |
| `camera.offset_above_top_mm` | 화면 윗변에서 웹캠 렌즈까지 | 자로 잼 (노트북 내장 웹캠은 보통 5~10 mm) |
| `camera.offset_x_mm` | 화면 가로 중심에서 렌즈까지 (오른쪽 +) | 가운데면 0 |
| `camera.f_px` | 웹캠 초점거리 (픽셀) | **보정으로 자동 저장** (`c` 키 / `--calibrate`) |
| `viewer.ipd_mm` | 눈 사이 거리 | 기본 63. 안경 처방전의 PD 값을 알면 입력 |

`calib.json`이 없으면 `config.py`의 기본값(갤럭시북2 프로 360 15.6")을 씁니다. `config.py`는 고칠 필요 없이 `calib.json`으로 덮어씁니다.

### 6-2. 새 컴퓨터에서 만들기

```bash
python setup_screen.py --show                                    # 지금 값 보기
python setup_screen.py --diag 14 --res 1920x1200                 # 대각 인치 + 해상도
python setup_screen.py --size 309.6x174.2 --res 2880x1620        # 자로 잰 크기 (더 정확)
python setup_screen.py --diag 14 --res 1920x1200 --cam-above 6 --ipd 61
```

- 대각 인치는 테두리를 포함한 광고 수치라 실제 표시 영역과 몇 mm 다를 수 있습니다. 정확히 하려면 `--size`로 자로 잰 값을 넣으세요.
- 웹캠이 바뀌므로 기존 보정값은 지워집니다. **같은 웹캠으로 화면 값만 고칠 때는 `--keep-camera`**를 붙이세요.
- 실행 후 **반드시 다시 보정**: 50 cm에 앉아 `python demo.py`에서 `c` 키, 또는 `python demo.py --calibrate`.

### 6-3. 구성별로 어떤 `calib.json`이 필요한가

`calib.json`은 **"사진을 찍는 웹캠 + 그림이 나오는 화면"** 한 쌍의 값입니다.

| 구성 | 웹캠 | 화면 | 만드는 곳 |
| --- | --- | --- | --- |
| A. 노트북 단독 | 노트북 웹캠 | 노트북 화면 | 노트북에서 `setup_screen.py` + `c` 보정 |
| B. 노트북 웹캠 → 보드 | 노트북 웹캠 | 노트북 화면 | 노트북에서 만든 것을 **보드로 복사** (보드가 계산하므로) |
| C. 보드 + USB 웹캠 | USB 웹캠 | 보드 HDMI 모니터 | 보드에서 `setup_screen.py` + `--calibrate` |

B에서 복사하는 명령 (노트북 PowerShell):

```powershell
scp calib.json ubuntu@<보드IP>:~/headtrack/
```

---

## 7. 실행 명령 모음

### A. 노트북 단독

```powershell
python demo.py                    # 전체 화면
python demo.py --windowed         # 창 모드
python demo.py --frames 600       # 600프레임 후 측정 요약 출력하고 종료
```

### B. 노트북 웹캠 → 보드 NPU

보드 (먼저 실행, `연결 대기 중`이 뜨면 그대로 둠):

```bash
cd ~/headtrack
~/qai/bin/python demo.py --backend litert --model face_landmark_detector.tflite --listen 5000 --headless
```

노트북 (PowerShell 새 창):

```powershell
python remote_view.py --host <보드IP> --windowed
```

노트북과 보드는 같은 네트워크여야 합니다. 학교 와이파이가 기기 간 통신을 막으면 휴대폰 핫스팟에 둘 다 연결하세요. **노트북과 보드의 `netcam.py` · `demo.py`는 같은 버전이어야** 합니다 (주고받는 형식이 바뀌면 연결 직후 멈춤).

화면 위쪽에 지연이 구간별로 나옵니다.

```
laptop -> board  31.0 ms   board  10.7 ms   board -> laptop  10.3 ms   (clock sync +-2.1 ms)
[encode | up | board | down]  ← 색 막대, 전체 폭 = 100 ms
```

- **laptop → board:** 사진(JPEG)이 보드에 도착하기까지. 사진이 커서 보통 가장 깁니다
- **board:** 보드가 사진을 풀고 추적 · 계산하는 시간
- **board → laptop:** 결과(JSON, 수백 바이트)가 돌아오는 시간
- **clock sync ±:** 두 기기의 시계를 맞춘 오차. 한 방향 값은 이만큼 틀릴 수 있습니다 (왕복 합계는 정확)

두 기기의 시계는 서로 달라서, 연결할 때 작은 ping을 30번 주고받아 시계 차이를 구하고 10초마다 다시 맞춥니다. 종료하면 구간별 중앙값 · 95% 요약이 나옵니다.

### C. 보드 + USB 웹캠

```bash
cd ~/headtrack
v4l2-ctl --list-devices                         # 웹캠 이름 아래 첫 /dev/videoN 의 N
~/qai/bin/python setup_screen.py --diag 24 --res 1920x1080 --cam-above 10   # 모니터 값으로
~/qai/bin/python demo.py --backend litert --model face_landmark_detector.tflite --camera N --calibrate
~/qai/bin/python demo.py --backend litert --model face_landmark_detector.tflite --camera N --headless --frames 600
```

모니터에 화면을 띄우려면 `--headless`를 빼고 실행합니다. SSH로 접속해 실행할 때는 먼저 `export DISPLAY=:0`.

CPU와 NPU 비교는 `--backend litert-cpu`와 `--backend litert`를 같은 조건으로 한 번씩 돌려 요약을 비교합니다.

### 측정 요약 보는 법

종료하면 (`q`, `Ctrl+C`, 또는 `--frames` 도달) 이런 요약이 나옵니다.

```
=== 측정 요약 (litert-npu, 570 프레임) ===
  추적(랜드마크) : 평균 ... ms   중앙값 ...   95% ...
  CPU 기하 계산  : 평균 ... ms
  프레임 간격    : 중앙값 ... ms  →  ... fps   (50 ms 넘은 프레임 ...%)
  얼굴 검출 비율 : ...%
```

정상 확인 기준: 검출 비율 90% 이상, 50 cm에 앉았을 때 눈 위치 z ≈ 500, 오른쪽으로 움직이면 x 증가.

---

## 8. 옵션과 키

| `demo.py` 옵션 | 용도 |
| --- | --- |
| `--backend mediapipe / litert / litert-cpu` | 추적 백엔드 (노트북 CPU / 보드 NPU / 보드 CPU) |
| `--model <파일>` | litert 백엔드의 `.tflite` 경로 |
| `--camera N` | 웹캠 번호 |
| `--gst "<파이프라인>"` | CSI 카메라용 GStreamer 입력 |
| `--listen 5000` | 노트북 웹캠을 네트워크로 받기 (보드) |
| `--headless` | 창 없이 1초마다 숫자만 출력 |
| `--frames N` | N프레임 후 요약 출력하고 종료 |
| `--calibrate` | 창 없이 초점거리 보정 (`--calib-dist`, 기본 500 mm) |
| `--latency-ms 40` | 칼만 예측으로 보상할 지연 |
| `--json` | 프레임마다 눈 위치 · frustum을 JSON으로 출력 |
| `--windowed` | 창 모드 |

| 키 (창이 떠 있을 때) | 동작 |
| --- | --- |
| `q` | 종료 |
| `c` | 초점거리 보정 (50 cm에서 정면) |
| `k` | 칼만 필터 켜기 / 끄기 |
| `p` | 지연 예측 켜기 / 끄기 |
| `d` | 웹캠 패널 켜기 / 끄기 (눈 상자 · 눈 사이 선 · 거리) |
| `m` | frustum 지도 켜기 / 끄기 (위 · 옆에서 본 시야와 최근 2초 눈 궤적) |
| `f` | 전체 화면 켜기 / 끄기 |

---

## 9. 문제 해결

| 증상 | 원인 | 해결 |
| --- | --- | --- |
| `SSL: WRONG_VERSION_NUMBER` (모델 다운로드) | 네트워크가 파이썬 HTTPS를 가로챔 | 4-3처럼 PowerShell이나 브라우저로 받기 |
| `'py'` / `'python'`을 찾을 수 없음 | PATH 미등록 | 파이썬 재설치 시 PATH 체크. 스토어판은 `py` 없음 → `python` 사용 |
| `No matching distribution found for mediapipe` | 파이썬 버전 미지원 | 3.11 또는 3.12 사용 |
| `externally-managed-environment` (보드) | 시스템 파이썬 보호 | 5-3의 가상환경 사용 |
| `No module named 'cv2'` / `'ai_edge_litert'` | 가상환경에 미설치 | `~/qai/bin/pip install -r requirements-board.txt` |
| `module 'cv2' has no attribute 'CascadeClassifier'` | OpenCV 5 + 옛 `tracker.py` | 최신 `tracker.py` 사용, 또는 `pip install "opencv-python<5"` |
| `can't open file ... demo.py` | 다른 폴더에서 실행 | `cd ~/headtrack` 후 실행 |
| `웹캠을 열 수 없습니다` | 번호 틀림 · 권한 | `v4l2-ctl --list-devices`로 번호 확인, `sudo usermod -aG video $USER` 후 재로그인 |
| NPU 델리게이트 로드 실패 | `libQnnTFLiteDelegate.so` 경로 | `find / -name libQnnTFLiteDelegate.so 2>/dev/null` 결과를 `bench_model.py --delegate`에 지정 |
| fps가 15 근처 | 어두워서 웹캠 노출 증가 | 조명을 밝게 |
| 화면이 끊김 (B 구성) | 와이파이 왕복 | 정상. 시연은 C 구성 사용, `remote_view.py --quality 60`으로 완화 |
| 노트북이 `연결됨` 후 멈추거나 `KeyError` | 노트북과 보드의 `netcam.py` 버전이 다름 | 양쪽에 같은 파일 복사 |
| `No module named 'viz'` (또는 netcam, config 등) | 그 파일이 실행한 파일과 다른 폴더에 있음 | 3장처럼 모든 `.py`를 한 폴더에 |
| 웹캠 패널에 `no face`인데 화면은 잘 움직임 | 보드에서 옛 `demo` 파일(예: `demo_comcam.py`)을 실행 → 눈 상자 좌표를 안 보냄 | 보드에서 새 `demo.py` 실행. 옛 파일을 쓰려면 아래 참고 |
| 웹캠 패널에 `tracked ... board sends no eye boxes` | 위와 같음 (새 `remote_view.py`는 이렇게 알려 줌) | 위와 같음 |
| laptop → board 값이 음수 | 시계 맞추기 오차 범위 안 | `clock sync ±` 값보다 작으면 정상. 크면 와이파이가 불안정한 것 |
| 거리(z)가 이상함 | 보정 안 됨 / 웹캠 바뀜 | 50 cm에서 `c` 또는 `--calibrate` 다시 |
| 창이 안 뜸 (보드) | 화면 지정 안 됨 | `export DISPLAY=:0`, 데스크톱 이미지인지 확인 |
| 원근이 어색함 | 화면 크기 값이 실제와 다름 | `setup_screen.py --size`로 실측값 입력, 전체 화면으로 실행 |

### 직접 고친 `demo` 파일에 눈 상자 표시 추가하기

보드에서 `demo_comcam.py` 같은 옛 파일을 계속 쓰려면 두 군데만 고칩니다. 같은 폴더에 `viz.py`가 있어야 합니다.

1. 맨 위 `import` 줄들 아래에 추가

   ```python
   import viz
   ```

2. `cap.reply({...})` 안의 `"backend": backend.name` 뒤에 추가

   ```python
   "eyes": viz.eye_marks(lm) if lm is not None else None,
   ```

