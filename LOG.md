# LOG (Phase A: 노트북 D455 촬영)

## 2026-11-12

### 환경
- 노트북: LG gram 16Z90Q (i5-1240P), Windows 11 Home 10.0.26200
- USB: Intel USB 3.10 / 3.20 xHCI 컨트롤러, USB 3.0 루트 허브 2개
- 디스크 여유: C: 48.8 GB, **D: 829 GB** (프로젝트가 D:에 있음. 4.2 GB/분 기준으로 약 190분)
- 시스템 Python 없음(Store 별칭만 있음). uv 0.13.7로 Python 3.12.16을 사용자 영역에 설치했고, venv는 `gs_window/.venv`
- 패키지(`requirements.txt`): pyrealsense2 2.59.1.11053, opencv-python 5.0.0.93, numpy 2.5.4, pyyaml 6.0.3

### 확인한 사실 (공식 소스 / 실측)
- 최신 librealsense는 **v2.59.1**(2026-10-11)이다. pyrealsense2 휠은 cp310~cp314(win_amd64, manylinux)를 제공한다.
- 릴리스 노트상 D455 권장 펌웨어는 **5.17.3.10 이상**이다.
- Win11 22621/22631.3296 빌드에는 프레임 드롭 이슈가 알려져 있다. 이 노트북은 26200이라 해당하지 않는다.
- **녹화 포맷이 바뀌었다**: SDK 2.59의 recorder는 `.bag` 확장자를 거부한다("Output file must have .db3 extension"). 2.57~2.58부터 ROS2 rosbag2(`.db3`)로 녹화하고, 기본으로 무손실 압축한다(실측: 매끈한 합성 영상 27.6 MB → 0.34 MB, `recorder(path, dev, False)`는 비압축).
- **한글 경로 문제**: librealsense가 경로를 ANSI 코드페이지로 변환하기 때문에 `D:\26 Fall\온디바이스AI개론\...`에서 녹화하면 실패한다(경로가 깨짐).
- Windows에서 프레임 메타데이터(실제 노출과 gain)를 받으려면 레지스트리 키가 있어야 한다. 공식 스크립트 `realsense_metadata_win10.ps1`(관리자 권한, 장치를 연결한 상태에서 실행).

### 결정
- 녹화 파일 이름은 `data/<session>/takeNN.db3`로 한다(폴더 구조는 그대로, 확장자만 `.bag` 대신 `.db3`). 모든 스크립트가 `.bag`도 읽을 수 있다.
- 한글 경로 우회: librealsense에 파일을 넘길 때만 cwd를 해당 폴더로 옮기고 ASCII 파일 이름을 넘긴다(`common.rs_safe_path`). 녹화, 재생, cwd 복원 후 계속 쓰기까지 한글 경로에서 검증했다. 이미지 입출력은 `imencode`/`tofile`을 사용한다.
- AprilTag 검출은 OpenCV aruco `DICT_APRILTAG_36h11`을 쓴다(추가 의존성 없이 OS 독립).
- blur 점수: 회색조를 폭 640으로 줄인 뒤 Laplacian 분산을 구한다(도구 간 값 일치). "선명"의 기준은 절대 하한 60과 ±1초 이웃 p90의 0.6배를 모두 넘는 것이다.
- 노출 단위는 추측하지 않는다. `device_info.py --probe-exposure`로 실제 장치에서 측정한다(긴 노출 → fps 하락으로 단위를 계산). 측정 전에는 UVC 표준 100 µs를 임시로 쓰고 화면에 UNVERIFIED로 표시한다.
- 노출 고정: 기본 상한은 1/60초(k ≤ 2, 모션 블러 제한)이고, 부족한 밝기는 gain으로 보상한다.
- power line frequency와 emitter 값은 장치가 보고하는 값 설명(`get_option_value_description`)에서 "60", "Laser/On"을 찾아 설정한다.

### 작성한 것
- `capture/common.py`, `camera.py`: 공통 helper
- `capture/device_info.py`: A1 확인(D455, USB 3.x, 펌웨어, 메타데이터, 옵션 전체 덤프, 노출 단위 프로브, d455_calib.txt)
- `capture/preview.py`, `record.py`, `check_take.py`, `extract_frames.py`: A2 도구 4개(모두 `--help` 확인)
- `capture/make_tags.py` → `capture/tags_tag36h11_150mm.pdf`(벡터, 테두리 150.0mm, 100mm 눈금자)
- `capture/tools/make_synthetic_bag.py`: 카메라 없이 쓰는 가상 테이크(태그 4장 배치, 드롭과 블러 일부러 포함)
- `capture/templates/tag_layout.yaml`, `CHECKLIST.md`

### 카메라 없이 한 검증
- 가상 테이크(10초, 드롭 3개, 블러 8프레임) → `check_take.py`: 드롭 3개(2.0%), 노출과 gain 일정, sharp 95%, all-4 63프레임, PASS. 7초 걸림.
- `extract_frames.py`: 40장 선별(all-4 22장), color PNG와 16-bit aligned depth(742~1556 mm), selection.json 정상
- 같은 테스트를 한글 경로(`work/_selftest`)에서 반복해 정상 동작을 확인했다(테스트 폴더는 삭제).
- 태그 PDF를 200 dpi로 렌더링해 검증했다. 공식 AprilTag 라이브러리(pupil-apriltags, 별도 임시 venv)와 OpenCV가 4장 모두 같은 ID 0~3으로 인식했고, 한 변은 150.03 mm였다.

### SDK 설치 (사용자 승인 후)
- RealSense SDK 2.0 v2.59.1.11053을 설치했다(Inno Setup, UAC, 기본 옵션, exit 0).
- 설치 위치: `C:\Users\20190\OneDrive\문서\RealSense SDK 2.0\` (설치 프로그램 기본값이 '문서' 폴더이고, 이 PC는 '문서'가 OneDrive로 연결돼 있음). 703 MB이며 PATH에는 등록되지 않음.
- `tools\rs-enumerate-devices.exe --version` → 2.59.1.11053. `rs-convert`, `realsense-viewer`도 정상 실행된다.
- `device_info.py`가 레지스트리 InstallLocation으로 도구 경로를 찾도록 수정했다.
- 결정: 재설치하지 않고 OneDrive "이 장치에 항상 유지"(`attrib +P -U /S /D`)로 고정했다. 항목 891개가 모두 pinned이고 online-only인 파일은 0개다. 이제 오프라인 교실에서도 실행된다(클라우드 업로드는 계속됨).

## 2026-11-13

### 카메라 첫 연결 (13:22)
- Windows가 처음 연결된 D455를 인식해 드라이버를 설치했다(Depth/RGB/HID, PID 0B5C).
- `rs-enumerate-devices -s`: RealSense D455, S/N 133522250370, FW **5.12.7.150**
- `device_info.py --session 2026-11-13_rehearsal`: **USB 2.1 → 중단.** 다시 꽂아 달라고 요청했다(USB-C를 뒤집어 빠르게 꽂기, 다른 USB-A 포트, 케이블 확인).
- 펌웨어가 권장(5.17.3.10 이상)보다 오래됐다. 업데이트(`rs-fw-update`)는 USB 3 연결을 해결한 뒤 승인을 받고 진행한다.
- `data/2026-11-13_rehearsal/`에 d455_calib.txt와 device_info.json이 생성됐다(USB 2 상태 기록이라 다시 연결한 뒤 재생성한다).
- 정품 케이블 없이 다시 시도: USB-A 다른 포트(Port 3)는 USB 2.1. C to C 케이블은 처음에 인식 자체가 안 됐고, 양쪽을 뒤집은 뒤에는 Port 6에서 USB 2.1. 세 경우 모두 같은 루트 허브(ROOT_HUB30 4&20929f75)였다.
- 판단: 노트북 포트보다 케이블(비정품, USB 2 전용 가능성)이나 카메라 USB-C 단자 문제일 가능성이 높다. USB 3 장치로 케이블을 검증하거나 USB 3 C to A 케이블을 구해야 한다. **USB 3를 확보하기 전에는 리허설을 보류한다.**
- 13:3x 다시 연결: **USB 3.2**(Port 5, Hub #2 = SuperSpeed 허브). 어떤 케이블과 포트 조합인지 사용자에게 확인 요청함.
- `device_info.py` 재실행: 1280×720 color와 depth를 15fps로 동시에 스트리밍 성공. d455_calib.txt와 device_info.json을 다시 생성했다. 남은 문제는 color 프레임 메타데이터 없음(actual_exposure, gain_level, frame_counter) → 메타데이터 레지스트리 스크립트를 실행하려고 승인 요청함.
- USB 3.2가 잡힌 조합: **노트북 USB-C 포트 + Samsung T7 동봉 C to C 케이블**. CHECKLIST에 고정했다.
- 사용자 승인("과제에 필요하면 진행") 후 `realsense_metadata_win10.ps1 -op install`을 관리자 권한으로 실행했다(exit 0). 현재 장치 인스턴스(6&362d0d97, 이 포트)에 MI_00 KB0~3=5, MI_03 KB0=5가 등록된 것을 레지스트리에서 확인했다. 키는 포트별로 등록된다.

### 다시 연결한 뒤 노출 측정 → 사양 변경
- 첫 probe 결과 "옵션 단위 125 µs"가 나왔지만 오해였다. 실제로는 **노출이 1/2ⁿ초로 양자화**된다(Windows MF 백엔드가 노출을 log2 초 단위로 다루는 것으로 보임). 설정값 → 실제값: 50→39, 67→78, 120·133→156, 400→312, 1000→1250, 2000→2500(×100 µs). fps(1250 → 7.89, 2500 → 3.97)와 화면 밝기(경계에서 약 2배씩)로도 확인했다.
- 옵션 단위는 **100 µs**(실측 101.4)다. 사용 가능한 노출은 39/78/156/312/625/1250/2500이다.
- 이전 probe 코드는 단위를 {1, 10, 100, 1000} 중 가장 가까운 값으로 반올림해서 이 상황을 잘못 해석할 수 있었다. 수정 후 양자화 여부와 사용 가능한 노출 목록을 기록한다.
- AE를 켜면 color 메타데이터에 actual_exposure와 gain_level이 없다. AWB 결과도 읽을 수 없다(항상 4600으로 보고). 수동 모드에서는 메타데이터가 정상이다. `device_info`의 메타데이터 점검도 수동 모드(녹화 조건)에서 하도록 바꿨다.
- **결정(사양 변경)**: "노출 = 1/120 s의 정수배"는 이 환경에서 불가능하다. 1/60 s에 가장 가까운 **1/64 s(15.6 ms, −6.4 %)**를 쓴다. 이론상 남는 깜빡임은 조명 리플의 6.7 %다(LED 리플 10~20 %라면 밝기 변화 1 % 안팎). preview에 brightness ripple 미터를 넣어 현장에서 확인한다.
- **고정 방식 변경**: AE/AWB 값을 읽을 수 없으므로, AE/AWB 화면의 평균 밝기와 B/R을 측정한 뒤 수동 모드에서 gain(곱셈 갱신)과 WB(이분 탐색)를 맞춘다. 화면 없이 시험한 결과: 목표 luma 92.8 / B/R 1.000 → gain 44 / WB 4720 K에서 93.7 / 1.003, 7초. 메타데이터에 노출 156과 gain 44가 기록됨.
- `device_info.py --probe-exposure` 재실행 결과 **OK** (USB 3.2, 메타데이터 정상). data/2026-11-13_rehearsal/에 결과를 저장했다.

### 펌웨어와 태그
- 결정(사용자): **펌웨어 업데이트는 하지 않는다.** 5.12.7.150에서 지금까지 테스트한 기능이 모두 정상이다.
- 사용자가 인쇄한 태그는 제 PDF가 아니라 다른 생성기의 PDF다(라벨 "AprilTag tag36h11 ID n … page n/4"). D455로 확인한 결과 ID 0~3이 모두 정상 검출됐다. 라벨을 아래로 했을 때 OpenCV corner0이 **오른쪽 아래**에 오고, 4장 모두 같다. 즉 OpenCV 표준 방향(제 PDF는 corner0이 왼쪽 위)과 180° 다르다.
- 결정: 이 인쇄본을 그대로 쓴다. 규약(corner0 = 앞-오른쪽 (+x, −y), 시계 방향)을 tag_layout.yaml 템플릿에 기록했다. 두 생성기의 태그를 섞지 않도록 CHECKLIST에 적었다.

### A3 리허설 1차 (14:1x)
- preview 고정을 2회 실행했다. 1회차에서 1/128 s로 자동 전환할 때 gain이 0에서 출발해 곱셈 갱신이 0에 머무는 버그를 발견했다 → gain을 항상 기본값 64에서 출발하도록 수정.
- take01(26.5 s, 393프레임, 1.82 GB ≈ 4.1 GB/분, 실제 영상에서는 압축 효과가 거의 없음) → check_take: 드롭 0, 노출(156)과 gain(0) 일정, sharp 92 %, **태그 0 → FAIL**. 프레임을 확인해 보니 태그가 화면에 없었다(피규어와 보드만 찍힘). 도구 문제는 아니다.
- 영상이 **어둡고 자홍색**이었다(평균 RGB 48/14/35). 원인: (1) 밝은 모니터 때문에 AE가 화면을 어둡게 잡았고(luma 약 41), 고정 로직이 그 밝기를 그대로 따라감 (2) 이 센서는 신호가 낮을수록 G/R이 떨어진다(gain 0 → 0.69, 64 → 0.91, 128 → 0.96. black level 영향).
- 수정: 목표 luma = max(AE luma, `--min-luma` 100). 클리핑 1 % 초과면 gain을 줄인다. **gain과 클리핑을 먼저 정한 뒤 WB를 맞춘다**(WB를 먼저 맞추면 gain을 바꿀 때 B/R이 0.90 → 0.78로 틀어짐). 화면 없이 2회 시험: B/R 오차 ≤ 0.001, luma 약 90(클리핑 제한), 7~8초.
- take01은 태그 없는 리허설 데이터다. 원본 규칙에 따라 삭제하지 않고 그대로 둔다.

### A3 리허설 2차 (14:22) — 전 과정 동작 확인
- preview 고정 1회 성공: 1/64 s, gain 42, WB 4520 K → luma 100.7(목표 100), B/R 0.861(목표 0.858), 클리핑 0 %. 색감이 정상으로 돌아왔다.
- take02: 23.2 s, 339프레임, 1.57 GB(≈ 4.1 GB/분).
- check_take: 스트림, 드롭 0/0, 노출 156과 gain 42 일정, sharp 91 %, ID0 321/339프레임 검출, 태그 한 변 중앙값 229 px → 모두 PASS. ID1~3과 all-4는 태그 1장 리허설이라 FAIL이 정상이다. 분석 8.5 s.
- extract_frames: 150장 선별, 36 s. color PNG, 정렬된 16-bit depth, selection.json 정상(color fx 631.9, depth_scale 0.001).
- 정렬된 depth: 무효(0) 73 %, 65535 0.06 %(rs.align 잡음 → selection.json에 무효로 명시), 유효 픽셀 대부분 0.5~0.8 m. 무효의 주원인은 검은 데스크매트(IR 흡수, 무늬 없음)와 근거리(중앙값 약 53 cm, D455 최소 거리 근처)다. 현장에서는 무늬 천을 깔고 50~80 cm를 유지할 것.
- **결론: A3 리허설 통과. 녹화 → 검증 → 추출이 끝까지 동작한다.**
- brightness ripple 측정(카메라 고정, 75프레임, 이 방 조명): 1/64 s → std 0.22 %, 프레임 간 0.13 %, peak-to-peak 1.15 %. 1/128 s는 0.21 %, 1/32 s는 0.22 %. 세 노출 모두 같은 수준이라 센서 노이즈 수준이고 **깜빡임은 사실상 없다**. 교실 조명은 현장에서 preview로 다시 확인한다(기준: std 1 %).

### 현장 세팅 (2026-11-13_classroom)
- device_info --probe-exposure OK(USB 3.2, 메타데이터 정상, 양자화는 리허설과 동일). d455_calib.txt 저장, tag_layout.yaml 템플릿 복사.
- 제약: 카메라 케이블이 짧아 촬영 중에는 충전할 수 없다(배터리로 진행). 카메라를 손에 들면 화면을 볼 수 없다.
- 대응: record.py에 **소리 피드백**을 추가했다. 녹화 중 태그 4장이 보이면 짧은 삑(초당 최대 3회), 4장 동시 프레임이 `--all4-goal`(20)에 도달하면 긴 삐 한 번. 화면에는 4장이 보일 때 굵은 초록 테두리. 화면용 태그 검출을 원본 해상도로 변경(실측 13 ms/프레임, 0.5배는 8 ms).
- 장면: 시연용 데스크 매트 800 × 400 mm, 책상 약 1.2~1.4 × 0.7 m. 배치 A(700 × 500 + 받침) / B(가로 990 × 500, 태그를 매트 좌우 바깥에)를 제안하고 실측값을 기다리는 중.
- 줄자가 없어 철자만 사용한다. 태그 간 거리는 실측하지 않고 Phase B에서 복원 결과로 계산한다(tag_layout.yaml에 명시).
- 매트는 옮길 수 없다. 배치 사진 1차 확인: ID 위치가 규약과 다름(왼쪽 뒤 ID 0, 오른쪽 앞 ID 3), 오른쪽 뒤 태그가 노트북 거치대에 가림 → 수정 요청.
- **태그 변경**: 사용자가 배치를 쉽게 하려고 한 변 **72.5 mm**(보고값)로 다시 인쇄했다. 영향: 스케일이 태그 한 변 실측에만 의존하므로 0.5 mm 오차가 0.7 %다. 1 m 거리에서 태그가 약 45 px로 찍혀 check_take의 tag_size 경고(50 px)가 뜰 수 있다. 배치 후 카메라로 ID·방향을 다시 확인할 것.
- 태그 실측(철자): 4장 모두 한 변 **73 mm**, 같은 PDF를 축소 인쇄한 것(방향 규약 동일). 배치: **매트 위 네 모서리, 검은 테두리 바깥 모서리를 매트 모서리에 맞춤** → 공칭 중심 간격 727 × 327 mm(매트 800 × 400 공칭 기준, 미실측).
- `capture/check_layout.py` 추가: 4장이 같이 보이는 프레임에서 태그별 평면 PnP로 ID 배치(좌표계 방향), 태그 회전, 중심 간 거리·대각선, 동일 평면 여부를 추정한다. 라이브(소리 안내)와 `--from-recording` 지원. 가상 테이크로 검증: 참값 700/500/860.2 mm에 대해 702/502/863~864 mm, 표준 방향 태그는 180° 회전으로 정확히 FAIL 처리.

- 배치 사진 3장 저장(layout_photo_top/front/oblique.jpg). 실제 배치는 태그가 매트 네 모서리 근처에 놓인 형태다(일부는 매트 바깥 책상 위).
- **check_layout (실물 73 mm 태그, 45프레임, 0.67 m): PASS.** ID 배치 정상(오른손 좌표계), 태그 회전 +0.5/+0.6/−1.8/−0.9°, 동일 평면 오차 1.1 mm, 태그 한 변 65 px. 거리 추정: d01 726, d12 329, d23 746, d30 334, d02 817, d13 797 mm(IQR 3~6). 뒷줄이 앞줄보다 약 20 mm 넓은 사다리꼴이다(허용, yaml에 기록). 매트 공칭 800 mm와는 맞지 않는데, 매트 치수는 실측하지 않았다 → Phase B에서 depth로 스케일을 교차 검증할 것.

- 제약: 한 손에 카메라, 한 손에 노트북을 들어서 키를 누를 수 없다 → **손 안 쓰는 모드** 추가. `preview.py --auto-lock N`(N초 뒤 자동 고정, lock_snapshot.jpg 저장 후 종료), `record.py --auto-start N --duration M`(자동 시작·정지 후 종료). 소리: 카운트다운 틱, 시작/완료 긴 소리. 리허설 세션에서 5초 시험 녹화(take03, 67프레임, 드롭 0)로 자동 시작·정지 확인.

- **노출 자동 고정(15:27) 성공**: 1/64 s, gain 58, WB 3120 K → luma 94(목표 100), B/R 1.282(목표 1.272), 클리핑 0.3 %. lock_snapshot.jpg 확인: 흰 태그 종이가 날아가지 않았고 색이 자연스럽다.
- 사용자가 고정 전에 장면을 다시 꾸몄다(키보드를 매트 뒤로, 지갑 제거, 목도리를 앞-오른쪽으로). 태그 종이도 다시 놓은 것으로 보인다 → 스냅샷에서 ID 0~3 위치와 방향이 정상임을 다시 확인. 거리 추정값(726/746 등)은 이전 배치 기준이므로 **첫 테이크로 `check_layout.py --from-recording`을 돌려 갱신할 것.**

### 현장 촬영 take01 (15:30, 손 안 쓰는 모드) — PASS
- 80.1 s, 1191프레임, 5.50 GB. check_take: 드롭 0/0, 노출 156·gain 58 일정, sharp 98 %(중앙값 925), 태그 ID0 412 / ID1 255 / ID2 454 / ID3 1019프레임, all-4 45프레임, 태그 한 변 중앙값 80 px → **PASS**.
- 프레임을 훑어본 결과: 낮은 높이·중간·높은 높이, 좌우 측면이 모두 들어 있다. ID1(앞-오른쪽)이 보이는 프레임이 가장 적다 → take02는 오른쪽 앞을 더 넣을 것.
- depth: 유효 픽셀 중앙값 35 %(9~61 %), 거리 중앙값 0.59 m. 검은 매트 탓에 바닥은 대부분 무효다.
- take01로 태그 배치 재추정(take01_layout.json): d01 734, d12 325, d23 738, d30 335, d02 807, d13 807 mm(IQR 1~2), 회전 3° 이내, 동일 평면 0.5 mm. 대각선이 같아 직사각형에 가깝다. tag_layout.yaml 갱신(scene_objects는 영상에서 읽은 대략값).

### 현장 촬영 take02 (15:3x) — PASS
- 80.0 s, 1191프레임, 5.50 GB. 드롭 0/0, 노출 156·gain 58 일정, sharp 94 %(중앙값 791), 태그 ID0 378 / ID1 477 / ID2 560 / ID3 737, all-4 113프레임, 한 변 79 px → **PASS**. 오른쪽 앞 커버리지가 take01보다 좋아졌다.
- 태그 배치 재추정(take02_layout.json): d01 734, d12 321, d23 735, d30 332, d02 803, d13 805 mm → take01과 4 mm 이내로 일치한다(테이크 사이에 장면이 움직이지 않았고, 추정 반복성은 약 ±4 mm).
- **완료 조건 충족: PASS 테이크 2개.** 주의: layout_photo_*.jpg 3장은 장면을 다시 꾸미기 전(키보드가 앞에 있던 배치) 사진이다. 최종 장면 사진을 다시 요청함.

### take03 (15:4x) — 사용 안 함
- 촬영 중 떨어뜨려서 44.6 s(656프레임, 3.04 GB)에서 끊겼다. check_take 자체는 PASS(경고: 길이 43.8 s)지만 **Phase B에서 쓰지 말 것.**
- take03 시작 시점의 태그 배치가 take01·02와 다르다: d01 718(이전 734), d12 310(321~325), d13 785(805), ID0 회전 −6.5°. 앞줄 태그가 take02 이후 움직인 것으로 보인다. 따라서 **take03 이후 테이크는 take01·02와 장면이 다를 수 있으니 합치지 말고 테이크별로 따로 복원할 것.**
- 원본 규칙에 따라 take03 파일은 삭제하지 않는다.
- 사용자 요청: 다시 촬영(take04), 데모 비디오용 영상. → `capture/export_video.py` 추가(테이크를 mp4로 내보냄: color / overlay / depth 나란히). 녹화가 끝난 뒤 실행한다(녹화 중 부하를 주지 않기 위해).

### take04 (15:4x) — PASS, 단 배치가 take01·02와 다름
- 80.0 s, 1191프레임, 5.50 GB. 드롭 0/0, 노출·gain 일정, sharp 96 %, all-4 84프레임(모두 처음 6초), 한 변 84 px → **PASS**.
- 태그 배치(take04_layout.json): d01 724, d12 309, d23 731, d30 334, d02 805, d13 786 → take01·02(734/321~325/735~738/…/805~807)와 다르다. **앞-오른쪽 태그(ID 1)가 take02 이후 1~2 cm 움직였다.** take02는 테이크 안에서 초반·후반 배치가 동일(안정). tag_layout.yaml에 배치 A(take01·02) / B(take04)로 구분해 기록.
- 떨어뜨린 뒤 depth 점검: 태그 중심에서 (정렬 depth) / (PnP 거리, 한 변 73 mm) = take02 0.973, take04 0.976 → **떨어뜨리기 전후 차이 없음(depth 보정 이상 없음).**
- 다만 이 비율이 1이 아니다: depth와 태그 기준 스케일이 약 2.5 % 어긋난다. 현장에서는 원인을 가리지 못했다(줄자 없음). 밝은 종이에서 검은 사각형이 조금 작게 검출되는 편향, depth 오차, 철자 읽기 오차가 후보다. Phase B에서 크기를 아는 물체(상자 실측, 키보드 폭 430.2 mm)로 최종 스케일을 검증할 것.
- 데모 비디오용: take01을 `export_video.py`로 color / overlay / depth mp4로 내보내는 중(work/2026-11-13_classroom/take01/).

- 스케일 기준 실측(철자): Rubik Pi 상자 가로 120 × 높이 92 × 두께 30 mm → tag_layout.yaml `scale_references_mm`에 기록.

- 데모용 mp4 3종 완료(work/2026-11-13_classroom/take01/): color 57 MB, overlay 64 MB, depth 나란히 449 MB(2560×720). 모두 1191프레임·15 fps, 중간 프레임 디코딩 확인. depth 영상을 보면 카메라가 가까운 구간(약 50 cm 이내)에서는 매트뿐 아니라 **물체 위 depth도 대부분 무효**다 → Phase B에서 depth는 보조로만 쓸 것(주 입력은 color).

- 최종 장면 배치 사진 3장 저장(layout_photo_top/front/oblique.jpg, 15:52 촬영 = take04 이후 상태). 이전 배치 사진은 `*_old_arrangement.jpg`로 이름만 바꿔 보존.
- 장면에 얼굴 사진과 이름이 있는 카드(학생증으로 보임)가 놓여 있어 테이크와 데모 mp4에 찍혔다 → 외부 공개 시 주의하라고 사용자에게 알림.

### Phase A 완료 (2026-11-13)
- 완료 조건: PASS 테이크 3개(take01, take02, take04), 세션 폴더에 .db3 / 사이드카 json / _check.json / d455_calib.txt / capture_settings.json / tag_layout.yaml(채움) / 배치 사진 모두 있음.
- Phase B로 넘기는 주의점: (1) 녹화는 .db3(pyrealsense2 ≥ 2.58) (2) 태그는 73 mm, 줄자 실측 없음 → 배치는 복원에서 계산, 스케일은 상자(120×92×30 mm)·키보드(430.2 mm)로 검증, depth와 약 2.5 % 차이 미해결 (3) take01·02 = 배치 A, take04 = 배치 B, take03 사용 금지 (4) 노출 1/64 s(1/120 s 정수배 불가) (5) depth는 보조용(검은 매트, 근거리) (6) 태그 방향 규약: OpenCV corner0 = 앞-오른쪽.

### 남은 일
- [x] RealSense SDK 2.59.1 설치
- [x] D455 연결(USB 3.2, T7 C to C) → 메타데이터 레지스트리 스크립트(관리자) → `device_info.py --probe-exposure` OK
- [x] 펌웨어 업데이트 → 하지 않기로 함
- [x] A3 리허설(실제 카메라): preview `l` 고정 → record → check_take → extract_frames (2차 통과)
- [x] A4 현장 촬영: 2026-11-13_classroom, PASS 테이크 3개(take01·02·04)
- [ ] Ubuntu 데스크톱으로 `gs_window` 복사(`.venv` 제외) → Phase B

---

# LOG (Phase B: Ubuntu 데스크톱에서 GS 맵 제작 / Phase C: 보드용 렌더러)

작업 폴더: `/sda1/url_storage/dongjae_ws/gs_window` (원본 `.db3`는 외장하드 `gs_window/2026-11-13_classroom`에 그대로 두고 `data/`로 링크).
지시 문서: `PHASE_B_REVISION.md`(수정 1), `PHASE_B_REVISION2.md`(수정 2), `PHASE_B_REVISION3.md`(수정 3 + Phase C). **기존 Phase B 지시 원문은 받지 못했다.**

## 2026-11-13

### 환경
- 데스크톱: Ubuntu 22.04, RTX 5070 Ti 16 GB, 24 스레드. `/`는 15 GB만 남아 작업 전체를 `/sda1`에 둔다.
- uv로 Python 3.12 venv(`.venv`): pyrealsense2 2.59.1.11053, opencv-python 5.0.0.93, numpy 2.5.4, pyyaml 6.0.3(requirements.txt 그대로) + torch 2.7.0+cu128, pycolmap 4.2.1(CPU), gsplat 1.5.3, plyfile, scipy.
- gsplat CUDA 빌드: 시스템 nvcc 12.4는 RTX 50 계열(`compute_120`)을 지원하지 않는다. 로컬 docker 이미지 `pytorch/pytorch:2.7.0-cuda12.8-cudnn9-devel`에서 CUDA 12.8 컴파일러를 `cache/cuda128`로 복사해 사용(`env.sh`가 `CUDA_HOME` 설정). `source env.sh` 후 실행.

### 프레임 추출 (capture/extract_frames.py, --num 300 --min-tag-frames 30)
- take01 / take02 / take04 각 300장(all-4 태그 31 / 34 / 31장). take03은 쓰지 않음.
- 실수 기록: SfM 출력 이름을 `take02`로 줘서 `--overwrite`가 take02 추출 폴더를 지웠다. 같은 설정으로 다시 추출했고(결정적 선택), `sfm.py`가 추출 폴더와 같은 이름을 거부하도록 고쳤다. 원본 `.db3`는 영향 없음.

### SfM (phaseB/sfm.py, take02 단독 = 주 데이터)
- 공유 카메라 1대, OPENCV 모델, 초기값 = D455 공장 내부 파라미터. SIFT 8192개, exhaustive matching(153 s).
- 증분 매퍼: 300/300 등록, 61,970점, 재투영 0.683 px, track 16.1, 26분. fx 631.95(공장값 631.93).
- 전역 매퍼(GLOMAP, 병행 실행): 300/300, 45,319점, 0.669 px, 130 s. **태그 기하가 증분 결과와 사실상 동일**(평면 RMS 2.345 vs 2.348 mm, 중심 거리 0.1 mm 이내). 주 결과는 증분 매퍼(`sfm_take02`), GLOMAP은 교차 검증용(`sfm_take02_glomap`)으로 보존.
- take01은 합치지 않았다(300장 모두 등록되어 커버리지 부족 근거 없음). 평가용으로만 take02 모델에 등록한다.

### B3 정렬 (phaseB/align.py) — 문자 그대로의 기준은 1개 미달
- 좌표계는 태그 **중심** 4개로만 정했다(평면 = 중심 4개 fit, 원점 = ID0 중심, x = ID0→ID1, z는 카메라 쪽).
- 태그 변 16개 표준편차 0.34 mm (< 1 mm, 통과). sanity: ID1 x>0, ID2·3 y>0, 카메라 z 최소 0.155 m (통과).
- **평면 fit RMS 2.35 mm (기준 2 mm 미달).** 원인 분석: 태그 각각은 자기 평면에 0.15~0.28 mm로 잘 맞고, 중심 4개는 0.66 mm 이내로 동일 평면이다. 그러나 태그 종이가 각각 1.0° / 2.3° / 5.7° / 3.8° 기울어 있다(대부분 x 방향 기울기 = 종이가 매트 좌우 가장자리 단차에 걸쳐 있음). 즉 SfM 오차가 아니라 실제 종이의 기울기다. 증분/전역 두 매퍼가 같은 값을 내는 것도 이를 뒷받침한다.
- 태그 중심 간 거리(mm): d01 735.6, d12 316.3, d23 727.9, d30 328.7, d02 798.0, d13 801.3. Phase A PnP 추정(734/325/738/335/807/807)과 차이 +1.6/−8.7/−10.1/−6.3/−9.0/−5.7 → ±5 mm를 넘는다(참고용). 단일 시점 PnP가 기울어진 태그에서 편향된 것으로 본다.
- depth / SfM(태그 스케일) = 0.975 (SfM 점 22만 개, 0.5~0.7 m), 태그 중심 0.970 → Phase A의 0.973~0.976과 일치.

### 스케일 결정 (수정 1의 3번) — (b) 키보드 기준 사용, 단 (b)의 반복은 1회뿐
- (a) 태그 변 73 mm: 기준 1.000.
- (b) 키보드 폭 430.2 mm: 눈으로 지정한 판(plate) 뒤쪽 두 모서리(7장, 가상 모서리)를 삼각측량 → 스케일 (a)에서 438.0 mm, **b/a = 0.9822**(재투영 rms 0.6 / 1.4 px).
- (c) Rubik Pi 상자(독립 지정 3회, 각 8장 6점): 폭 123.0 mm(0.976, 지정 표준편차 0.56 mm), 높이 92.3 mm(0.997, 0.49 mm), 깊이 28.8 mm(1.041, 0.14 mm). 최소제곱 0.985.
- 참고: 센서 depth / SfM = 0.975(점 22만 개), 태그 중심 0.970.
- 판정: |a−b| = 1.78 % > 1 % → **스케일은 (b), 태그는 좌표계(평면·원점·축)에만 사용.** depth(0.975)와 상자 폭(0.976)이 같은 방향을 가리키고, 상자 높이(0.997)만 다르다.
- 한계(숨기지 않고 기록): (b)는 "2회 이상 반복" 조건을 못 채웠다. 지정 에이전트 3개 중 2개가 사용량 한도/인증 오류로 두 번 모두 끝나지 못했다. 대체로 시도한 두 방법(옆 가장자리 직선 삼각측량, 정사영 렌더에서 직접 측정)은 정밀도가 부족해 채택하지 않았다. 스케일은 단일 계수라 나중에 (a)로 되돌려도 PLY·포즈를 곱셈 한 번으로 바꿀 수 있다(차이 1.8 %).
- 스케일 (b)에서 PLY를 학습 코드와 독립적으로 다시 읽어 측정(phaseB/verify_ply.py): 상자 121.2 × 92.6 × 30.3 mm(실측 120 × 92 × 30, Gaussian 번짐 +1~3 mm 포함), ID1 중심 (722.07, −0.75) mm vs 기대 (722.44, 0) → 0.8 mm 이내. world 정규화 없음.

### 결정 변경: 개인정보 카드
- 수정 1의 4번은 카드 영역 제거를 요구했지만, 사용자가 11/13에 "학번이 잘 안 보이고 외부 공유하지 않으므로 괜찮다"고 했다. → **카드 제거·마스킹을 적용하지 않는다.** 카드 3D 상자는 `regions.json`의 `privacy_not_applied`에 기록만 해 두었다(`make_regions.py --apply-privacy`로 다시 켤 수 있음). 마스크를 적용했던 1차 기준 모델은 `gs/baseline_privmask_scaleA`에 남겨 두었다.

### 기준 모델 (수정 2의 1번)
- gsplat classic rasterization(antialiased 끔), SH degree 3, 30k step, 기본 densification(개수 제한 없음), take02 300장 중 8장마다 1장 제외.
- 결과: 전체 708,002개(crop 안 421,082개), take02 holdout PSNR 36.41 / SSIM 0.958, 11.4분.
- 주의: SH 3 + 위에서만 찍은 시점 때문에 DC 항만으로는 보이는 색이 아니다(DC와 고차항이 서로 보상). SH 0/1 렌더러에는 fine-tune한 변형을 써야 한다.

### take01 등록 (평가용, 수정 1의 6번)
- take01 300장을 take02 모델에 COLMAP 특징·매칭 + LO-RANSAC 절대 포즈로 등록(take02 모델은 고정, BA 없음): 300/300, inlier 중앙값 1624, 재투영 rms 중앙값 1.37 px.

### 촬영 시점 분포 (수정 3의 A1) — 팀 결정 필요
- 카메라 위치(맵 좌표, m): take02 x 0.21~0.59, y −0.24~+0.19, z 0.15~0.56 / take01 x 0.01~0.50, y −0.23~+0.11, z 0.15~0.49. 즉 **모든 시점이 책상 바로 위·앞 0.25 m 이내**에 있고 25~75° 내려다본다.
- 높이대별 프레임 수는 `camera_height_stats.json`. z 0.50 m 위는 take02 태그 패스 한 지점(24장)뿐이라 위쪽 한계는 0.50 m로 잡았다(외삽 금지).
- 모니터 앞 0.3~0.6 m에 앉은 눈 위치에는 실제 프레임이 **0장**이다(임시 eye_volume 기준 strict 0장). 평가는 "x·높이가 eye_volume 안이고 화면 평면과 volume 먼 쪽 한계 사이"인 프레임으로 완화했다(take01 181장: 앉은 높이대 86장, 그 위 95장).
- `demo_view.yaml`은 전부 임시값(TBD): 24인치 16:9(0.531 × 0.299 m) 화면을 앞줄 태그 3 cm 앞에 수직으로, 아래 변을 책상 평면에 둠.

### 바닥과 물체
- 검은 매트는 무늬가 없어 Gaussian의 z가 ±5 mm 흩어지고, RANSAC 평면(Gaussian / SfM 점)이 서로 1~2° 다른 방향으로 기운다 → 기울기는 측정 불가로 판단. **바닥 평면은 좌표계와 평행(z = −3.1 mm)**으로 두고 offset만 상자 밑변 모서리(지정 3회, −3.6~−0.7 mm)로 정했다. 불확실성 ±2 mm.
- 물체 분할(6 mm voxel 연결 성분 + scene_objects 씨앗): keyboard, coffee_cup, rubik_pi_box, green_scarf, black_cat_figure, back_clutter 2개. 카드는 눕혀져 목도리 밑에 끼워져 있어 별도 물체로 두지 않았다. 키보드 뒤 잡동사니(트레이·시계·케이블)는 재구성 품질이 낮다.

### crop (승인 대기)
- 임시: x −0.10~0.84, y −0.10~0.62, z −0.02~0.30 m(옵션 A, 키보드 뒤 잡동사니 포함). 옵션 B는 y ≤ 0.45(키보드 바로 뒤). 승인용 그림: `out/2026-11-13_classroom/crop_approval.png`.

### 보드 (Rubik Pi 3) 데스크톱 연결
- 디버그 UART(CH343, 1a86:55d3)가 `/dev/ttyACM0`로 잡힌다. 내 계정이 dialout 그룹이 아니라 docker 컨테이너(`rubik_serial`)가 포트를 한 번만 열어 `tools/serial/serial.log`에 기록한다(`tools/board_serial.sh`).
- 보드는 Ubuntu 24.04.5, 커널 6.8.0-1084-qcom. **전원 부족으로 재부팅 반복**: 매 부팅 `PM: OVLO|UVLO`, `PON by SMPL (smpl=1)`, 커널 약 14초에서 꺼짐(100회 이상, 로그인 0회). 12 V 어댑터 연결이 필요하다고 사용자에게 알림. adb(platform-tools)는 `tools/`에 받아 둠.

### 변형과 평가 (수정 2 "학습과 변형", 수정 3 A2) — `out/2026-11-13_classroom/eval.json`, `README.md`
- 변형은 전부 기준 모델의 후처리로 만들었다(`phaseB/variants.py`): opacity pruning, viewing-volume pruning(eye_volume_max / seated에서 눈 96곳씩 샘플링, off-axis 창문 렌더에서의 블렌딩 기여도 최대값 기준), SH 3→1·0(절단 / 3,000 step fine-tune), fp16 반올림, 큰 것·투명한 것 정리. MCMC cap 학습은 비교군 1개(전체 20만 → crop 안 10만으로 trim).
- 평가 프레임: take01 등록 프레임 중 임시 eye_volume_max에 strict로 들어가는 것은 0장 → x·높이가 범위 안이고 화면 앞쪽인 181장(앉은 높이대 86 / 그 위 95)을 사용. 마스크는 crop한 기준 모델의 alpha > 0.99 영역(이미지의 40 %).
- 기준 모델: crop 후 421,082개, 실제 프레임 PSNR 24.53 / SSIM 0.872. 전체 프레임 기준 take02 holdout 36.41, take01 26.05 → holdout 평가가 약 10 dB 부풀려져 있음을 확인.
- **창문 시점(기준 모델 렌더 대비, 눈 40곳) PSNR**: viewing-volume 300k 60.0 / 200k 58.5 / 100k 40.4 / 50k 31.1 dB, opacity 42.0 / 26.7 / 18.4 / 16.1 dB. 같은 개수에서 13~32 dB 차이.
- 실제 프레임에서는 viewing-volume pruning(fine-tune 없음)이 16.8 dB로 무너진다. 촬영 시점이 eye volume 밖(더 가깝고 위)이라 창문에서 안 보이는 Gaussian이 필요하기 때문이다. fine-tune하면 22 dB 수준으로 회복한다.
- seated만으로 샘플링하면 일어선 눈 위치의 창문 PSNR이 200k에서 57.8 → 52.3, 100k에서 39.3 → 38.2, 50k에서 30.0 → 29.8 dB로 낮아진다.
- SH 3→1: 절단만 23.94, fine-tune 24.23(기준 24.53). SH 0 fine-tune 24.05. fp16 반올림 24.52(창문 시점 49.8 dB).
- 정리(opacity < 0.05인 99,635개, σ > 50 mm인 64개 제거): 24.37(−0.16 dB), quad/px 51.9 → 43.5.
- MCMC 10만: 실제 프레임 18.52, 창문 18.9 dB, quad/px 64.3(큰 Gaussian이 많다). 학습 중 trim에서 gsplat `remove()`에 MCMC state를 넘기면 index 오류가 나는 문제를 고쳤다.
- overdraw(±√8σ quad, 데모 시점 9곳 평균): 기준 51.9, scene_100k 40.6, opacity 100k+ft 18.9. **보드에서는 fill이 병목일 가능성이 높다.**
- 전달본 선택: `scene_<N>k.ply` = viewing-volume pruning + fine-tune. pruning만 한 것은 창문 시점에서 기준과 더 가깝지만(100k 40.4 vs 36.2 dB) eye volume 밖 시점에서 크게 무너지고, eye volume이 아직 임시값이라 fine-tune한 쪽을 기본으로 했다. pruning만 한 것은 `variants/vv_<N>k.ply`.

### depth·floater·상호작용·sweep
- depth(센서 대비, 물체 표면): 비율 중앙값 1.008, 상대 오차 중앙값 1.7 %(0.5 m에서 약 8 mm), 물체별 비율 0.992~1.006. floater 12개(Gaussian 80개), 대부분 뒤쪽 잡동사니 영역.
- 이동 테스트: 상자 +0.1 m, 목도리 −0.1 m. 원래 자리에 불투명 Gaussian 357 / 2,722개가 남는다. 사방에서 찍힌 물체는 없다(방위 8구간 중 최대 5구간).
- 숨길 자리: 좌우형 2곳(눈 이동 0.05 / 0.075 m), 수직형 2곳(0.138 / 0.213 m). 660곳 중 231곳은 eye_volume_max 안에서 드러나지 않아 버렸다.
- sweep(off-axis): 좌우·앞뒤·수직·모서리 4종. 가장자리 왜곡 점검: 중앙 35.8 dB, 가장 가깝고 옆으로 치우친 눈 위치에서 먼 쪽 가장자리 1/6 구간 23.2 dB, 일어선 시점 화면 아래쪽 38~47 dB.
- 버그 수정 기록: off-axis 주점 부호(자체 검증으로 발견), `load_ply`가 object_id가 있는 PLY에서 비연속 배열을 넘기던 문제.

### 조기 전달
- `out/2026-11-13_classroom/early/scene_50k.ply`(5만 개, SH 3, object_id 포함)와 `scene_meta.json`. B3의 평면 RMS가 문자 그대로는 미달이라는 점을 `scene_meta.json`의 `alignment.B3_note`에 적었다.

### 노션
- 중간 결과 그림·영상 페이지: https://app.notion.com/p/417a23609fec8162973cefecfdd7e476 (이미지 7장 업로드 완료, sweep 영상은 노션 커넥터 타임아웃으로 재시도 중).

### Phase C1 — 데스크톱 최소 렌더러 완료 (`renderer/`, 상세 기록은 `renderer/LOG.md`)
- 진행 방식: 구현 1 → 독립 리뷰 3(수학 / GLES·보드 적합성 / 형식·인터페이스) → 수정 1. 리뷰 지적 14건(중복 제외 13건, major 1건 = 전체 화면이 720p가 아닌 모니터 모드로 렌더)을 모두 재현 후 수정했다. 설계 원칙 1~10은 바꾸지 않았다.
- 구성: `pack.py`(PLY + scene_meta → `.gsw`, 화면 좌표계 위치·3D covariance 사전 계산, 화면 z 순 정렬, fp32), SDL2 + OpenGL ES 3.0 인스턴스 quad 렌더러(GLSL ES 3.00), mock 눈 입력(키보드·마우스, 좌우/앞뒤/상승 궤적), 눈 위치 안전장치, CSV·HUD·통계 내보내기, 오프스크린 모드, `tools/compare_gsplat.py`.
- gsplat 대비(같은 off-axis 카메라, 눈 위치 5곳, 1280×720): scene_full(421k, SH 0) 44.4~47.6 dB, scene_100k_sh0 44.0~47.0 dB, scene_100k_sh1 43.8~47.0 dB. 투영·covariance·clamp·블렌딩 수식 자체는 61.6 dB로 일치(quad 3.33σ + RGBA16F 진단 경로). 차이의 주원인은 8비트 고정소수점 블렌딩(평균 약 0.9 단계)과 √8σ quad 절단(약 0.2 단계).
- 정렬: 화면 좌표계 z로 매 프레임 재정렬한 결과는 오프라인 고정 순서와 비트 단위로 같다. 눈에서의 거리로 정렬하면 고정 순서 대비 33.8~38.9 dB로 달라지고 gsplat과도 덜 맞는다.
- 데스크톱 참고 fps(보드와 무관): 421k개 1280×720에서 0.39 ms/프레임.
- 제안(확인 대기, 기본 꺼짐): 눈 위치 전송 = UDP, JSON `{"t", "eye":[x,y,z], "valid"}`, 포트 47800.
- 맵 쪽에 넘어온 지적: 임시 window anchor에서 scene_full의 13.7 %가 화면 평면 앞(z > 0, 최대 7 cm)에 있다(원칙 3은 장면이 z < 0). anchor를 crop 앞면(y = −0.10)까지 당기면 해결되지만 anchor가 팀 결정 사항이라 그대로 두고 보고한다.
- C2·C3는 보드 전원(12 V)과 접속 정보가 필요해 대기.

## 2026-11-15

### 노션 업로드 완료
- 11/13에 커넥터 타임아웃으로 밀렸던 sweep 영상 6개(H.264)와 그림 3장을 결과 페이지 8~11번에 넣었다.

### 팀원 파트 자료 수신 ("얼굴 추적 · frustum 계산 참고 자료", 11/11 작성 PDF)
- 팀원이 맡는 범위: 얼굴 검출·랜드마크(NPU, MediaPipe-Face-Detection), 눈 3D 위치(IPD 0.063 m, 이후 solvePnP), 떨림 제거(One Euro → 칼만 예측), 화면 좌표계 변환.
- 렌더러에 넘기는 값: 두 눈 중점 (ex, ey, ez), m, 원점 = 화면 중심, x 오른쪽 / y 위 / z 관람자 쪽, 타임스탬프 = 해당 카메라 프레임의 촬영 시각, 30 fps, 얼굴이 없으면 마지막 값 유지 + valid = false. → `renderer/`의 메시지 `{t, eye, valid}`·화면 좌표계와 일치한다. `t`의 의미는 "카메라 프레임 촬영 시각"으로 읽으면 된다.
- 차이 1건: 자료는 near를 눈–화면 거리(n = e_z)로 두어 화면 평면 앞쪽을 자르라고 한다. 렌더러는 지금 `near_m: 0.05`(눈 평면 기준 고정)라 화면 앞의 Gaussian도 그린다. 임시 window anchor에서는 맵의 13.7 %가 화면 앞에 있어, near = e_z로 바꾸면 그 부분(앞줄 태그 종이, 매트 앞 가장자리)이 잘린다. 어느 쪽으로 할지 결정 필요.

### window anchor를 crop 앞면으로 이동 (사용자 결정 11/15: "옮기는 것도 시도해보자")
- `demo_view.yaml`의 화면 중심 y를 −0.03 → −0.10 m로 바꿨다(여전히 임시값). 화면 앞 Gaussian 13.7 % → 0개. eye volume(맵 좌표) y는 −0.40 ~ −0.70 m. 이전 결과 표·보고서는 `out/.../prev_anchor_y-0.03/`.
- 변형 생성부터 sweep, 렌더러 비교까지 전부 다시 실행했다. 평가 프레임은 take01 139장(앉은 높이대 72 / 그 위 67).
- **pruning만(fine-tune 없음)**: 창문 시점 viewing-volume 60.0 / 55.1 / 38.6 / 30.3 dB vs opacity 42.3 / 26.9 / 18.4 / 15.9 dB (300k / 200k / 100k / 50k). 실제 프레임 viewing-volume 22.57 / 22.48 / 21.73 / 19.80 vs opacity 23.90 / 22.84 / 17.59 / 14.20.
- 이전 anchor에서 viewing-volume pruning이 실제 프레임 16.8 dB로 무너진 원인이 확인됐다: 화면 평면 앞의 내용은 창문 시야 밖이라 기여도 0으로 먼저 지워졌다. 지금은 그 현상이 없다.
- **전달본(viewing-volume + fine-tune)**: scene_300k 23.95, 200k 23.93, 100k 23.88, 50k 23.61 dB (기준 421k 24.03). 같은 10만 개의 opacity + fine-tune은 23.04, MCMC 비교군 18.52.
- seated만으로 샘플링했을 때 일어선 눈 위치의 창문 PSNR: 300k 60.0 → 55.9, 200k 54.3 → 50.4, 100k 37.5 → 36.8, 50k 29.4 → 29.0 dB.
- 숨길 자리: 좌우형 3곳(0.05 / 0.087 / 0.112 m), 수직형 2곳(0.112 / 0.175 m). 660곳 중 243곳은 버림.
- 가장자리 왜곡: 중앙 35.7 dB, 가장 가깝고 옆으로 치우친 위치의 먼 쪽 1/6 구간 21.0 dB. 일어선 시점 화면 아래쪽 1/6 구간이 가까운 거리에서 25.9~31.0 dB로, 이전 anchor(38~47 dB)보다 나빠졌다(화면 아래쪽에 가까운 물체가 들어옴).
- 바닥 제거본: scene_100k 기준 66,741개.
- 렌더러(GLES) vs gsplat, 새 anchor: 기준 모델 44.5~47.6 dB, scene_100k_sh0 44.4~47.3 dB, 고정 정렬과 화면 z 재정렬은 비트 단위로 동일. 이전과 같은 수준.

### take04 확인 (사용자 질문 11/15)
- take04 300장을 take02 모델에 위치만 등록(학습에는 섞지 않음): 300/300, inlier 중앙값 1070(take01은 1624). 카메라 위치는 y −0.25 ~ 0.15, z 0.15 ~ 0.51 m로 take01·02와 같은 영역이고 eye volume 안에는 0장이다. → 맵에는 계속 쓰지 않는다(배치 B라 합치면 안 되고, 시점 보강도 안 됨).

### 최종 구성: anchor y = −0.03 m + crop 앞면을 화면 평면에 맞춤 (사용자 판단 11/15: "기존 게 체험자가 보기에 더 낫겠지")
- anchor를 crop 앞면(y = −0.10)으로 당긴 구성은 화면 아래 모서리에 앞줄 태그 종이와 매트 앞 가장자리가 들어오고 물체가 작아져 체험 화면이 나빴다(sweep 장면으로 확인). 일어선 시점의 화면 아래쪽 왜곡도 25.9~31.0 dB로 나빴다.
- 그래서 anchor는 y = −0.03으로 되돌리고, **crop 앞면을 y = −0.03(화면 평면)**으로 옮겼다. 화면 앞에 있던 13.7 %는 창문 시야 밖이라 지워도 화면은 같다. crop 안 Gaussian 421,082 → 363,347개, 화면 앞 0개. 방금 구성의 결과는 `out/.../prev_anchor_y-0.10/`.
- 재실행 결과(평가 프레임 take01 181장):
  - pruning만: 창문 시점 viewing-volume 60.0 / 58.6 / 40.5 / 31.1 dB vs opacity 54.4 / 32.0 / 19.5 / 16.8 dB. 실제 프레임 viewing-volume 23.85 / 23.82 / 23.32 / 21.34 vs opacity 24.31 / 23.65 / 18.73 / 14.91 (300k / 200k / 100k / 50k, 기준 24.35).
  - 전달본(viewing-volume + fine-tune): scene_300k 24.21, 200k 24.20, 100k 24.00, 50k 23.75 dB. opacity 100k + fine-tune 23.66, MCMC 비교군(crop 후 92,211개) 18.17.
  - seated만 샘플링 시 일어선 눈 위치 창문 PSNR: 200k 57.9 → 52.3, 100k 39.4 → 38.4, 50k 30.1 → 29.8 dB.
  - 숨길 자리: 좌우형 2곳(0.05 / 0.075 m), 수직형 2곳(0.138 / 0.213 m).
  - 가장자리 왜곡: 중앙 35.7 dB, 가장 가깝고 옆으로 치우친 위치의 먼 쪽 1/6 구간 24.5 dB, 일어선 시점 화면 아래쪽 35.2~51.6 dB.
  - floater 14개(Gaussian 124개), 바닥 제거본 scene_100k 80,844개.
  - 렌더러(GLES) vs gsplat, scene_100k_sh0: 44.1~46.9 dB.
- opacity pruning이 10만 개 이하에서 무너지는 이유를 확인: crop 안 Gaussian의 32 %가 opacity ≥ 0.99로 포화돼 있어(30만 개 임계값 0.075, 20만 개 0.43, 10만 개 이하 1.0), 그 아래에서는 불투명한 표면 Gaussian을 구분 없이 자르게 된다.

### crop 확장 (사용자 요청 11/15: "퀄리티를 유지할 수 있는 한 scene을 넓게")
- `phaseB/quality_map.py`: crop하지 않은 기준 모델을 take01 실제 프레임 300장과 비교해 책상 위 4 cm 칸마다 PSNR과 학습 시점 수를 냈다. crop 안 중앙값 28.2 dB. 왼쪽은 x −0.20까지 29.9 dB(132장)이고 −0.24에서 22.8 dB, 오른쪽은 0.88에서 26.7 dB(125장), 0.92에서 23.2 dB, 뒤는 y 0.62 너머 학습 시점 0장.
- 후보 4개(A 현재 / B −0.22~0.90 / C −0.34~1.04 / D −0.60~1.30, y 0.74)의 창문 렌더를 독립 심사 3건(체험자, 아티팩트, 데이터 검증)으로 확인. 공통 결론: 품질은 폭이 아니라 자르는 면이 물체를 가로지르는지에 좌우된다. B의 −0.22는 투명 서랍장을 반으로 잘라 줄무늬가 생긴다. 서랍장 쪽 PSNR이 낮은 것은 재질(투명 플라스틱) 때문이지 데이터 부족이 아니다.
- 권고가 갈린 부분: 오른쪽 한계(데이터 심사 0.94, 아티팩트 심사 1.12, 체험자 심사 1.30). "품질 유지" 기준에 맞춰 0.94를 택했다.
- **적용한 crop: x −0.34~0.94, y −0.03~0.66, z −0.02~0.30 m.** crop 안 Gaussian 363,347 → 479,919개. 이전 결과는 `out/.../prev_crop_x-0.10_0.84/`.
- 재실행 결과(평가 프레임 181장): 기준 24.10 dB. pruning만: 창문 viewing-volume 60.0 / 50.7 / 35.9 / 28.2 vs opacity 35.8 / 21.8 / 17.3 / 15.0 dB, 실제 프레임 viewing-volume 22.90 / 22.75 / 22.04 / 19.86 vs opacity 23.71 / 21.26 / 16.21 / 13.38. 전달본: scene_300k 23.69, 200k 23.61, 100k 23.54, 50k 23.21. opacity 100k + fine-tune 22.71, MCMC 비교군(crop 후 106,907개) 17.85.
- sweep 화면 채움 비율: 좌우 이동 평균 65 % → 75 %. quad/px: 기준 58.4, scene_100k 44.1(넓힌 만큼 늘었다). floater 20개(Gaussian 1,295개)로 늘었다.
- 물체 이름 규칙 수정: 넓힌 영역의 서랍장이 "keyboard"로 잘못 붙던 것을 고쳤다(키보드는 태그 열 사이에 중심이 있고 높이 12 cm 미만인 성분). 옆 영역 물체는 side_clutter.
- 렌더러(GLES) vs gsplat, scene_100k_sh0: 43.9~46.6 dB.

### opacity 기준값별 프루닝 실험 (사용자 요청 11/15, `phaseB/opacity_sweep.py`)
- 참고: 학습 중 기준은 gsplat 기본값 0.005, "정리" 변형은 0.05, 개수 지정 opacity pruning은 고정 기준값 없이 상위 N개(48만 개 기준 30만 → 0.145, 20만 → 0.772, 10만 이하 → 1.0 포화).
- opacity ≤ t 제거, 넓힌 crop(479,919개) 기준. 남은 개수 / 실제 프레임 PSNR(fine-tune 후) / 창문 PSNR(fine-tune 후) / quad/px:
  - 0.1: 321,939 / 23.85 (24.10) / 39.7 (37.0) / 45.3
  - 0.2: 280,524 / 23.55 (24.09) / 33.1 (34.1) / 38.9
  - 0.3: 256,270 / 23.26 (24.07) / 29.5 (31.3) / 34.8
  - 0.4: 238,717 / 22.97 (24.05) / 27.2 (29.9) / 31.9
  - 0.5: 225,319 / 22.61 (24.00) / 24.9 (27.6) / 29.3
- 전체의 34.7 %가 opacity ≥ 0.99라 0.5로 잘라도 22.5만 개가 남는다.

### 2026-11-15 (late) — web viewer
- `phaseB/export_web.py` packs the SH0 fine-tuned deliverables (300k / 100k / 50k) into 32-byte records (`out/<session>/web/*.bin`).
- `out/<session>/web/gs_window_viewer.html`: self-written WebGL2 viewer (instanced quads, main-thread 16-bit counting sort, orbit camera in the map frame). Checked in headless Chrome (seat / top / side views render correctly, text not mirrored).
- Published as a private artifact: https://claude.ai/artifact/CmoC6fw5yJZz3NDmDYvjQV (scene files are served with a `.wasm` name because the host does not serve `.bin`). Loading on the live page was not checked from here.
- Notion section 14 added: viewer link, widened-crop image, four scene_100k sweep videos, deliverable and opacity-sweep tables.

### 2026-11-16 — crop 확정 (넓은 쪽), 보드 전원
- 사용자 결정: "오른쪽이 흐릿해도 일단 넓은 쪽으로. VR 실험 이후 퀄리티가 별로면 맵은 다시 따면 된다." → **crop x −0.42~1.12, y −0.03~0.66, z −0.02~0.30 m 확정.** `work/rerun5.sh`로 crop 의존 단계 전체 재실행(오류 없음). 직전 결과는 `out/.../prev_crop_x-0.34_0.94/`.
- crop 안 Gaussian 479,919 → 503,144개. 기준 24.18 dB / 0.863. 전달본: scene_300k 23.80, 200k 23.72, 100k 23.65, 50k 23.26 dB; SH0: 300k 23.43, 100k 23.27, 50k 22.89. pruning만: 창문 vv 60.0 / 49.4 / 35.1 / 27.7 vs opacity 33.4 / … / 17.0, 실제 vv 22.96 / 22.80 / 22.01 / 19.77. opacity 100k + ft 22.63, MCMC 17.91.
- quad/px: 기준 60.6, scene_100k 45.4. sweep 좌우 화면 채움 평균 78 %(최소 75 %). floater 27개(1,413개). depth vs 센서: 비율 중앙값 1.022, 상대 오차 중앙값 3.0 %(넓힌 영역 포함으로 직전 1.7 %보다 커짐).
- object id가 다시 바뀜: 2 keyboard, 4 scarf, 5 cup, 6 box, 10 cat, 3 back_clutter, side_clutter 1·7·8·9·11·12·13.
- 렌더러 vs gsplat(scene_100k_sh0, 새 crop): z 정렬 기준 43.8~46.0 dB (`renderer/out/c1_compare_wide2_100k_sh0`).
- opacity 기준값 실험은 다시 돌리지 않았다(직전 crop 기준 표 유지).
- 보드: 새 전원으로 UVLO 없이 부팅, 콘솔 로그인 성공(`ubuntu`). wlan0·유선 모두 미연결, `ssh.socket` enabled, sudo 무암호. 데스크탑 내장 Wi-Fi `wlp132s0`에 핫스팟 `gswin-desk`(연결 이름 `gswin-hotspot`, 10.42.0.1) 생성. 보드의 Wi-Fi 연결과 SSH 키 등록은 권한 검사에서 거부되어 사용자 승인 대기.
- 보드 접속 완료(11/16, 사용자 승인: Wi-Fi 연결 + 공개키 등록): 보드 `wlan0` 10.42.0.34 (핫스팟 `gswin-desk`), 데스크탑 `~/.ssh/config`에 `Host rubikpi`. `ssh rubikpi`로 접속된다.
- 도중에 보드가 전원 키로 다시 켜지면서 emergency mode로 들어갔다: udev가 `/dev/sda2`(persist, ext4 정상)의 by-label 링크를 만들지 못해 `/var/persist` 마운트가 시간 초과. `udevadm trigger --action=change /dev/sda2` 후 `systemctl default`로 정상 부팅을 이어갔다(디스크에 쓴 것 없음). 재발할 수 있다.
- 보드 조사(읽기 전용): aarch64 8코어, RAM 7.3 GB, Adreno 드라이버(`qcom-adreno1`, libEGL_adreno / libGLESv2_adreno), mesa 25.2.8, weston 13 + xwayland, SDL2 런타임 있음. **없는 것: cmake, pkg-config, GLES3/EGL 헤더, libsdl2-dev.** HDMI·DP 모두 disconnected(모니터 미연결).
- **C2/C3(headless) 완료, 11/16**: 교차 빌드한 렌더러가 보드 Adreno 643에서 동작. 보드 vs 데스크탑 GL 49.6~51.1 dB, offscreen 720p에서 5만~30만 개 모두 59 fps 이상(GPU 주파수 조절기 영향으로 개수와 비례하지 않음). 상세는 `renderer/LOG.md`. 실제 HDMI 출력 경로는 모니터 미연결로 미측정.
- **C3 실제 화면 측정, 11/16**: HDMI에 KMS 직접 출력(1280×720@60). 5만 개 60 fps, 10만 개 44 fps(quad ±√5σ면 60), 20만·30만 개 30 fps. 전부 30 fps 이상. 상세 `renderer/LOG.md`. 데스크탑 핫스팟이 불안정해 보드와의 네트워크는 현재 끊겨 있고 시리얼로 작업 중.

### 2026-11-16 (오후) — 보드 상태 정리와 다음 단계
- 사용자 확인: HDMI 모니터에 장면이 나오는 것을 눈으로 확인함.
- 네트워크: 보드 핫스팟 `gswin-board`(10.42.0.1)에 데스크탑이 붙는 구성으로 확정(사용자 승인, 이 데스크탑 한정). `ssh rubikpi`.
- GPU: 화면 출력 중 315 MHz(최저)에 머무는 것을 실측. 최저 주파수 고정(sudo)은 **하지 않기로** 했다. 이유: 얼굴 추적(NPU)과 같은 칩이라 발열·전원 여유를 동시 실행으로 먼저 확인해야 한다.
- 기본 구성 제안: scene_100k_sh0 + quad ±√5σ → 실제 화면 60 fps(sudo 불필요). 30만 개는 30 fps.
- 다음: 이번 주 팀 미팅에서 얼굴 추적 프로그램을 받아 보드에서 렌더러와 동시 실행 → 양쪽 fps·온도 측정. ±√8σ와 ±√5σ의 육안 비교는 아직 안 했다.

### 2026-11-16 — 버전 관리와 옮기기 묶음
- 프로젝트 폴더를 git 저장소로 만들었다(`main`, 첫 커밋). 추적 대상: 코드, 셰이더, 교차 빌드 설정, 문서, 작은 결과 파일. 제외: `data/`, `work/`, `cache/`, `.venv/`, PLY, `.gsw`, `tools/serial/`(콘솔 로그). `.gitignore` 참고.
- `requirements-phaseB.lock.txt`: 맵 만들기 환경의 패키지 목록(56개).
- 외장하드 `gs_window/handoff_2026-11-16/`: `gs_window_repo/`(저장소 사본), `gswin-cross.tar`(교차 빌드 이미지), `board_ready/`(보드용 실행 파일·셰이더·장면 4개), `maps/`(PLY 22개 + scene_meta.json). 원본과 체크섬 일치 확인.
- GitHub: 이 데스크탑의 SSH 키로 GitHub 인증은 된다. 사용자가 비공개 저장소 `zeze0214/gs_window`를 만들었고 `main`을 push했다(원격 `origin`, SSH).

## 2026-11-18 온라인 뷰어: 체험자 시점 시연 모드

- `out/2026-11-13_classroom/web/gs_window_viewer.html`(아티팩트 Version 3)에 "체험자 시점 시연" 모드 추가. 관람자 화면(`renderer/tools/audience/audience.html`)과 같은 그림(눈, 창문, 시야, 눈 범위, 작은 화면)을 보드 없이 그린다.
- 눈 위치 입력: 자동 경로(좌우→앞뒤→위, 8초씩) 또는 직접 조작(슬라이더, 작은 화면 드래그/휠, 방향키·W/S). 실제 추적 값이 아님을 화면에 표시.
- 창문/눈 범위 값은 scene_meta.json의 임시 값을 페이지에 상수로 넣었다. 모니터 실제 값이 정해지면 같이 고쳐야 한다.
- 로컬 사본이 `.wasm`만 찾아 `.bin`을 못 읽던 문제 수정(`.wasm` 실패 시 `.bin`).
- 확인: 헤드리스 Chrome에서 `#demo`와 기본 화면 캡처. 실제 노트북 브라우저에서는 미확인.

## 2026-11-19 얼굴 추적(headtrack) 연결

- 팀원 코드 `~/headtrack`을 `headtrack/`에 그대로 복사하고 `headtrack/eye_sender.py`만 추가. 팀원 파일은 고치지 않았다.
- 좌표계: headtrack의 화면 좌표계(mm)와 렌더러의 screen frame(m)이 같은 정의라 단위 변환만 한다. 보내는 값은 칼만 예측(40 ms) 뒤의 두 눈 중점.
- 얼굴을 놓치면 valid=false(렌더러는 마지막 위치 유지), 다시 잡으면 멈춰 있던 위치에서 새 위치로 시간 상수 120 ms로 옮겨 간다(`--reacquire-ms`).
- `run_demo.sh track`: 보드에서 추적 + 렌더러를 한 번에 실행 (보드에서는 아직 실행 안 함).
- 시험(데스크탑, 웹캠 없음): 합성 얼굴(정해진 경로, 랜드마크 잡음 0.7 px, 30 Hz, 6~7초 얼굴 상실) → geometry + 칼만 → UDP → 데스크탑 렌더러(100k). 390개 전부 수신, 정답 경로 대비 평균 오차 x 1.5 / y 1.1 / z 2.8 mm (95 % 5.5 / 3.1 / 6.8, 최대 13.7 / 8.6 / 13.1), 상실 중 화면 고정, 재획득 시 최대 걸음 30.6 mm(그 사이 실제 이동 120 mm).
- 미확인: 실제 카메라와 랜드마크 모델(NPU), 보드에서의 동시 실행 fps, 웹캠 위치·기울기 보정, 초점거리 보정.
