# LOG (Phase C: 보드용 3DGS 렌더러)

## 2026-11-13 — C1. 데스크톱 최소 렌더러

### 한 일
- 이전에 몇 분 만에 중단된 시도의 파일(`pack.py`, `device_profile.yaml`, `src/scene.{h,cpp}`)을 읽어 보았다.
  파일 형식 설계(256바이트 헤더 + 섹션 테이블 + SoA 섹션)는 타당해서 그대로 살렸고, 다음만 고쳤다:
  `META` 섹션(출처 기록)과 `--inspect`/`read_gsw()` 추가, 로더에 fp16/u16/u8 디코딩과 `fseeko` 추가,
  프로필에 `opacity_aware_extent`, `color_clamp_max`, `target_format`, `render_resolution_px`, `eye.default`,
  `eye.min_z_m`, `stats.jsonl` 등 추가. 이전 시도가 만든 `out/scene_dev.gsw`(예전 dev PLY)는 지우고 새 맵으로 다시 pack했다.
- `pack.py`: PLY + `scene_meta.json` + `device_profile.yaml` → `.gsw`(fp32). 위치·3D covariance(6개)를 화면 좌표계로 변환,
  opacity sigmoid 적용, SH 0차·1차는 맵 좌표계 그대로, object id(PLY에 `object_id`가 있으면 읽고 없으면 0),
  화면 좌표계 z 오름차순(뒤→앞) stable 정렬. 421,082개 pack에 0.7초, 37.9 MB.
- 네이티브 렌더러(C++17, CMake, SDL2, OpenGL ES 3.0 API만 사용, 셰이더는 GLSL ES 3.00):
  Gaussian당 인스턴스 quad 1개, vertex shader에서 off-axis 투영(view 회전 = 단위행렬, 눈 위치만 uniform),
  비대칭 frustum 기준 clamp(원칙 6), fragment shader에서 Gaussian 감쇠, premultiplied "over" 블렌딩, 실행 중 정렬 없음.
  SH 0차가 기본이고 1차도 `--sh-degree 1`로 동작한다(시선 방향을 맵 좌표계로 돌려 평가, 원칙 7).
- 플랫폼 계층은 `src/platform.h` 인터페이스 하나로 분리했다(SDL은 `platform_sdl.cpp`에만 있음).
- 눈 입력: `EyeSample {t, eye[3], valid}` / `EyeSource` 인터페이스, mock(키보드·마우스·궤적 3종), UDP 소스(제안, 기본 꺼짐),
  안전장치 `EyeSafety`(원칙 10: tanh 무릎으로 `eye_volume_max` 면에서 부드럽게 정지, invalid·NaN·무입력 시 마지막 값 유지,
  timeout 후 tracking 플래그 해제, z 하한).
- 계측: 프레임별 CPU 시간(frame/cpu/sort/swap), GPU 시간(`EXT_disjoint_timer_query`가 있을 때만), fps → CSV.
  HUD(비트맵 폰트, `H` 키/옵션으로 on/off). 프레임별 통계 내보내기: JSON lines 파일/표준출력, UDP JSON(제안, 기본 꺼짐).
- 오프스크린 모드: 숨긴 창 + FBO(RGBA8) + `glReadPixels` → PNG. `--batch`로 여러 눈 위치를 한 프로세스에서 렌더.
- `tools/compare_gsplat.py`: 눈 위치 5곳에서 gsplat과 비교, 고정 정렬 대 매 프레임 정렬 비교, 차이 원인 분리 패스.

### 환경에서 확인한 것
- 데스크톱 컨텍스트: `OpenGL ES 3.2 NVIDIA 580.178.04`, RTX 5070 Ti. 컨텍스트는 3.2로 잡히지만 코드는 `<GLES3/gl3.h>`만
  include하고 셰이더는 `#version 300 es`라서 ES 3.0 / WebGL2 범위를 벗어나지 않는다.
- `GL_MAX_VERTEX_ATTRIBS` = 16(ES 3.0 최소 보장값과 같음). 사용 attribute는 8개(quad 1 + 인스턴스 4 + SH1 3).
- 사용자가 데스크톱을 쓰는 중이라 자동 검사는 전부 숨긴 창 + FBO로 돌렸다. 화면에 창을 띄운 것은 세 번뿐이다
  (320×180, 포커스를 받지 않는 창, 1.5초·1.0초·0.7초): 창 경로(백버퍼 직접 렌더, vsync, swap, 축소 FBO → blit)를 확인하기 위해서였다.
  전체 화면 경로는 실행하지 않았다(코드만 있음).

### 측정 1: gsplat과 비교 (scene_full.ply 421,082개, 1280×720, SH 0차 색, 검은 배경)
gsplat 쪽은 `phaseB/gslib.py`의 `offaxis_camera()` + `render()`에 `colors = clamp(0.5 + C0·f_dc, 0)`을 넘겼다.
렌더러는 기본 설정(quad √8σ, 고정 정렬, RGBA8). 수치는 8비트 영상 기준.

| 위치 | eye_screen [m] | PSNR [dB] | 평균 절대차 | 최대 절대차 | p99 | 차이>2인 픽셀 [%] |
|---|---|---|---|---|---|---|
| center (eye_volume_max 중심) | (0, 0.175, 0.45) | 44.60 | 0.914 | 92 | 5 | 13.96 |
| near_left_low (가장 가깝고 왼쪽 아래) | (−0.25, 0, 0.30) | 47.63 | 0.534 | 36 | 4 | 9.02 |
| near_right_high (가장 가깝고 오른쪽 위) | (0.25, 0.35, 0.30) | 45.81 | 0.838 | 58 | 5 | 10.80 |
| far_left_high | (−0.25, 0.35, 0.60) | 44.38 | 0.954 | 91 | 5 | 15.17 |
| far_right_low | (0.25, 0, 0.60) | 46.02 | 0.683 | 52 | 5 | 12.30 |

영상은 `out/c1_compare/<위치>_vs_gsplat.png`(렌더러 | gsplat | 차이×8). 눈으로 보면 책상 장면(검은 매트, AprilTag 종이,
커피 컵, 상자, 초록 목도리, 키보드)이 두 쪽에서 똑같이 나온다. SH 0차만 쓰기 때문에 색이 틀어져 보이는 것은 gsplat도 같다(예상된 현상).

### 측정 2: 차이의 원인 분리 (center 기준, 나머지 위치도 같은 경향 — `out/c1_compare/report.md`)
| 패스 | 무엇을 뺐나 | PSNR [dB] | 평균 절대차 | 최대 |
|---|---|---|---|---|
| quad 3.33σ + RGBA16F 타깃(진단용) | quad 절단, 8비트 영향 모두 제거 | 61.55 | 0.037 | 25 |
| quad √8σ + RGBA16F(진단용) | 8비트 영향만 제거 | 52.89 | 0.193 | 25 |
| quad √8σ + RGBA8, 양쪽 색을 [0,1]로 clamp | 1.0 초과 색의 영향만 제거 | 45.74 | 0.883 | 28 |
| 기본(quad √8σ + RGBA8) | — | 44.60 | 0.914 | 92 |
| quad √8σ + RGB10_A2(10비트 고정소수점) | — | 47.79 | 0.483 | 91 |
| quad √8σ + RGB10_A2, 양쪽 색 clamp | — | 50.12 | 0.455 | 26 |

해석:
1. **투영·covariance·clamp·블렌딩 식은 gsplat과 일치한다.** 절단과 8비트 영향을 빼면 61~64 dB.
   이때 남는 차이는 띄엄띄엄한 단일 픽셀(전체의 0.04 %)이고, 한 픽셀을 Gaussian 단위로 추적해 원인을 확인했다:
   gsplat은 어떤 Gaussian을 더한 뒤 투과율이 1e-4 이하가 되면 **그 Gaussian을 더하지 않고** 픽셀을 끝낸다
   (`next_T <= 1e-4 → break`). 중심이 픽셀 중심과 거의 겹치는 불투명 Gaussian(alpha 0.999)이 이 규칙에 걸려
   기여(약 10 %)가 통째로 빠지고 gsplat 쪽에 어두운 점이 생긴다. GL 쪽은 빠뜨리지 않는다.
   이것은 한 픽셀(center의 (467,180))에서 확인한 것이고, 나머지 단일 픽셀도 같은 원인인지는 전수 확인하지 않았다.
2. **quad √8σ 절단**: 평균 0.04 → 0.19. opacity가 0.21보다 큰 Gaussian은 √8σ 바깥(3.33σ까지)에 alpha ≥ 1/255인 띠가 남는데 그것이 잘린다.
   gsplat 1.5.3은 3.33σ(opacity 반영)까지 그린다.
3. **고정소수점(8비트) 블렌딩이 가장 큰 원인**: 평균 0.19 → 0.88.
   (리뷰 후 정정) 처음에는 "블렌딩 결과가 매번 8비트로 반올림되기 때문"이라고 적었지만, 그 모델로는 실제 영상이 재현되지 않는다.
   원인은 **드라이버의 고정소수점 블렌딩 정밀도**(결과 반올림뿐 아니라 블렌더 내부 연산 정밀도)이고, 드라이버마다 다르다.
   평균 0.3 단계 어두운 것(부호 있는 평균 −0.31)은 NVIDIA 드라이버의 값이며, 같은 바이너리를 Mesa llvmpipe로 돌리면 +0.06이다.
   따라서 44~48 dB와 −0.3 단계는 Adreno 보드에 그대로 옮겨 쓸 수 없다(아래 "리뷰 반영" 2번).
4. **중간 결과가 1.0에서 잘림**: 최대 차이 92는 여기서 나온다. 이 맵은 DC 색이 1.0을 넘는 Gaussian이 13.1 %다(과노출된 종이, 쟁반 윗면).
   gsplat은 누적 중에는 자르지 않고 마지막에만 자르지만, 고정소수점 타깃은 블렌딩할 때마다 [0,1]로 자른다.
   참고로 gsplat에서 색만 [0,1]로 자른 영상과 원래 gsplat 영상의 차이도 42~54 dB다.
   (위치별 최대 60~99.) 즉 이 차이는 렌더러 식의 오류가 아니라 "1.0을 넘는 색"을 8비트 타깃이 표현하지 못해서 생긴다.
- 원칙 6의 clamp가 실제로 작동하는 위치도 확인했다: near_right_high에서 clamp를 끄면 픽셀 2.9 %가 바뀐다(최대 10). center에서는 0 %.
- SH 1차 경로도 비교했다: 44.2~47.6 dB로 0차와 같은 수준이다.
  (리뷰 후 정정) 이때의 기준 영상은 스크립트가 셰이더와 같은 1차 식을 직접 다시 써서 만든 색이라 자기 일관성 검사였다.
  지금은 gsplat이 SH를 직접 평가한 영상과 비교한다(아래 "리뷰 반영" 3번, 수치는 거의 같다).

### 측정 3: 고정 정렬 대 매 프레임 정렬 (같은 5곳)
| 매 프레임 순서 | 고정 정렬과의 차이 | CPU 정렬 시간(42만 개, std::stable_sort + 버퍼 재업로드) |
|---|---|---|
| (i) 화면 좌표계 z를 매 프레임 다시 정렬 | **5곳 모두 0 (비트 단위로 동일)** | 6~15 ms |
| (ii) 눈에서의 거리로 정렬 | PSNR 33.8~38.9 dB, 평균 절대차 0.91~2.17, 최대 114~217, 바뀐 픽셀 36~69 % | 26~37 ms |

- (i)은 설계상 같아야 하고 실제로 같다(원칙 5 확인).
- (ii) 거리 순서는 영상이 눈에 띄게 달라진다(물체 가장자리와 목도리 표면, `out/c1_compare/*_fixed_vs_dist.png`).
  gsplat과의 PSNR도 거리 순서는 33.8~38.4 dB로, 고정 z 순서(44.4~47.6 dB)보다 나쁘다.
  (리뷰 후 정정) 여기서 말할 수 있는 것은 **"고정 순서는 gsplat에 같은 off-axis 카메라를 주었을 때의 순서와 같다"**까지다.
  처음에 적었던 "학습 때의 순서와 일치한다"는 근거가 없어 철회한다: 학습 때의 정렬 축은 각 촬영 카메라의 광축(25~75° 내려다봄)이지
  화면 법선이 아니다(아래 "리뷰 반영" 1번).
- 매 프레임 정렬은 시험용이라 CPU에서 인스턴스 버퍼 전체를 재배열해 다시 올린다. C4의 물체 이동용 비동기 재정렬은
  인덱스 간접 참조(데이터 텍스처 + 인덱스 attribute) 구조가 더 맞을 수 있다 → C4에서 결정.

### 측정 4: 데스크톱 fps (참고값일 뿐)
- 42만 개, 1280×720, 숨긴 창 + FBO + 프레임마다 `glFinish`: 평균 4.3 ms/프레임(약 230 fps), 타이머 쿼리 GPU 시간 0.37 ms.
  GPU를 학습 작업과 같이 쓰는 중이라(사용률 99 %) 벽시계 시간은 GPU 시분할 대기가 대부분으로 보인다. 그래서 참고값으로만 쓴다.
- 3840×2160으로 올리면 GPU 시간 1.64 ms, quad 6σ(opacity 반영 끔)는 0.76 ms → 타이머 쿼리는 부하에 반응한다.
- 창 경로(320×180, vsync on): 60.1 fps로 vsync에 고정됨. 같은 눈 위치에서 창 백버퍼를 읽은 영상과 FBO 영상의 차이는
  최대 1단계다. sRGB 인코딩이나 상하 반전은 없다. 0이 아니라 1인 이유(창 표면의 픽셀 형식 차이로 추정)는 확인하지 않았다.

### 결정
- 파일 형식: 섹션 테이블 방식. fp16판은 기존 섹션의 dtype/scale/bias만 바꾸면 되고(예: 위치는 bbox 기준 u16 정규화),
  로더는 이미 f16/u16/u8을 fp32로 풀어 읽는다. 시험 삼아 fp32 파일을 f16/u16으로 바꿔 써서 읽혀 보았다:
  파일 37.9 → 19.4 MB, fp32 렌더와의 PSNR 51.4 dB(최대 26). 정식 fp16 pack은 C5에서 한다.
- 화면 크기·해상도 우선순위: 명령행 > `device_profile.yaml` > `.gsw` 헤더. 다르면 경고를 낸다.
- quad는 타원으로 자르지 않고 사각형 전체에서 alpha < 1/255만 버린다(gsplat과 같은 기준).
- `opacity_aware_extent`(기본 켜짐): quad 반경을 `min(extent, sqrt(2 ln(255·opacity)))`로 줄인다. 그 바깥은 어차피 alpha < 1/255라
  영상은 바뀌지 않고 fill만 줄어든다. C3의 "quad 범위 √8 / √5" 표와 독립적인 설정이며 끌 수 있다.
- 오프스크린 `--eye`는 안전장치를 거치지 않는다(시험 위치를 정확히 쓰기 위해). 대화형 경로만 안전장치를 거친다.
- 폰트: 시스템의 Terminus 8×16 콘솔 폰트(OFL 1.1)를 `tools/gen_font.py`로 헤더(`src/font8x16.h`)로 변환해 넣었다.

### 제안 (확인 필요, 기본 꺼짐)
- 눈 위치 전송: UDP, 데이터그램 1개 = 샘플 1개, UTF-8 JSON `{"t": 초, "eye": [x, y, z], "valid": true}`,
  기본 `127.0.0.1:47800`, 최신 것만 사용, 응답 없음. `--eye-source udp`로 켠다. 시험 송신기 `tools/send_eye_udp.py`로
  60 Hz 송신, 0.4~0.5초 invalid 구간, 범위 초과(±0.4 m) 입력을 넣어 확인했다: 눈 x는 ±0.25 m 안에 머물렀고, invalid 구간(0.4초) 동안 눈 위치가 한 값으로 유지되고 tracking 플래그가 바로 내려갔다.
- 통계 내보내기: 같은 형식의 JSON을 프레임마다 UDP로 보내는 `--stats-udp host:port`(제안), 파일로는 `--stats-jsonl`.

### 아직 안 한 것 / 한계
- 맵 쪽 경량 변형(`variants/vv_100k_sh0_ft.ply` 등)은 작업 시점에 아직 없어서 전부 `scene_full.ply`(SH 3차로 학습된 맵의 DC만)로 검증했다.
  변형이 나오면 같은 명령으로 pack·비교만 다시 돌리면 된다.
- 키보드·마우스 조작은 사람이 직접 눌러 보지 않았다(포커스를 뺏지 않기 위해). mock 로직은 `--selftest`의 합성 입력으로만 확인했다.
- 전체 화면, 보드(Adreno) 동작, `mediump` 정밀도, fill-rate는 미확인(C2·C3).
- 안전장치는 기본형이다: 경계 앞 3 cm(TBD) 구간에서 위치가 압축된다(면 위의 입력 0.000 → 0.007). 재획득 시 위치가 튀는 것을 막는 평활화는 없다.
- 가상 물체 depth 합성, object id별 변환, 비동기 재정렬은 C4(지금은 object id를 읽어 두기만 한다).

### 열린 질문
1. 눈 위치 전송 방식(UDP + JSON, 포트 47800, 로컬호스트)으로 확정해도 되는가? `t`의 기준 시계는 무엇으로 할까?
2. 8비트 블렌딩 한계(평균 약 0.9 단계, 과노출 영역에서 최대 약 90 단계)를 그대로 둘지, RGB10_A2 타깃(FBO + blit 1회 추가,
   ES 3.0 core)을 C3에서 fps와 함께 재 볼지, 아니면 맵 쪽에서 색을 [0,1]로 제한해 학습할지.
3. quad 기본 범위 √8σ의 절단(평균 0.19 단계)은 받아들일 수준인가? `opacity_aware_extent` 기본 켜짐은 괜찮은가?
4. `eye.soft_stop_margin_m`(3 cm), `eye.timeout_s`(0.5 s) 값과, tracking 재획득 시 평활화가 필요한지.


## 2026-11-13 (2) — C1 리뷰 반영

리뷰어 3명의 지적 14건(전체 화면 해상도는 두 명이 같은 내용을 지적 → 서로 다른 것은 13건)을 하나씩 직접 재현하거나 다시 유도한 뒤 고쳤다.
설계 원칙은 바꾸지 않았다. 원칙과 관련된 우려는 맨 아래 "열린 질문"으로 넘겼다.
재현은 데스크톱의 숨긴 창/오프스크린, 그리고 화면에 보이지 않는 Xvfb(Mesa llvmpipe, ES 3.0)에서 했다.
실제 화면에 창을 띄운 것은 한 번뿐이다(320×180, 포커스 없음, 1.0초: 창 표면의 alpha 요청을 바꾼 뒤 NVIDIA 창 경로 확인용).

### 지적별 처리
1. **"고정 순서 = 학습 때의 순서"라는 주장(LOG, 보고)** — 사실 확인, 문구 정정.
   - 확인: `scene_meta.json`에 촬영 카메라가 25~75° 내려다보았다고 적혀 있다. 리뷰어의 `out/review_math/sort_axis.py`를 다시 돌려 같은 수치를 얻었다:
     같은 2D splat에서 정렬 키만 바꿨을 때 "눈→장면 중심 축 깊이" 순서와 화면 z 순서의 차이는 35.6~41.2 dB이고,
     5곳 중 4곳에서 그 순서는 화면 z보다 거리 순서에 더 가깝다. 높은 눈 위치 2곳에서는 픽셀의 22~24 %가 2단계 넘게 다르다.
   - 조치: 위 측정 3의 문구를 "gsplat에 같은 off-axis 카메라를 주었을 때의 순서와 같다"로 고쳤다. 원칙 5는 그대로다.
     이 맵이 정렬 축에 35~41 dB 수준으로 민감하다는 점은 맵 쪽에서 실제 held-out 사진으로 판단할 일이라 질문으로 넘겼다.
2. **8비트 잔차를 "매 블렌딩 8비트 반올림"으로 설명한 것** — 사실 확인, 문구 정정(렌더러 변경 없음).
   - 확인: 같은 바이너리·같은 장면을 llvmpipe로 렌더해 gsplat과 비교했다. PSNR은 44.5~47.9 dB로 NVIDIA(44.4~47.6)와 같은 수준이지만
     부호 있는 평균은 NVIDIA −0.19~−0.31, llvmpipe +0.02~+0.08이고, 두 드라이버의 영상은 픽셀의 41~70 %에서 서로 다르다(평균 0.30~0.50, 최대 8~10).
     이상적인 반올림만이 원인이라면 두 드라이버의 영상이 같아야 한다. 리뷰어의 float64 합성기 결과(이상적 반올림 모델은 픽셀의 52.5 %만 1단계 안에서 맞음)와도 일치한다.
   - 창 백버퍼와 FBO가 최대 1단계 다른 것(이전 "원인 미확인")도 같은 종류로 보인다: llvmpipe에서도 똑같이 최대 1단계(픽셀의 0.2 %), NVIDIA는 0.01 %.
     표면 형식에 따라 블렌더 경로가 다르기 때문으로 추정하며, 확정하지는 않았다.
   - 조치: 측정 2의 해석 3을 "드라이버의 고정소수점 블렌딩 정밀도"로 고쳤다. `compare_gsplat.py` 표에 부호 있는 평균(GL − gsplat) 열을 넣었다.
     C2/C3에서는 보드에서 같은 5곳을 `--batch`로 렌더해 데스크톱 gsplat 기준 영상과 비교(PSNR, 부호 있는 평균)한 뒤 RGBA8 / RGB10_A2 / 맵 쪽 색 제한을 정한다(README에 절차 기록).
3. **SH 1차 검사가 gsplat의 SH 평가와 비교하지 않음(`tools/compare_gsplat.py`)** — 사실, 수정.
   - 기준 영상을 `gslib.render(P, w2c, K, W, H, sh_degree=0|1)`로 바꿔 gsplat이 SH를 직접 평가하게 했다([0,1] clamp 기준 색도 `gsplat.spherical_harmonics`로 계산).
   - 기울인 창 검사를 스크립트에 추가했다: 같은 PLY를 yaw 17° / tilt 23° / roll 6°로 돌린 합성 창으로 다시 pack해 눈 위치 3곳에서 비교한다
     (PLY에 1차 계수가 있으면 SH 1차로). 전달된 `map_from_screen`은 축 치환이라 회전 코드를 거의 시험하지 못하기 때문이다.
   - 결과: 아래 "다시 잰 수치". 셰이더의 SH 식과 회전 코드는 맞다.
4. **전체 화면이 `screen.resolution_px`가 아니라 모니터의 현재 모드로 렌더됨(`main.cpp`, `platform_sdl.cpp`)** — 사실(major), 수정.
   - 재현: Xvfb 1920×1080에서 `--fullscreen` → `1920x1080 render`(목표 720p의 2.25배 픽셀), 경고 없음.
   - 수정: 전체 화면은 항상 `screen.resolution_px`로 렌더한다. 디스플레이 모드가 다르면 FBO에 그려 한 번의 blit으로 화면에 맞추고 경고를 낸다(HUD에도 표시).
     `--fullscreen-mode-switch`(`display.fullscreen_mode_switch`)를 주면 `screen.resolution_px`에 가장 가까운 디스플레이 모드로 바꿔 1:1로 내보낸다(blit 없음, 실패하면 스케일 경로).
     drawable 크기가 실행 중 바뀌면(`SDL_WINDOWEVENT_SIZE_CHANGED`) 다시 읽는다. 요약 JSON에 `size`(렌더)와 `drawable`을 모두 적는다.
   - 확인: Xvfb 1920×1080에서 1280×720 렌더 + 경고, 루트 창을 캡처해 보니 화면 전체가 채워지고 렌더 타깃을 확대한 것과 최대 1단계 차이.
     Xvfb 1280×720에서는 FBO 없이 직접 렌더. 모드 전환 경로는 Xvfb가 모드를 하나만 제공해 폴백(스케일)만 확인했다 → 실제 전환은 보드에서 확인해야 한다.
5. **포화된 32비트 타이머 쿼리 값(4294.967 ms)이 GPU 시간으로 들어감(`stats.cpp`)** — 사실, 수정.
   - 재현: llvmpipe 12프레임 실행에서 프레임 0의 gpu_ms = 4294.967, `mean_gpu_ms` 371.6(중앙값 15.1).
   - 수정: 결과가 0xFFFFFFFF ns이면 무효(−1)로 처리. 요약은 프레임 수와 상관없이 프레임 0의 GPU 시간을 쓰지 않고, 짧은 실행에서도 첫 프레임을 워밍업으로 뺀다.
   - 확인: 같은 실행에서 프레임 0 = −1, `mean_gpu_ms` 14.6 / 중앙값 14.3.
6. **로더가 헤더의 Gaussian 개수를 검사하지 않아 손상 파일에서 예외로 죽음(`scene.cpp`)** — 사실, 수정.
   - 재현: count = 2^40 → `std::bad_alloc`, 2^62 → `std::length_error`(둘 다 abort).
   - 수정: 할당 전에 count를 검사한다(상한 2^24 = 16,777,216개, 그리고 파일 크기 / 13바이트 이하). 섹션의 offset + bytes가 파일 크기 안인지 확인,
     화면 크기와 `map_from_screen`이 유한한지 확인, `Scene::load` 전체를 try/catch로 감쌌다. 쓸 수 없는 eye volume(비유한, min ≥ max, z min ≤ 0)은 무효로 표시하고 경고한다.
   - 확인: count 2^40 / 2^62 / 17,000,000 / 0 / +1, NaN 화면 크기, NaN 행렬 모두 한 줄 오류와 exit 2.
7. **device profile에 dev 장면의 화면 수치 사본이 있어 새 맵의 값을 덮어씀(`device_profile.yaml`)** — 사실, 수정.
   - 수정: `screen.width_m / height_m / resolution_px`를 `null`로 바꿨다. 이제 `scene_meta.json`이 유일한 출처이고, 프로필 값은 실제 장치를 재서 채울 때만 쓴다(채우면 pack과 실행 때 우선하며 다르면 경고).
   - 확인: 화면 0.40×0.25 m, 800×500인 합성 meta를 기본 프로필로 pack → 헤더 0.4 / 0.25 / 800×500, 출처 `scene_meta`. `out/scene_full.gsw`는 새 프로필로 다시 pack했고 섹션 내용은 이전과 비트 단위로 같다.
8. **UDP 눈 메시지 파서가 부분 문자열 검색이라 유효한 JSON을 버림, `t`를 쓰지도 기록하지도 않음(`eye_input.cpp`)** — 사실, 수정.
   - 수정: 작은 JSON 리더로 교체했다(공백·줄바꿈·키 순서 자유, 최상위 키만 사용, 중첩 값과 모르는 키는 건너뜀). `valid: false`이면 `eye`가 `null`이거나 없어도 invalid 샘플로 처리한다.
     `t`는 `EyeState.sample_t` → CSV의 `eye_t` 열과 JSON의 `eye_t` 필드로 기록한다(렌더에 쓰인 눈 위치가 나온 샘플의 송신 시각, 없으면 −1). README의 전송 제안에 허용 형식을 적었다.
   - 확인(100 Hz 송신, 단계마다 0.6초): 들여쓴 JSON과 `meta` 안에 `"eye"`가 있는 메시지 모두 반영(tracking 1.00). `eye: null, valid: false`는 위치 유지 + tracking 즉시 0.00.
     범위 밖 입력은 (0.25, 0.35, 0.30)에서 정지, 잘린 JSON은 bad로 세고 위치 유지 후 timeout으로 tracking 해제. `eye_t` 기준 지연 중앙값 5 ms(10 ms 간격 송신).
9. **원칙 10 안전장치가 메시지 없이 꺼지거나 우회됨(`main.cpp`, `eye_input.cpp`, `pack.py`)** — 사실, 수정.
   - (a) `eye_volume_max` 없는 meta: `pack.py`가 오류로 멈춘다(`--allow-no-eye-volume`을 줘야 pack). 그렇게 만든 파일을 열면 렌더러가 시작할 때 경고하고 HUD에 `EYE LIMIT OFF`를 띄운다.
   - (b) min/max가 뒤집힌 volume: `pack.py`가 항상 오류로 거부한다(z min ≤ 0도). 손상된 헤더로 들어오면 로더가 무효로 표시하고 같은 경고를 낸다(이전처럼 눈이 한 점에 고정되지 않는다).
   - (c) 시작/기본 눈 위치: `EyeSafety` 생성자에서 샘플과 같은 soft stop을 거친다. `--eye-source udp --eye 0.9 0.9 0.2`(데이터그램 없음) → 이전 (0.9, 0.9, 0.2), 지금 (0.25, 0.35, 0.30) + limited = 1 + 경고.
10. **`pack.py`가 Gaussian 데이터와 화면 값을 검사하지 않음** — 사실, 수정.
    - 비유한 값(위치·scale·회전·opacity·SH, 영 쿼터니언 포함)이 있는 Gaussian은 개수와 첫 인덱스를 알리고 거부한다. `--drop-nonfinite`를 주면 제거하고 개수를 보고한다.
      빈 PLY, 속성 누락, 3의 배수가 아닌 `f_rest`, 깨진 PLY, 음수 화면 크기, 0 해상도는 한 줄 오류(exit 2)로 끝난다.
    - 화면 평면 앞(z > 0)에 있는 Gaussian 수를 경고로 알린다(리뷰어 관찰: scene_full 13.7 %, 최대 7 cm 앞. scene_100k_sh0은 0.4 %).
11. **`--bench`의 눈 경로가 벽시계 시간 기준(`main.cpp`)** — 사실, 수정.
    - 재현: `--bench 120`이 0.027초 만에 끝나 눈 x가 0~7 mm만 움직였다(사실상 정지한 눈).
    - 수정: bench 경로를 프레임 번호로 진행한다(좌우 → 앞뒤(z 스윕) → 수직 상승, 각 1/3). `--trajectory bench --frames N`으로 같은 경로를 실제 창/전체 화면 경로(swap, vsync, blit 포함)에서도 돌릴 수 있다.
    - 확인: NVIDIA 숨긴 창(0.027초), llvmpipe 숨긴 창(3.9초), llvmpipe 전체 화면(4.0초) 세 실행의 프레임별 눈 위치가 완전히 같다(차이 0). x ±0.243, y 0.007~0.343, z 0.307~0.593을 지난다.
12. **실시간 통계 내보내기가 GPU 타이머 결과를 기다림(`stats.cpp`)** — 코드상 사실, 수정.
    - 수정: live 싱크(UDP, 표준출력 JSONL)는 그 프레임에 바로 내보내고, `gpu_ms`는 가장 최근에 끝난 측정값, `gpu_frame`은 그 값이 속한 프레임 번호다.
      파일 싱크(CSV, JSONL 파일)만 프레임 순서와 "그 프레임의 GPU 시간"을 유지한다(최대 16프레임 대기).
    - 확인: `--selftest`에 "GPU 결과가 없어도 live 싱크는 즉시, 파일 싱크는 순서 유지" 검사를 넣었다. 실제 vsync 창에서의 지연은 재지 못했다(llvmpipe와 `glFinish` 경로는 결과가 같은 프레임에 온다).
13. **명령행·batch 입력을 검사하지 않음(`main.cpp`)** — 사실, 수정.
    - `--eye nan|abc|inf`, `--size 12x 34`, 숫자가 아닌 `--set` 값은 오류(exit 2). 모르는 `--set` 키는 오류, 프로필 파일의 모르는 키는 경고.
      batch 파일의 잘못된 줄은 줄 번호와 함께 알리고 아무것도 렌더하지 않은 채 exit 2(빈 줄과 `#` 주석 줄은 허용).

### 리뷰어의 "결함은 아님" 관찰 중 반영한 것
- 창 표면에 alpha 비트를 요청하지 않고, 화면에 내보내는 프레임은 alpha 1로 지운다(alpha를 반영하는 compositor/KMS plane에서 영상이 비쳐 보이는 것을 막는다). 블렌딩은 dst alpha를 읽지 않으므로 색은 그대로다.
- `opacity_aware_extent`가 "영상을 바꾸지 않는다"는 표현을 README에서 고쳤다: 잃는 영역은 없지만 반올림 차이로 픽셀의 약 1 %가 최대 3단계 달라진다(리뷰어 측정).
- `hud.cpp`의 int→float 경고 제거(`-Wall -Wextra -Wpedantic -Wconversion -Wshadow`로 경고 0).

### 다시 잰 수치 (수정 후, 1280×720, 기본 경로 = quad √8σ + RGBA8 + 고정 정렬)
gsplat 쪽은 이제 SH를 직접 평가한다. `scene_full.ply`의 GL 영상과 gsplat 영상은 수정 전과 비트 단위로 같다(수치 변화 없음).
경량 변형이 도착해(22:12) 함께 돌렸다. `scene_*_sh0.ply`가 SH 0차 렌더러용이다.

| 맵 | SH | gsplat과의 PSNR [dB] (5곳) | 평균 절대차 | 부호 있는 평균 (GL − gsplat) | 최대 | 기울인 창: 기본 경로 / 3.33σ + RGBA16F [dB] |
|---|---|---|---|---|---|---|
| scene_full (421,082) | 0 | 44.38~47.63 | 0.53~0.95 | −0.19~−0.31 | 36~92 | 44.0~46.1 / 61.3~62.5 (SH 1차) |
| scene_full (421,082) | 1 | 44.24~47.62 | 0.53~0.95 | −0.18~−0.30 | 41~98 | — |
| scene_100k_sh0 (100,000) | 0 | 43.95~46.99 | 0.56~0.92 | −0.19~−0.29 | 37~97 | 43.45~46.0 / 60.8~62.1 (SH 0차) |
| scene_100k_sh1 (100,000) | 1 | 43.78~46.98 | 0.56~0.93 | −0.19~−0.29 | 38~108 | 43.3~45.8 / 60.8~62.1 (SH 1차) |
| scene_300k_sh0 (300,000) | 0 | 43.70~46.71 | 0.58~0.95 | −0.18~−0.30 | 33~96 | 43.15~45.6 / 61.0~62.1 (SH 0차) |

- 차이 원인 분리 패스(scene_full, center): 3.33σ + RGBA16F 61.55 dB, √8σ + RGBA16F 52.89 dB, 색 clamp 45.74 dB, RGB10_A2 47.79 dB — 이전과 같다.
- 고정 정렬 대 매 프레임 정렬: 화면 z 재정렬은 네 맵 모두 5곳에서 비트 단위로 동일. 거리 순서는 고정 순서와 33.8~38.9 dB(scene_full), 34.3~38.3 dB(100k_sh0),
  34.4~38.4 dB(100k_sh1), 34.0~37.9 dB(300k_sh0). CPU 정렬 시간(100k): z 0.95~3.2 ms, 거리 5.2~7.4 ms.
- 영상(`out/c1_compare*/…_vs_gsplat.png`, `tilt_*_vs_gsplat.png`, `*_fixed_vs_dist.png`)을 직접 확인했다: 책상 장면이 양쪽에서 같고,
  차이는 밝은 종이·쟁반(1.0 초과 색)과 물체 가장자리에 모여 있다. 기울인 창에서도 같은 장면이 양쪽에 같게 나온다.
- 데스크톱 bench(GPU가 한가한 상태, 숨긴 창 + FBO + `glFinish`, 프레임 번호 기준 경로 300프레임): 100k 0.23 ms/프레임(GPU 0.20 ms),
  300k 0.35 ms(0.33 ms), 421k 0.39 ms(0.37 ms). 이전 측정(4.3 ms)은 학습 작업과 GPU를 나눠 쓰던 때의 값이다. 보드 성능과는 무관한 참고값이다.

### 아직 확인하지 못한 것
- `--fullscreen-mode-switch`의 실제 모드 전환(여러 모드를 가진 디스플레이 필요 → 보드에서). 사용자의 실제 화면에서는 전체 화면을 띄우지 않았다.
- 창 크기 변경 이벤트 처리(`SIZE_CHANGED`)는 코드만 있고 실행해 보지 않았다.
- vsync 창 경로에서 live 통계의 `gpu_frame` 지연 값.
- Adreno에서의 8비트 블렌딩 오프셋, NaN 처리, fill-rate — 전부 C2/C3.

### 열린 질문 (추가)
5. 정렬 축: 이 맵은 정렬 축에 35~41 dB 수준으로 민감하다(높은/옆쪽 눈 위치에서 가장 크다). 화면 법선 고정 정렬(원칙 5)의 화질을
   맵 쪽에서 실제 held-out 사진(또는 `*_sh0` 변형)으로 평가해 줄 수 있는가? 원칙 5는 바꾸지 않았다.
6. 임시 window anchor에서 scene_full의 13.7 %(scene_100k_sh0은 0.4 %)가 화면 평면 앞(z > 0, 최대 7 cm)에 있다. 원칙 3은 장면이 z < 0이라고 한다. 의도한 것인가?
7. 보드에서 전체 화면을 720p로 내보내는 방법: HDMI 모드를 1280×720으로 두는 것(1:1)과 1080p 모드에 스케일 blit 중 어느 쪽을 기준으로 C3를 잴까?
8. `pack.py`의 기본 동작: 비유한 Gaussian은 거부(`--drop-nonfinite`로 제거), `eye_volume_max` 없음은 거부(`--allow-no-eye-volume`로 허용). 이 기본값이 괜찮은가?

## 2026-11-16 — C2: 보드에서 첫 실행 (headless)
- 보드에는 cmake·GLES 헤더·libsdl2-dev가 없고 인터넷도 안 나간다(핫스팟 NAT 미통과). 보드에 아무것도 설치하지 않고, 데스크탑 docker(`cross/Dockerfile`, `gswin-cross:22.04`, aarch64 교차 컴파일러 + arm64 dev 패키지)에서 교차 빌드해 `scp`로 복사했다: `build_arm64/gs_window_renderer` → 보드 `~/gs_window/renderer/`.
- SDL2 경로는 보드에서 죽는다: `SDL_VIDEODRIVER=offscreen`은 컨텍스트 생성 중 `libGLESv2_adreno` 안에서 segfault, `wayland`는 weston이 떠 있지 않아(HDMI 미연결로 `weston-autostart` 실패) 실패, `kmsdrm`은 SDL 빌드에 없음.
- `cross/probe/egl_probe.c`로 확인: `EGL_DEFAULT_DISPLAY` 초기화 실패, surfaceless 플랫폼은 llvmpipe(소프트웨어), device 플랫폼은 segfault, **GBM 플랫폼(`/dev/dri/card0`)만 Adreno 643 / OpenGL ES 3.2 컨텍스트**를 준다. `/dev/kgsl-3d0`은 video 그룹(ubuntu 포함), `renderD128`은 render 그룹(ubuntu 미포함)이지만 GBM 경로에는 필요 없었다.
- 추가한 코드: `src/platform_egl.cpp`(EGL + GBM headless, hidden 실행 전용), `src/platform.cpp`(`GSW_PLATFORM=sdl|egl` 선택), `main.cpp`에 SIGSEGV backtrace 핸들러. 데스크탑 빌드는 출력이 바이트 단위로 동일.
- 보드 확인: `--selftest` 통과. GL: Adreno (TM) 643, ES 3.2, `EXT_disjoint_timer_query`·`EXT_color_buffer_float` 있음, MAX_TEXTURE_SIZE 16384.
- 영상 일치(scene_100k_sh0, 눈 위치 5곳, `out/c2_board/`): 보드 vs 데스크탑 GL 49.6~51.1 dB(최대 차이 8/255, 평균 +0.25~0.36 밝음), 보드 vs gsplat 43.9~46.2 dB(데스크탑 GL vs gsplat 43.8~46.0과 같은 수준).
- offscreen fps(1280×720 FBO, 프레임마다 glFinish, bench 궤적 300프레임; 화면 출력·vsync 없음):

| Gaussian | quad ±√8σ: frame ms / fps | quad ±√5σ: frame ms / fps |
|---:|---:|---:|
| 50k | 11.6 / 86 | 9.1 / 109 |
| 100k | 15.1 / 66 | 11.9 / 84 |
| 200k | 8.7 / 114 | 16.9 / 59 |
| 300k | 10.4 / 96 | 9.2 / 109 |

  개수와 시간이 비례하지 않는 것은 GPU 주파수 조절기(`msm-adreno-tz`, 315~812 MHz) 때문이다: 100k는 315 MHz, 300k는 812 MHz에서 돌았고 900프레임 3회 반복에서 재현됐다(100k 15.2 ms, 300k 10.4~10.7 ms). 즉 이 표는 "조절기가 고른 주파수에서의 값"이고, 모든 조합이 59 fps 이상이다. 주파수를 고정해 재려면 root로 sysfs를 써야 한다(승인 필요).
- 아직 못 한 것: 실제 화면 경로(HDMI 출력, swap, vsync). 보드에 모니터가 연결돼 있지 않다. KMS 출력 플랫폼도 미구현.

## 2026-11-16 — C3: 실제 화면 경로 (HDMI, KMS 직접 출력)
- HDMI 연결 후에도 보드 기본 weston 세션은 뜨지 않는다(`/tmp/.X11-unix` 없음 → xwayland 바인드 실패 → 시작 시간 초과 후 SEGV). weston을 고치지 않고 `platform_egl.cpp`에 **KMS scan-out**을 추가했다: GBM surface를 EGL window로 쓰고 swap마다 front buffer를 page flip(vblank 동기, 항상 vsync). `--fullscreen --fullscreen-mode-switch`면 `screen.resolution_px`에 가장 가까운 모드(1280×720@60)로 1:1 출력, 아니면 모니터 기본 모드에 스케일 blit. 종료 시 이전 CRTC 복원, SIGINT/SIGTERM 처리. 입력(키보드)은 없다.
- 교차 빌드 이미지에 `libgbm-dev:arm64`, `libdrm-dev:arm64` 추가. 보드에는 설치한 것 없음(런타임 `libgbm.so.1`, `libdrm.so.2`는 원래 있음).
- 데스크탑 핫스팟(mt7925e AP 모드)이 몇 분 뒤 멈추고 재접속도 거절돼, 새 바이너리는 시리얼 콘솔로 보냈다(gzip + base64, sha256 일치). 장면 파일은 그 전에 scp로 복사돼 있었다.
- 실제 화면 fps (1280×720@60 Hz 1:1, vsync, bench 궤적 600프레임, HUD 없음, SH0 장면):

| Gaussian | quad | 평균 frame ms | 중앙값 | p95 | GPU ms | fps |
|---:|---|---:|---:|---:|---:|---:|
| 50k | ±√8σ | 16.6 | 16.6 | 17.6 | 8.3 | 60.2 |
| 50k | ±√5σ | 16.6 | 16.6 | 17.7 | 5.8 | 60.3 |
| 100k | ±√8σ | 22.7 | 16.7 | 34.4 | 10.3 | 44.0 |
| 100k | ±√5σ | 16.6 | 16.6 | 17.7 | 7.4 | 60.2 |
| 200k | ±√8σ | 33.3 | 33.3 | 34.5 | 13.2 | 30.1 |
| 200k | ±√5σ | 32.2 | 33.2 | 34.7 | 9.9 | 31.1 |
| 300k | ±√8σ | 33.2 | 33.3 | 34.4 | 15.7 | 30.1 |
| 300k | ±√5σ | 33.3 | 33.3 | 34.5 | 12.4 | 30.1 |

- 해석: 모든 조합이 30 fps 이상(관문 통과). 20만·30만 개는 한 프레임이 16.7 ms를 넘겨 vblank 2번에 1장(30 fps)으로 고정된다. GPU 시간이 offscreen 측정(30만 개 6.2 ms @ 812 MHz)보다 긴 것은 vsync로 쉬는 시간이 생겨 조절기(`msm-adreno-tz`)가 GPU를 낮은 주파수에 두기 때문으로 보인다(이번 실행의 주파수는 읽지 않았다). 조절기를 performance로 두면 30만 개도 60 fps가 가능할 수 있으나 root 권한이 필요해 하지 않았다.
- 화면에 실제로 그림이 제대로 나왔는지는 여기서 볼 수 없다(사용자 육안 확인 필요).
- 네트워크 변경(11/16, 사용자 승인): **보드가 핫스팟 `gswin-board`(프로필 `gswin-board-ap`, 10.42.0.1)를 열고 데스크탑 `wlp132s0`이 붙는다**(프로필 `gswin-board`, never-default). 보드 AP의 기본 PMF 설정에서는 4-way handshake가 "IE in 3/4 msg does not match"로 실패해 `wifi-sec.pmf 1`(끔), rsn/ccmp로 고정했다. `~/.ssh/config`의 `rubikpi`는 10.42.0.1.
- GPU 주파수 실측(화면 출력 중, 읽기 전용): 30만 개(30 fps)와 10만 개(41 fps) 모두 **315 MHz(최저)에 머물고 busy 45~70 %**. 조절기 `msm-adreno-tz`는 busy가 100 %에 가깝지 않으니 주파수를 올리지 않는다. `available_governors`에는 `msm-adreno-tz`만 있어 governor 교체가 아니라 `devfreq/min_freq`를 올리는 방식이 필요하다(root).

## 2026-11-16 — 미팅 전 준비 3건
- **보드 UDP 눈 위치 수신**: 데스크탑 → 보드(Wi-Fi, `eye.udp_bind=0.0.0.0`) 60 Hz 8초: 480개 중 475개 수신, 화면 60.2 fps 유지. 1초 dropout(valid=false) 동안 눈 위치 고정·tracking 플래그 해제 확인. 보드 안에서 30 Hz 송신(`send_eye_udp.py`, 127.0.0.1): 150개 전부 수신, 60.1 fps. CSV: `out/c2_board/udp_net.csv`.
  - 발견: dropout이 끝나면 눈 위치가 한 프레임에 새 값으로 뛴다(시험에서 20 cm). 재획득 때 화면이 튄다 → 통합 4단계(필터/속도 제한)에서 처리 필요.
  - 보드 시계는 NTP가 없어 실제와 4일 어긋나 있다. `t`로 지연을 재려면 같은 보드의 단조 시계를 쓰는 편이 낫다.
- **quad 크기 비교**(보드 렌더, scene_100k_sh0, 눈 위치 5곳, `out/c2_board/extent_compare.json`): ±√5σ vs ±√8σ 40.1~41.2 dB, 평균 0.2~0.5/255 어두워짐, 10/255 이상 어두워진 픽셀 0.8~1.5 %(물체 윤곽과 검은 매트). gsplat 대비는 43.9~46.2 → 39.2~40.1 dB. 정지 영상에서는 거의 구별되지 않는다(`extent_center.jpg`, `extent_center_zoom.jpg`). 움직일 때의 차이는 모니터에서 육안 확인 필요(`./run_demo.sh ab`).
- **실행 스크립트** `tools/run_demo.sh`(보드 `~/gs_window/renderer/run_demo.sh`): `demo`(기본, 궤적 반복) / `lr|fb|rise` / `udp` / `local` / `ab [초]` / `fps [프레임]`, 환경변수 `SCENE`, `QUAD`, `HUD`. 보드에서 각 모드 시험: fps·ab 정상, demo는 한 주기(30초)를 넘겨 1,830프레임 60 fps 후 SIGINT로 정상 종료, 없는 장면은 오류 메시지.

## 2026-11-16 — 관람자 화면 (빔 프로젝터용)
- 구성(사용자 결정): 보드 HDMI → 체험자용 모니터, 노트북 → 빔 프로젝터. 노트북은 브라우저만 쓴다.
- `tools/audience/audience_server.py`(표준 라이브러리만): 렌더러의 `--stats-udp 127.0.0.1:47811`을 받아 눈 위치를 SSE(`/events`)로 중계하고, 페이지(`/`), 장면(`/scene_<이름>_sh0.bin`), 화면·눈 범위 정보(`/meta.json`)를 포트 8080으로 제공한다. 보드 `~/gs_window/audience/`.
- `tools/audience/audience.html`: WebGL2로 맵을 바깥에서 본 그림 + 체험자 눈(주황), 창문 사각형(노랑), 시야 선(하늘색), 눈 범위 상자(회색), 최근 눈 궤적, 오른쪽 아래 "체험자가 보는 화면"(같은 off-axis 식으로 그린 작은 화면). 상태 표시: 추적 중 / 범위 끝 / 추적 끊김 / 렌더러 대기. 키: 1·2·3 시점, I 작은 화면, F 전체 화면. `?scene=300k`로 장면 선택. 외부 자원 없음(인터넷 불필요).
- `run_demo.sh`가 렌더러에 `--stats-udp`를 붙이고 서버를 자동으로 띄운다(`AUDIENCE=0`으로 끔). 서버는 별도 세션(`setsid`)이라 데모를 Ctrl+C로 끝내도 남는다.
- 확인: 데스크탑 headless Chrome(소프트웨어 렌더)으로 `http://10.42.0.1:8080/` 접속, 보드 렌더러(HDMI 출력 중, 60 fps)에서 오는 눈 위치가 화면에 반영됨(`out/c2_board/audience_view.png`, 캡처 도구 `tools/test/cdp_shot.py`). 보드 렌더러 fps는 서버를 켠 상태에서도 60 유지. 장면 다운로드 10만 개 2.4초.
- 확인 못 한 것: 실제 노트북(Windows) 브라우저와 프로젝터에서의 속도·가독성. 데스크탑에서는 보드 → 데스크탑 UDP 직접 수신이 0개였다(원인 미확인, 방화벽 추정) — 그래서 노트북이 받는 쪽이 아니라 보드에 접속하는 쪽(HTTP)으로 설계했다.
- 검토(에이전트 2개: 서버·실행 스크립트 / 페이지) 결과 11건, 좌표·투영 계산 오류는 없음. 고친 것:
  - 서버: UDP·HTTP 포트를 시작 때 함께 열고 실패하면 메시지와 함께 종료(전에는 UDP 실패가 로그에만 남고 페이지가 계속 "대기 중"), 잘못된 요청에서 traceback 제거, 새 접속에 오래된 샘플을 다시 보내지 않음, 1초마다 heartbeat 이벤트, `audience.pid` 기록.
  - `run_demo.sh`: 서버 실행 여부를 프로세스 이름이 아니라 포트 응답으로 판단, 시작 실패 시 로그 끝을 출력, `AUDIENCE=restart`, stderr 필터가 Ctrl+C에 먼저 죽지 않게(`trap '' INT`, `--line-buffered`). 검토 뒤 시험에서 추가로 발견: 서버를 처음 띄울 때 호출한 쪽의 stdout 파이프를 잡고 있어 ssh 파이프로 부르면 끝나지 않던 것 → subshell 자체에 리다이렉트 + `exec`.
  - 페이지: WebGL context를 잃으면 자동으로 다시 불러옴, 같은 frame 번호의 재전송은 live로 치지 않음, heartbeat가 3초 끊기면 "보드 연결 끊김" 표시 후 재접속(첫 구현은 재접속 때 타이머를 되돌려 표시가 안 나왔다 → 수정), 굵은 선 간격 1 px, 페이지의 창문 위치와 렌더러의 눈 좌표가 5 mm 넘게 다르면 경고.
  - 고치지 않은 것(운영으로 처리): 노트북 화면 꺼짐·절전 — http 페이지라 Wake Lock을 쓸 수 없다. 데모 때 노트북의 화면 끄기·절전을 "안 함"으로 둔다.
- 고친 뒤 시험(보드 서버 + 데스크탑 headless Chrome, `tools/test/cdp_states.py`): 대기 → 서버 종료 4초 뒤 "보드 연결 끊김" → 서버 재시작 뒤 "렌더러 대기 중" → 렌더러 시작 뒤 "추적 중". 두 번째 서버 실행은 "Address already in use" 메시지로 종료, 잘못된 요청 후 로그에 traceback 0건, ssh 파이프로 부른 `run_demo.sh`가 정상 종료.
