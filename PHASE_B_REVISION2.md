# [Phase B 추가 수정] 프로젝트 계획서 반영

(사용자가 2026-11-13에 전달한 원문. PHASE_B_REVISION.md 다음에 받았다.)

앞선 수정 지시의 5번(바닥), 8번(보드 렌더러)과 기존 B4(학습)를 아래로 대체한다.

## 배경
- 보드(Rubik Pi 3)에서 NPU가 얼굴·손 추적, CPU가 눈 위치·frustum·광선 선택, GPU가 3DGS 렌더링과 가상 물체 depth 합성을 맡는다. 목표 30fps.
- 렌더러는 WebGL 뷰어 개조가 1순위, 안 되면 OpenGL ES 직접 구현이다.
- 이 맵은 보기만 하는 용도가 아니다. (1) 가상 물체를 GS depth와 합성해 가림을 맞추고 (2) 물체를 손으로 집어 옮긴다(해당 Gaussian에 강체 변환).
- 경량화가 평가 항목이다: viewing-volume aware pruning 대 일반 opacity pruning, SH 3→1, fp16 속성.

## 학습과 변형 ("cap 50k~300k로 네 번 학습" 폐기)
1. 기준 모델 하나를 학습한다: SH degree 3, 30k iteration, Gaussian 수는 제한하지 않거나 넉넉히. `baseline.ply`로 보존한다.
2. 변형은 기준 모델에서 후처리로 만든다. 목표 개수는 300k / 200k / 100k / 50k.
   - opacity pruning
   - viewing-volume pruning: `eye_volume`에서 시점을 샘플링해 기여도가 낮은 Gaussian을 제거
   - SH 3 → 1 (단순 절단, 짧은 fine-tune 두 가지)
   - 속성 fp16
3. 평가는 카메라가 `eye_volume` 안에 있는 실제 프레임(take01에서 등록한 것)으로 한다. 변형별 Gaussian 수, PSNR, SSIM, 파일 크기를 표로 만든다.
4. 학습 때 MCMC cap을 거는 방식은 비교군으로 하나만 추가한다.

## depth 품질
- 렌더 depth를 정렬된 센서 depth(유효 픽셀만)와 비교해 물체 표면 오차 통계를 낸다.
- `eye_volume` 시점들의 depth 맵에서 공중에 뜬 조각(floater)을 찾아 보고한다.
- 바닥은 해석적 평면(z = 책상면)으로 대체한 변형을 만든다. 평면 식을 `scene_meta.json`에 넣는다. 가상 물체 받침, 충돌 proxy, 물체를 옮긴 자리의 구멍 메우기에 쓴다.

## 물체 분할
- `scene_objects`의 물체마다 Gaussian에 object id를 붙인다. metric 좌표 box로 시작하고, 경계가 지저분하면 2D 마스크 투표를 쓴다.
- 물체별 box(중심, 크기)를 `scene_meta.json`에 넣는다(광선 선택용).
- 사방에서 찍힌 물체 1~2개를 옮길 후보로 골라, 0.1m 옮긴 렌더에서 밑면·뒷면 구멍과 원래 자리의 흔적을 확인한다.
- 강체 회전에는 SH 회전이 필요하다. 옮길 물체는 SH degree 0으로 두거나 평행이동만 허용한다.
- 가상 물체를 숨길 자리 후보 2~3개를 계산한다: `eye_volume` 중앙에서는 가려지고 좌우 끝에서는 보이는 위치.

## export
- 렌더러가 읽는 형식(PLY, .splat 등)과 지원하는 SH 차수를 내게 물어라. 확정 전에는 표준 INRIA PLY로 낸다.
- classic rasterization으로 학습한다(antialiased 모드 끔).
- 데모 시점에서 픽셀당 평균 splat 수와 Gaussian 크기 분포를 변형별로 기록한다.
