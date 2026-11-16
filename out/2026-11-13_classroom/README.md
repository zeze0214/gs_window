# 2026-11-13_classroom: 3DGS 맵 (Phase B 결과물)

D455로 찍은 탁상 장면(take02)을 metric 태그 좌표계의 3DGS 맵으로 만든 결과입니다.
**상태: 임시.** crop box, 화면(window) 위치·크기, 눈 위치 범위는 팀 확정 전 임시값(TBD)이고, 정렬 기준(B3) 중 평면 RMS 1개가 문자 그대로는 미달입니다(아래 "알려진 한계").

## 파일

| 파일 | 내용 |
|---|---|
| `baseline.ply` | 기준 모델(SH 3, 30k step)을 crop한 것. 503,144개. 모든 변형의 출발점 |
| `scene_300k.ply` / `200k` / `100k` / `50k` | viewing-volume pruning + 3,000 step fine-tune, SH 3 |
| `scene_<N>k_sh1.ply`, `scene_<N>k_sh0.ply` | 같은 개수에서 SH 1 / SH 0으로 줄이고 fine-tune한 것 |
| `*_nofloor.ply` | 바닥(z < 5 mm) Gaussian을 뺀 것. 바닥은 `scene_meta.json`의 해석적 평면으로 그린다 |
| `scene_meta.json` | 좌표계, 스케일 근거, crop, 바닥 평면, 물체 box, 숨길 자리, window anchor, eye volume |
| `early/scene_50k.ply`, `early/scene_meta.json` | 보드에서 로딩·좌표계를 먼저 확인하기 위한 조기 전달본 |
| `variants/` | 평가한 변형 전부(pruning만 한 것, MCMC 비교군 포함) |
| `eval.json`, `eval.md` | 변형별 개수·PSNR·SSIM·파일 크기·overdraw |
| `depth_quality.json`, `interact.json`, `sweep/` | depth 비교·floater, 이동 테스트·숨길 자리, off-axis sweep 영상과 가장자리 왜곡 점검 |
| `crop_approval.png` | crop box 승인용 그림 |

모든 PLY는 표준 INRIA 3DGS PLY(float32)이고, 끝에 `object_id`(uchar, 0 = 없음) 속성 하나가 더 있습니다. 좌표는 metric 태그 좌표계 그대로이며 정규화하지 않았습니다. 렌더러용 변환(화면 좌표계 회전, 정렬, fp16 패킹)은 `renderer/pack.py`가 합니다.

## 좌표계와 스케일

- 원점 = AprilTag ID0 중심, +x = ID0→ID1(오른쪽), +y = 관람자에서 멀어지는 방향, +z = 위. 단위 m. 축은 태그 **중심** 4개로만 정했습니다.
- 스케일은 키보드 폭(430.2 mm) 기준입니다. 태그 변(73 mm) 기준보다 1.78 % 작습니다.

| 기준 | 태그 기준 대비 비율 | 비고 |
|---|---:|---|
| (a) 태그 변 73 mm | 1.000 | 변 16개 표준편차 0.34 mm |
| (b) 키보드 폭 430.2 mm | 0.982 | 눈으로 지정 1회(7장). **채택** |
| (c) 상자 120 × 92 × 30 mm | 폭 0.976 / 높이 0.997 / 깊이 1.041 | 독립 지정 3회 |
| 센서 depth | 0.975 | SfM 점 22만 개 |

- 채택한 스케일에서 PLY를 학습 코드와 독립적으로 다시 읽어 잰 값: 상자 121.2 × 92.6 × 30.3 mm, ID1 중심 오차 0.8 mm. 물체별 센서 depth / 맵 depth 비율은 0.992~1.006입니다.

## 변형 평가

현재 구성: window anchor y = −0.03 m(임시값), crop은 x −0.42~1.12, y −0.03~0.66, z −0.02~0.30 m입니다(11/16 사용자 확정: 오른쪽이 흐릿해도 넓은 쪽으로, VR 실험 후 품질이 부족하면 맵을 다시 딴다). crop 앞면이 화면 평면이라 화면 앞 Gaussian은 0개입니다. 이전 구성들의 표는 `prev_*/` 폴더에 있습니다.

평가 프레임은 take01(학습에 쓰지 않은 테이크)을 take02 모델에 등록한 것입니다. 임시 eye volume 안에 정확히 들어가는 실제 프레임은 **0장**이라, "실제 프레임" 열은 x·높이가 eye volume 안이고 화면 평면 앞쪽에 있는 181장(앉은 높이대 86, 그 위 95)으로 계산했습니다. "창문 시점" 열은 eye_volume_max에서 뽑은 눈 위치 40곳에서 기준 모델 렌더와 비교한 값입니다(실제 정답이 없는 시점).

**pruning 방식 비교 (fine-tune 없음, SH 3)**

| 개수 | 창문 시점 PSNR: viewing-volume | 창문 시점 PSNR: opacity | 실제 프레임 PSNR: viewing-volume | 실제 프레임 PSNR: opacity |
|---:|---:|---:|---:|---:|
| 503k (기준) | – | – | 24.18 | 24.18 |
| 300k | 60.0 (동일) | 33.4 | 22.96 | 23.65 |
| 200k | 49.4 | 20.9 | 22.80 | 20.53 |
| 100k | 35.1 | 17.0 | 22.01 | 15.88 |
| 50k | 27.7 | 14.7 | 19.77 | 13.32 |

- 창문 시점에서는 같은 개수에서 viewing-volume pruning이 항상 높습니다(13~28 dB 차이). 50.3만 개 중 5.6만 개는 eye_volume_max 어디서도 보이지 않습니다.
- 실제 프레임에서는 30만 개에서만 opacity pruning이 0.70 dB 높고, 20만 개 이하에서는 viewing-volume pruning이 높습니다.
- seated 범위만으로 시점을 샘플링하면 일어선 눈 위치의 창문 PSNR이 200k에서 48.6 → 45.3 dB, 100k에서 34.2 → 33.7 dB, 50k에서 26.9 → 26.5 dB가 됩니다.

**opacity 기준값별 프루닝 (11/15 실험, 직전 crop x −0.34~0.94 기준, `prev_crop_x-0.34_0.94/opacity_sweep.json`)**

| 제거 기준 | 남은 개수 | 실제 프레임 PSNR / SSIM | fine-tune 후 | 창문 시점 PSNR | fine-tune 후 | quad/px | PLY MB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 없음 (기준) | 479,919 (100.0 %) | 24.10 / 0.863 | – | – | – | 58.44 | 119.0 |
| opacity ≤ 0.1 | 321,939 (67.1 %) | 23.85 / 0.858 | 24.10 / 0.863 | 39.67 | 36.98 | 45.34 | 79.8 |
| opacity ≤ 0.2 | 280,524 (58.5 %) | 23.55 / 0.846 | 24.09 / 0.862 | 33.06 | 34.14 | 38.89 | 69.6 |
| opacity ≤ 0.3 | 256,270 (53.4 %) | 23.26 / 0.832 | 24.07 / 0.860 | 29.46 | 31.3 | 34.82 | 63.6 |
| opacity ≤ 0.4 | 238,717 (49.7 %) | 22.97 / 0.814 | 24.05 / 0.857 | 27.24 | 29.88 | 31.9 | 59.2 |
| opacity ≤ 0.5 | 225,319 (46.9 %) | 22.61 / 0.793 | 24.00 / 0.854 | 24.85 | 27.59 | 29.28 | 55.9 |

- 기준값 이하를 지우기만 하면 0.1마다 실제 프레임 PSNR이 약 0.3 dB, 창문 시점 PSNR이 2~7 dB씩 내려갑니다.
- 3,000 step fine-tune을 하면 실제 프레임 PSNR은 0.5까지도 기준 모델과 0.1 dB 이내로 돌아옵니다. 창문 시점에서 기준 모델과의 차이는 남습니다.
- opacity 0.5 이하를 다 지워도 22.5만 개가 남습니다. 전체의 34.7 %가 opacity 0.99 이상이라, 기준값만으로는 20만 개 아래로 줄일 수 없습니다.

**fine-tune한 전달본과 비교군**

| 변형 | 개수 | SH | 실제 프레임 PSNR / SSIM | 앉은 높이대 / 그 위 | 창문 시점 PSNR | PLY MB (fp32) | fp16 환산 MB | quad/px |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 503,144 | 3 | 24.18 / 0.863 | 23.51 / 24.79 | – | 124.8 | 59.4 | 60.5 |
| scene_300k | 300,000 | 3 | 23.80 / 0.857 | 23.21 / 24.33 | 38.9 | 74.4 | 35.4 | 55.9 |
| scene_200k | 200,000 | 3 | 23.72 / 0.857 | 23.14 / 24.23 | 38.3 | 49.6 | 23.6 | 51.6 |
| scene_100k | 100,000 | 3 | 23.65 / 0.854 | 23.09 / 24.16 | 36.1 | 24.8 | 11.8 | 45.4 |
| scene_50k | 50,000 | 3 | 23.26 / 0.842 | 22.77 / 23.70 | 32.8 | 12.4 | 5.9 | 40.1 |
| scene_100k_sh1 | 100,000 | 1 | 23.38 / 0.842 | 22.86 / 23.84 | 24.9 | 10.4 | 4.6 | 44.8 |
| scene_100k_sh0 | 100,000 | 0 | 23.27 / 0.837 | 22.74 / 23.75 | 24.3 | 6.8 | 2.8 | 45.0 |
| opacity 100k + fine-tune | 100,000 | 3 | 22.63 / 0.787 | 21.81 / 23.37 | 21.3 | 24.8 | 11.8 | 20.2 |
| MCMC cap (학습 때 제한) | 109,121 | 3 | 17.91 / 0.774 | 18.33 / 17.53 | 18.4 | 27.1 | 12.9 | 73.7 |
| SH 3→1 절단만 | 503,144 | 1 | 23.51 / 0.844 | 22.88 / 24.08 | 29.3 | 52.3 | 23.1 | 60.5 |
| SH 3→1 + fine-tune | 503,144 | 1 | 23.87 / 0.850 | 23.27 / 24.41 | 25.1 | 52.3 | 23.1 | 61.2 |
| fp16 (속성 반올림) | 503,144 | 3 | 24.17 / 0.862 | 23.50 / 24.77 | 48.2 | – | 59.4 | 60.5 |
| 큰 것·투명한 것 정리 | 381,281 | 3 | 23.91 / 0.857 | 23.22 / 24.53 | 37.2 | 94.6 | 45.0 | 51.0 |

- **10만 개(scene_100k)가 실제 프레임에서 50.3만 개 기준 모델과 0.52 dB 차이**입니다. 5만 개는 0.92 dB 차이입니다. 같은 10만 개의 opacity pruning + fine-tune은 scene_100k보다 1.03 dB 낮습니다.
- 기준 모델의 전체 프레임 PSNR: take02에서 8장마다 1장 뺀 평가 36.41 / SSIM 0.958, take01 등록 프레임 300장 26.05 / 0.882. 앞의 값은 인접 프레임 때문에 10 dB쯤 부풀려져 있습니다.
- "quad/px"는 데모 시점 9곳에서 픽셀 하나를 덮는 splat quad 수의 평균(±√8σ quad 기준)입니다. 기준 모델이 61, 100k로 줄여도 45입니다. 보드에서는 개수보다 fill이 병목일 가능성이 큽니다.
- fine-tune한 변형의 "창문 시점 PSNR"은 기준 모델과 달라진 정도일 뿐 화질 순위가 아닙니다.
- "큰 것·투명한 것 정리": removed 121630 with opacity < 0.05 and 233 more with sigma > 50 mm → 실제 프레임 PSNR 0.27 dB 하락.

## depth, floater, 바닥

- 렌더 depth와 센서 depth(유효 픽셀, 물체 표면 680만 픽셀): 비율 중앙값 1.022, 상대 오차 중앙값 3.0 %(0.5 m에서 약 15 mm). 넓힌 영역(투명 서랍장 등)이 들어오면서 직전 crop의 1.7 %보다 커졌습니다. 경계 픽셀 때문에 꼬리는 깁니다(90 % 지점 19 %). 물체별 값은 `depth_quality.json`.
- eye_volume_max 시점 24곳의 depth 맵에서 찾은 공중 조각: 27개(Gaussian 1,413개).
- 검은 매트는 무늬가 없어 재구성이 나쁩니다. 창문 시점에서 매트 위에 푸르스름한 얼룩이 보이고(모든 변형 공통), Gaussian의 z가 ±5 mm 흩어집니다. 그래서 바닥 평면은 맞추지 않고 좌표계와 평행하게 두었습니다: **z = −3.1 mm** (상자 밑변 기준, ±2 mm). `*_nofloor.ply`는 100k 기준 81,518개로 줄어듭니다.

## 물체와 상호작용

- object id: 2 keyboard, 4 green_scarf, 5 coffee_cup, 6 rubik_pi_box, 10 black_cat_figure, 3 back_clutter, 그리고 옆 영역의 side_clutter 8개(1 = 왼쪽 서랍장 일대, 7·11·12 = 왼쪽 책상 위 물건, 8·9·13 = 오른쪽 모니터 암 받침 일대). crop을 바꿀 때마다 번호가 달라지므로 `scene_meta.json`의 `objects`를 기준으로 씁니다.
- 사방에서 찍힌 물체는 없습니다(카메라가 관람자 쪽에만 있었음). 방위 8구간 중 상자 5구간, 목도리 4구간이 최대입니다. 0.1 m 옮기면 원래 자리에 흔적이 남습니다(상자 359개, 목도리 2,720개의 불투명 Gaussian). 회전은 SH 회전이 필요하므로 평행이동만 권합니다.
- 숨길 자리(`hide_spots`, 4 cm 정육면체 기준): 좌우형 2곳(상자 뒤, 머리를 5 cm / 7.5 cm 옮기면 보임), 수직형 2곳(목도리 뒤, 13.8 cm / 21.3 cm 일어서면 보임). 후보 660곳 중 중앙에서 가려지는 282곳, 그중 225곳은 eye_volume_max 안에서 끝내 안 보여 버렸습니다.

## off-axis sweep

- `sweep/`에 좌우·앞뒤·수직(앉은 높이→위쪽 한계)·모서리 궤적 영상이 있습니다(`*_h264.mp4`가 브라우저 재생용).
- 가장자리 왜곡: 같은 눈 위치에서 화면 중심을 보는 대칭 카메라로 렌더해 homography로 옮긴 것과 비교했습니다. 중앙 36.1 dB, 가장 가깝고 옆으로 치우친 위치에서 전체 27.9~28.6 dB, 먼 쪽 가장자리 1/6 구간 22.4 dB입니다. 일어선 시점의 화면 아래쪽 1/6 구간은 36.3~51.6 dB로 문제없습니다.
- 창문 sweep에서 화면이 채워지는 비율: 좌우 이동 평균 78 %(최소 75 %). 직전 crop(x −0.34~0.94)은 평균 75 %, 처음 crop은 65 %였습니다.

## 알려진 한계 (결정이 필요한 것)

1. **B3 평면 RMS 2.3 mm (기준 2 mm)**: 태그 종이가 매트 가장자리 단차에 걸쳐 1~6° 기울어 있어서입니다. 태그 하나하나는 0.3 mm 이내로 평면이고 중심 4개는 0.7 mm 이내로 동일 평면입니다.
2. **스케일 (b)의 반복 측정이 1회뿐**입니다(지정 작업 2건이 사용량 한도/인증 오류로 실패).
3. **촬영 시점과 eye volume 불일치**: 카메라가 장면 위·앞 0.25 m 이내, 25~75° 내려다보는 위치에만 있었습니다. 모니터 앞 0.3~0.6 m의 눈 위치는 외삽입니다.
4. **crop**: x −0.42~1.12, y −0.03~0.66, z −0.02~0.30 m로 확정(11/16). 오른쪽 끝(x > 0.94)은 학습 시점이 적어 흐릿합니다. VR 실험 후 품질이 부족하면 맵을 다시 땁니다.
5. `demo_view.yaml`의 화면 크기(24인치 가정), window anchor(y = −0.03 m), eye volume은 전부 임시값입니다. 바꾸면 `variants.py` → `window_eval.py` → `interact.py` → `export.py` → `sweep.py`를 다시 돌리면 됩니다.

## 다시 만들기

```bash
cd /sda1/url_storage/dongjae_ws/gs_window && source env.sh
python capture/extract_frames.py data/2026-11-13_classroom/take02.db3 --num 300 --min-tag-frames 30 --work-root work
python phaseB/sfm.py --name sfm_take02 --takes take02
python phaseB/align.py --name sfm_take02 --annotations work/2026-11-13_classroom/sfm_take02/annotations.json
python phaseB/make_regions.py --name sfm_take02 --crop -0.42 -0.03 -0.02 1.12 0.66 0.30
python phaseB/train.py --name sfm_take02 --run baseline --strategy default --sh-degree 3 --opacity-reg 0 --scale-reg 0
python phaseB/register_take.py --name sfm_take02 --take take01
python phaseB/demo.py init --name sfm_take02          # 임시 demo_view.yaml
python phaseB/floor_objects.py --name sfm_take02
python phaseB/variants.py --name sfm_take02 --extra mcmc_100k=gs/mcmc_100k/ckpt.pt
python phaseB/window_eval.py --name sfm_take02
python phaseB/depth_quality.py --name sfm_take02 && python phaseB/interact.py --name sfm_take02
python phaseB/export.py --name sfm_take02
python phaseB/sweep.py --name sfm_take02 --ply out/2026-11-13_classroom/scene_100k.ply
```
