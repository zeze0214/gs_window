"""얼굴 랜드마크 백엔드. 둘 다 (N,2) 픽셀 좌표(원본 프레임 기준) 또는 None 을 돌려준다.

  MediaPipeBackend : 노트북용. CPU에서 돈다 (갤럭시북2 프로 360에는 NPU가 없다).
  LiteRTBackend    : Rubik Pi 3용. QNN 델리게이트로 Hexagon NPU에서 돈다.
                     ※ 보드에서 실행해 본 적 없는 코드. 모델 입출력은 첫 실행 때 확인할 것.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import cv2
import numpy as np

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")
MODEL_PATH = Path(__file__).with_name("face_landmarker.task")


class MediaPipeBackend:
    name = "mediapipe-cpu"

    def __init__(self, model_path: Path = MODEL_PATH):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        if not model_path.exists():
            print(f"모델 내려받는 중 → {model_path.name}")
            urllib.request.urlretrieve(MODEL_URL, model_path)
        self._mp = mp
        self._landmarker = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            # 모델을 바이트로 읽어 넘긴다: MediaPipe 가 한글 등 비ASCII 경로의 파일을 직접 열지 못한다 (Windows)
            base_options=mp_python.BaseOptions(model_asset_buffer=model_path.read_bytes()),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
        ))
        self._last_ts = -1

    def __call__(self, bgr: np.ndarray, t_ms: int) -> np.ndarray | None:
        t_ms = max(int(t_ms), self._last_ts + 1)   # 타임스탬프는 단조 증가해야 한다
        self._last_ts = t_ms
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, t_ms)
        if not result.face_landmarks:
            return None
        h, w = bgr.shape[:2]
        return np.array([(p.x * w, p.y * h) for p in result.face_landmarks[0]], dtype=np.float32)


def _haar_path() -> str:
    """pip판 OpenCV는 cv2.data 에, apt판(python3-opencv)은 /usr/share 아래에 둔다."""
    name = "haarcascade_frontalface_default.xml"
    candidates = []
    if hasattr(cv2, "data"):
        candidates.append(Path(cv2.data.haarcascades) / name)
    candidates += [Path(d) / name for d in ("/usr/share/opencv4/haarcascades", "/usr/share/opencv/haarcascades",
                                            "/usr/local/share/opencv4/haarcascades")]
    return str(next((c for c in candidates if c.exists()), candidates[0] if candidates else name))


class LiteRTBackend:
    """MediaPipe face_landmark(.tflite, 192x192, 468점)를 NPU에서 돌린다.

    첫 프레임은 CPU의 Haar 검출기로 (OpenCV 5처럼 없으면 격자 탐색으로) 얼굴 상자를 잡고, 이후에는 직전 랜드마크로
    ROI를 만들어 랜드마크 모델만 돌린다 (계획서의 'ROI만 입력').
    """
    name = "litert-npu"

    def __init__(self, model_path: str, delegate: str | None = "libQnnTFLiteDelegate.so"):
        from ai_edge_litert.interpreter import Interpreter, load_delegate

        delegates = [load_delegate(delegate, {"backend_type": "htp"})] if delegate else []
        self._it = Interpreter(model_path=model_path, experimental_delegates=delegates)
        self._it.allocate_tensors()
        self._inp = self._it.get_input_details()[0]
        self._size = int(self._inp["shape"][1])
        outs = self._it.get_output_details()
        self._out_lm = next(o for o in outs if int(np.prod(o["shape"])) == 468 * 3)
        self._out_score = next((o for o in outs if int(np.prod(o["shape"])) == 1), None)
        self._haar = None
        if hasattr(cv2, "CascadeClassifier"):        # OpenCV 5 에서는 빠졌다
            haar = cv2.CascadeClassifier(_haar_path())
            if not haar.empty():
                self._haar = haar
        if self._haar is None:
            print("Haar 검출기 없음 → 화면 격자를 랜드마크 모델로 훑어서 얼굴을 찾습니다", flush=True)
        self._roi = None   # (cx, cy, 한 변 길이)

    def _read(self, detail) -> np.ndarray:
        out = self._it.get_tensor(detail["index"]).astype(np.float32)
        scale, zero = detail["quantization"]
        return (out - zero) * scale if scale else out

    def _infer(self, bgr: np.ndarray, roi):
        """ROI 하나에 랜드마크 모델을 돌려 (신뢰도, 프레임 좌표 랜드마크) 를 돌려준다."""
        cx, cy, side = roi
        s = self._size
        # ROI 정사각형 → 모델 입력으로 가는 affine (프레임 밖은 검정으로 채워진다)
        M = np.array([[s / side, 0, s / 2 - cx * s / side], [0, s / side, s / 2 - cy * s / side]])
        crop = cv2.cvtColor(cv2.warpAffine(bgr, M, (s, s)), cv2.COLOR_BGR2RGB)

        scale, zero = self._inp["quantization"]
        x = crop.astype(np.float32) / 255.0
        if scale:   # INT8/UINT8 양자화 입력
            x = np.clip(np.round(x / scale + zero), np.iinfo(self._inp["dtype"]).min,
                        np.iinfo(self._inp["dtype"]).max)
        self._it.set_tensor(self._inp["index"], x[None].astype(self._inp["dtype"]))
        self._it.invoke()

        score = 1.0
        if self._out_score is not None:
            score = float(self._read(self._out_score).ravel()[0])
            if not 0.0 <= score <= 1.0:
                score = 1 / (1 + np.exp(-score))

        lm = self._read(self._out_lm).reshape(468, 3)[:, :2]
        if lm.max() <= 1.5:       # 내보내기에 따라 0~1 정규화로 나오는 경우
            lm = lm * s
        lm = lm * (side / s) + np.array([cx - side / 2, cy - side / 2])
        return score, lm

    def _bootstrap(self, bgr: np.ndarray):
        h, w = bgr.shape[:2]
        if self._haar is not None:
            small = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), None, fx=0.5, fy=0.5)
            faces = self._haar.detectMultiScale(small, 1.2, 5, minSize=(60, 60))
            if len(faces) == 0:
                return None
            x, y, fw, fh = max(faces, key=lambda r: r[2] * r[3]) * 2
            return (x + fw / 2, y + fh / 2, 1.5 * max(fw, fh))
        # 검출기 없이: 격자 위 여러 ROI 에 랜드마크 모델을 돌려 신뢰도가 가장 높은 곳을 고른다.
        # NPU 에서 한 번에 1 ms 안팎이라 얼굴을 놓쳤을 때만 이렇게 해도 부담이 작다.
        best = (0.5, None)
        for side in (0.5 * h, 0.7 * h, 0.35 * h):
            for fy in (0.45, 0.3, 0.6):
                for fx in (0.5, 0.35, 0.65):
                    roi = (fx * w, fy * h, side)
                    score, _ = self._infer(bgr, roi)
                    if score > best[0]:
                        best = (score, roi)
            if best[1] is not None:
                break
        return best[1]

    def reset(self):
        """Forget the tracked region: the next frame looks for the face from scratch."""
        self._roi = None

    def __call__(self, bgr: np.ndarray, t_ms: int) -> np.ndarray | None:
        if self._roi is None:
            self._roi = self._bootstrap(bgr)
            if self._roi is None:
                return None
        score, lm = self._infer(bgr, self._roi)
        h, w = bgr.shape[:2]
        lo, hi = lm.min(axis=0), lm.max(axis=0)
        side = 1.5 * float((hi - lo).max())
        # A face leaving the picture: the model still answers on the half that is left (the rest is black padding)
        # with a fair score, and the ROI follows it off the edge and grows, so a "face" with a wrong size (and depth)
        # is tracked on. Count it as lost when much of it lies outside the picture or it would fill the picture.
        inside = float(((lm[:, 0] >= 0) & (lm[:, 0] < w) & (lm[:, 1] >= 0) & (lm[:, 1] < h)).mean())
        if score < 0.5 or inside < 0.9 or side > 1.2 * h:
            self._roi = None
            return None
        self._roi = (*((lo + hi) / 2), side)
        return lm.astype(np.float32)


def make_backend(kind: str, model: str | None = None):
    if kind == "mediapipe":
        return MediaPipeBackend()
    if kind == "litert":
        if not model:
            raise SystemExit("--model 에 face_landmark .tflite 경로를 주세요")
        return LiteRTBackend(model)
    if kind == "litert-cpu":
        return LiteRTBackend(model, delegate=None)
    raise SystemExit(f"알 수 없는 백엔드: {kind}")
