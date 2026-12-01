"""화면·카메라 규격. 기본값은 갤럭시북2 프로 360 15.6" (NP950QED).

좌표계 (화면 좌표계, 단위 mm)
    원점 = 화면 표시 영역의 중심
    +x = 관람자가 볼 때 오른쪽, +y = 위, +z = 화면에서 관람자 쪽으로 나오는 방향
웹캠은 화면과 같은 평면에 있고 광축이 +z 이므로, 힌지 각도와 무관하게 성립한다.
모니터 위에 따로 얹은 웹캠은 그렇지 않을 수 있다(기울여 세운 포터블 모니터에 웹캠이 수평으로 물린 경우):
그때는 pitch_up_deg, offset_front_mm 으로 화면 기준 웹캠의 각도와 앞뒤 위치를 적는다.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path

CALIB_FILE = Path(__file__).with_name("calib.json")


@dataclass
class Screen:
    # 15.6" 16:9 → 대각 396.2 mm → 345.4 x 194.3 mm
    width_mm: float = 345.4
    height_mm: float = 194.3
    res_x: int = 1920
    res_y: int = 1080


@dataclass
class Camera:
    width: int = 1280           # 캡처 해상도 (센서는 1080p, 추적은 720p면 충분)
    height: int = 720
    dfov_deg: float = 87.0      # 대각 시야각 추정치. 반드시 'c' 키로 보정할 것
    offset_x_mm: float = 0.0    # 화면 중심 기준 렌즈 위치 (가로)
    offset_above_top_mm: float = 5.0   # 표시 영역 윗변에서 렌즈까지 (자로 재서 수정)
    f_px: float | None = None   # 보정된 초점거리(px, `width` 기준). 있으면 dfov 대신 사용
    pitch_up_deg: float = 0.0   # 광축이 화면 법선(+z)보다 위로 향한 각도. 화면과 나란하면 0.
                                # 화면이 뒤로 15° 누웠는데 웹캠은 수평을 보면 -15
    offset_front_mm: float = 0.0   # 렌즈가 화면 평면보다 관람자 쪽으로 나온 거리

    @property
    def focal_px(self) -> float:
        if self.f_px:
            return self.f_px
        half_diag = 0.5 * math.hypot(self.width, self.height)
        return half_diag / math.tan(math.radians(self.dfov_deg) / 2)

    @property
    def hfov_deg(self) -> float:
        return math.degrees(2 * math.atan(self.width / 2 / self.focal_px))

    def position_mm(self, screen: Screen) -> tuple[float, float, float]:
        return (self.offset_x_mm, screen.height_mm / 2 + self.offset_above_top_mm, self.offset_front_mm)


@dataclass
class Viewer:
    ipd_mm: float = 63.0        # 성인 평균. 본인 값을 알면 바꿀 것


def load() -> tuple[Screen, Camera, Viewer]:
    screen, cam, viewer = Screen(), Camera(), Viewer()
    if CALIB_FILE.exists():
        data = json.loads(CALIB_FILE.read_text())
        for obj, key in ((screen, "screen"), (cam, "camera"), (viewer, "viewer")):
            for k, v in data.get(key, {}).items():
                if hasattr(obj, k):
                    setattr(obj, k, v)
    return screen, cam, viewer


def save(screen: Screen, cam: Camera, viewer: Viewer) -> None:
    CALIB_FILE.write_text(json.dumps(
        {"screen": asdict(screen), "camera": asdict(cam), "viewer": asdict(viewer)}, indent=2))
