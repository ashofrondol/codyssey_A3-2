"""TARGET DETECTED 시연용 영상 만들기.

CAVIAR Walk1 첫 프레임(640x480으로 키움)을 배경으로, 등록 물체(box.png)가 화면에 들어와
움직이고, 돌고(평면 회전), 비스듬히 기울고(3D 회전), 가려졌다가, 화면 밖으로 나가는 12초 영상을 만든다.
프레임마다 어떤 조건인지 CSV로 함께 저장해 구간별 검출률을 잴 수 있게 한다.

사용법:  uv run python scripts/make_target_video.py
결과:    data/target/target_demo.mp4, data/target/target_demo_labels.csv
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from synth import place  # noqa: E402

FPS = 25
W, H = 640, 480
SCALE = 0.6
# (시작, 끝, 조건 이름)
SEGMENTS = [
    (0, 39, "물체 없음"),
    (40, 89, "정면 이동"),
    (90, 139, "평면 회전 0→60도"),
    (140, 189, "3D 회전 0→70도"),
    (190, 239, "가림 0→70%"),
    (240, 269, "화면 밖으로 나감"),
    (270, 299, "물체 없음"),
]


def state(i: int) -> tuple[str, dict | None]:
    for s, e, name in SEGMENTS:
        if s <= i <= e:
            t = (i - s) / max(1, e - s)
            if name == "물체 없음":
                return name, None
            if name == "정면 이동":
                return name, {"center": (150 + 170 * t, 240)}
            if name == "평면 회전 0→60도":
                return name, {"center": (320, 240), "inplane": 60 * t}
            if name == "3D 회전 0→70도":
                return name, {"center": (320, 240), "yaw": 70 * t}
            if name == "가림 0→70%":
                return name, {"center": (320, 240), "occlusion": 0.7 * t}
            if name == "화면 밖으로 나감":
                return name, {"center": (320 + 420 * t, 240)}
    raise ValueError(i)


def main() -> None:
    target = cv2.imread(str(ROOT / "data" / "target" / "box.png"))
    cap = cv2.VideoCapture(str(ROOT / "data" / "caviar" / "Walk1" / "Walk1.mpg"))
    ok, bg = cap.read()
    cap.release()
    if target is None or not ok:
        raise SystemExit("먼저 uv run python scripts/download_data.py 를 실행하세요.")
    bg = cv2.resize(bg, (W, H))
    out_path = ROOT / "data" / "target" / "target_demo.mp4"
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    rows = []
    rng = np.random.default_rng(0)
    for i in range(SEGMENTS[-1][1] + 1):
        name, kw = state(i)
        if kw is None:
            frame = np.clip(bg.astype(np.float32) + rng.normal(0, 3, bg.shape), 0, 255).astype(np.uint8)
            visible = False
        else:
            frame, quad = place(target, bg, scale=SCALE, seed=i, **kw)
            visible = bool(np.all((quad[:, 0] >= 0) & (quad[:, 0] < W)))   # 물체 전체가 화면 안인가
        writer.write(frame)
        rows.append({"frame": i, "condition": name, "fully_visible": int(visible)})
    writer.release()
    with open(ROOT / "data" / "target" / "target_demo_labels.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["frame", "condition", "fully_visible"])
        w.writeheader()
        w.writerows(rows)
    print(f"저장: {out_path} ({len(rows)}프레임, {len(rows) / FPS:.0f}초)")


if __name__ == "__main__":
    main()
