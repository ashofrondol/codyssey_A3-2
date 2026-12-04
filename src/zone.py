"""침입 감지 구역 (보너스 2).

- 마우스 왼쪽 버튼을 누른 채 끌면 사각형 구역을 지정한다. 오른쪽 클릭은 구역 지우기.
- 트랙의 중심점이 구역 밖에서 안으로 들어오는 순간 경고를 띄우고 CSV 로그에 한 줄 적는다.
  (안에 머무는 동안 매 프레임 적으면 로그가 수백 줄이 되므로 "들어온 순간"만 적는다.)
- 같은 ID가 다시 경고를 받으려면 rearm_frames 프레임 이상 구역 밖에 있었거나 안 보였어야 한다.
  중심점이 구역 경계에서 1~2픽셀 흔들리거나, 감지가 한 프레임 끊겼다 이어지면 "나갔다 들어옴"으로
  보여 같은 사람이 여러 번 기록되기 때문이다(고치기 전 Meet_WalkSplit 시연: 같은 ID 4가 143, 189, 196프레임에 3번).
"""
from __future__ import annotations

import csv
import time
from pathlib import Path

import cv2


class IntrusionZone:
    def __init__(self, log_path: str | Path, rect: tuple[int, int, int, int] | None = None,
                 rearm_frames: int = 25):
        self.rect = rect                  # (x, y, w, h)
        self.rearm_frames = rearm_frames  # 이 프레임 수(25fps에서 1초) 이상 밖에 있어야 다시 경고
        self.log_path = Path(log_path)
        self._drag_start = None
        self._drag_now = None
        self.inside: set[int] = set()     # 지금 구역 안에 있는 ID
        self.last_inside: dict[int, int] = {}   # ID -> 마지막으로 구역 안에 있던 프레임
        self.events: list[dict] = []
        self.last_alert_frame = -10_000

    # ---------------------------------------------------------------- 마우스
    def on_mouse(self, event, x, y, flags, param=None) -> None:
        """cv2.setMouseCallback에 넘기는 함수."""
        if event == cv2.EVENT_LBUTTONDOWN:
            self._drag_start = (x, y)
            self._drag_now = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self._drag_start is not None:
            self._drag_now = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self._drag_start is not None:
            (x0, y0), (x1, y1) = self._drag_start, (x, y)
            self._drag_start = self._drag_now = None
            w, h = abs(x1 - x0), abs(y1 - y0)
            if w > 3 and h > 3:
                self.set_rect((min(x0, x1), min(y0, y1), w, h))
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.set_rect(None)

    def set_rect(self, rect) -> None:
        self.rect = rect
        self.inside.clear()
        self.last_inside.clear()

    def dragging_rect(self):
        if self._drag_start is None:
            return None
        (x0, y0), (x1, y1) = self._drag_start, self._drag_now
        return (min(x0, x1), min(y0, y1), abs(x1 - x0), abs(y1 - y0))

    # ---------------------------------------------------------------- 판정
    def contains(self, pt) -> bool:
        if self.rect is None:
            return False
        x, y, w, h = self.rect
        return x <= pt[0] <= x + w and y <= pt[1] <= y + h

    def check(self, tracks, frame_index: int) -> list[int]:
        """이번 프레임에 새로 들어온 ID 목록을 돌려주고 로그에 남긴다."""
        if self.rect is None:
            return []
        now_inside = {t.tid for t in tracks if self.contains(t.centroid)}
        entered = sorted(tid for tid in now_inside
                         if tid not in self.last_inside or frame_index - self.last_inside[tid] > self.rearm_frames)
        for tid in now_inside:
            self.last_inside[tid] = frame_index
        self.inside = now_inside
        for tid in entered:
            t = next(t for t in tracks if t.tid == tid)
            ev = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "frame": frame_index, "id": tid,
                  "cx": round(t.centroid[0], 1), "cy": round(t.centroid[1], 1), "zone": self.rect}
            self.events.append(ev)
            self._write(ev)
            print(f"[ALERT] frame {frame_index}: ID {tid} 침입 구역 진입 ({ev['cx']}, {ev['cy']})")
            self.last_alert_frame = frame_index
        return entered

    def _write(self, ev: dict) -> None:
        new = not self.log_path.exists()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["time", "frame", "id", "cx", "cy", "zone_x", "zone_y", "zone_w", "zone_h"])
            w.writerow([ev["time"], ev["frame"], ev["id"], ev["cx"], ev["cy"], *ev["zone"]])
