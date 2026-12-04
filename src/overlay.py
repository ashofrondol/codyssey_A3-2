"""분석 결과를 프레임 위에 그린다 (바운딩 박스, ID, 궤적, FPS, TARGET DETECTED, 침입 구역)."""
from __future__ import annotations

import cv2
import numpy as np

GREEN = (0, 255, 0)
RED = (0, 0, 255)
YELLOW = (0, 255, 255)
WHITE = (255, 255, 255)
ORANGE = (0, 165, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX
HELP = "Press 'q' to quit, 's' to save snapshot, 'p' to pause"


def put_text(img, text, org, scale=0.5, color=WHITE, thickness=1):
    """읽기 쉽게 어두운 바탕 상자 위에 쓴 글자."""
    (tw, th), base = cv2.getTextSize(text, FONT, scale, thickness)
    x, y = org
    x0, y0, x1, y1 = max(0, x - 2), max(0, y - th - 3), min(img.shape[1], x + tw + 2), min(img.shape[0], y + base + 1)
    if x1 > x0 and y1 > y0:
        img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * 0.35).astype(img.dtype)
    cv2.putText(img, text, org, FONT, scale, color, thickness, cv2.LINE_AA)


def draw(frame: np.ndarray, result, fps: float | None, zone=None, paused: bool = False,
         frame_index: int | None = None, show_mask: bool = False) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]
    s = max(0.4, w / 800)                      # 해상도에 맞춘 글자 크기

    for t in result.tracks:
        pts = np.array(t.trail, dtype=np.int32)
        if len(pts) >= 2:
            cv2.polylines(out, [pts], False, RED, 2, cv2.LINE_AA)          # 궤적
        x, y, bw, bh = t.bbox
        cv2.rectangle(out, (x, y), (x + bw, y + bh), GREEN, 2)           # 바운딩 박스
        cv2.circle(out, (int(t.centroid[0]), int(t.centroid[1])), 3, RED, -1)   # 중심점
        put_text(out, f"ID:{t.tid}", (x, max(12, y - 4)), s, GREEN)

    if zone is not None:
        for rect, color in ((zone.rect, ORANGE), (zone.dragging_rect(), YELLOW)):
            if rect is not None:
                x, y, bw, bh = rect
                cv2.rectangle(out, (x, y), (x + bw, y + bh), color, 2)
        if zone.rect is not None:
            put_text(out, "ZONE", (zone.rect[0] + 3, zone.rect[1] + int(16 * s)), s, ORANGE)
        if frame_index is not None and frame_index - zone.last_alert_frame < 25:
            put_text(out, "!! INTRUSION ALERT !!", (w // 2 - int(110 * s), int(84 * s)), s * 1.1, RED, 2)

    m = result.match
    if m is not None and m.detected:
        cv2.polylines(out, [np.int32(m.corners)], True, YELLOW, 2, cv2.LINE_AA)
        put_text(out, f"[TARGET DETECTED] inliers={m.inliers}", (10, h - int(30 * s)), s, YELLOW, 1)

    if fps is not None:                             # 실험 그림처럼 FPS가 의미 없을 때는 None
        put_text(out, f"FPS: {fps:.1f}", (10, max(20, int(30 * s))), s * 1.1, GREEN, 2)
    info = f"objects: {len(result.tracks)}"
    if frame_index is not None:
        info += f"  frame: {frame_index}"
    put_text(out, info, (10, max(40, int(56 * s))), s * 0.9)
    if paused:
        put_text(out, "PAUSED", (w - int(100 * s), max(20, int(30 * s))), s * 1.1, YELLOW, 2)
    put_text(out, HELP, (10, h - 8), s * 0.8)

    if show_mask:                                   # 오른쪽 위에 전경 마스크를 작게 표시
        small = cv2.resize(cv2.cvtColor(result.mask, cv2.COLOR_GRAY2BGR), (w // 4, h // 4))
        out[0:h // 4, w - w // 4:w] = small
        cv2.rectangle(out, (w - w // 4, 0), (w - 1, h // 4), WHITE, 1)
    return out
