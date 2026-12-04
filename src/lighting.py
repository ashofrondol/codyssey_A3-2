"""조명 급변 흉내 내기.

CAVIAR 영상에는 조명이 갑자기 바뀌는 장면이 없다. 그래서 정해 둔 프레임부터 화면 전체 밝기에
gain을 곱해 "형광등이 꺼지거나 켜진" 상황을 만든다.  새 밝기 = clip(원래 밝기 x gain, 0, 255)
실제 조명 변화와 달리 그림자 방향, 색온도, 카메라 자동 노출 보정은 흉내 내지 않는다.
"""
from __future__ import annotations

import numpy as np


def parse_schedule(text: str | None) -> list[tuple[int, float]]:
    """"100:0.6,300:1.0" -> [(100, 0.6), (300, 1.0)]: 100프레임부터 0.6배, 300프레임부터 원래대로."""
    if not text:
        return []
    out = []
    for part in text.split(","):
        f, g = part.split(":")
        out.append((int(f), float(g)))
    return sorted(out)


def gain_at(schedule: list[tuple[int, float]], frame_index: int) -> float:
    g = 1.0
    for start, gain in schedule:
        if frame_index >= start:
            g = gain
    return g


def apply_lighting(frame: np.ndarray, gain: float) -> np.ndarray:
    if gain == 1.0:
        return frame
    return np.clip(frame.astype(np.float32) * gain, 0, 255).astype(np.uint8)
