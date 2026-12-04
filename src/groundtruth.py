"""CAVIAR 정답(CVML XML) 읽기.

정답 파일에는 프레임마다 사람의 바운딩 박스(중심 xc, yc와 폭 w, 높이 h)와
사람 고유 번호(object id), 움직임 상태(walking, active, inactive, running)가 들어 있다.
측정 코드(evaluate.py)는 이 정답과 Tracker의 출력을 비교해 ID Switch와 추적 실패를 센다.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path


@dataclass
class GTBox:
    gid: int          # 정답 사람 번호
    x: int            # 왼쪽 위 x
    y: int            # 왼쪽 위 y
    w: int
    h: int
    movement: str     # walking / active / inactive / running

    @property
    def center(self) -> tuple[float, float]:
        return (self.x + self.w / 2, self.y + self.h / 2)


def load_gt(xml_path: str | Path) -> dict[int, list[GTBox]]:
    """프레임 번호 -> 그 프레임의 정답 박스 목록."""
    root = ET.parse(xml_path).getroot()
    frames: dict[int, list[GTBox]] = {}
    for fr in root.iter("frame"):
        n = int(fr.get("number"))
        boxes = []
        for ob in fr.iter("object"):
            b = ob.find("box")
            w, h = int(b.get("w")), int(b.get("h"))
            xc, yc = int(b.get("xc")), int(b.get("yc"))
            mv = ob.find(".//movement")
            boxes.append(GTBox(int(ob.get("id")), xc - w // 2, yc - h // 2, w, h,
                               mv.text.strip() if mv is not None and mv.text else ""))
        frames[n] = boxes
    return frames
