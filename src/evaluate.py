"""추적 결과를 CAVIAR 정답과 비교해 ID Switch와 추적 실패를 센다.

명세는 "수동 측정"을 요구한다. 사람이 영상을 보며 세는 대신, 사람이 손으로 표시해 둔 CAVIAR 정답을
기준으로 명세의 정의를 그대로 코드로 옮겨 센다. 같은 입력이면 언제나 같은 숫자가 나오므로 재현할 수 있다.
(대표 장면은 사람이 직접 영상을 보고 숫자가 맞는지 확인했다. report.md 참고)

명세의 측정 기준
- ID Switch: 겹침 이후 5프레임 이상 다른 ID로 유지되는 경우
- 추적 실패: 대상이 화면에 존재하나 10프레임 이상 미검출 또는 ID 미부여
- 가림 구간: 50% 이상 가려진 경우 추적 실패에서 제외하고 비고란에 기록
"""
from __future__ import annotations

import copy
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import AppConfig  # noqa: E402
from groundtruth import GTBox, load_gt  # noqa: E402
from hungarian import hungarian  # noqa: E402
from lighting import apply_lighting, gain_at  # noqa: E402
from pipeline import VideoAnalyzer  # noqa: E402
from tracker import iou  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CAVIAR = ROOT / "data" / "caviar"

ID_SWITCH_MIN_FRAMES = 5     # 새 ID가 이 프레임 수 이상 유지되어야 ID Switch로 센다
FAIL_MIN_FRAMES = 10         # 이 프레임 수 이상 연속으로 놓치면 추적 실패 1회
OCCLUDED_RATIO = 0.5         # 다른 사람 박스에 이 비율 이상 덮이면 "가림" 프레임


def video_paths(name: str) -> tuple[Path, Path]:
    d = CAVIAR / name
    return d / f"{name}.mpg", next(d.glob("*.xml"))


# --------------------------------------------------------------------------- 추적 실행
@dataclass
class TrackOutput:
    tracks: dict[int, list[tuple[int, tuple]]]           # 프레임 -> [(ID, bbox)]
    detections: dict[int, list[tuple]] = field(default_factory=dict)   # 프레임 -> [bbox]
    fg_ratio: dict[int, float] = field(default_factory=dict)            # 프레임 -> 전경 비율
    ids_issued: int = 0
    seconds: float = 0.0


def run_tracking(video: Path | str, cfg: AppConfig, light: list[tuple[int, float]] | None = None,
                 max_frames: int | None = None, keep_masks_at: set[int] | None = None):
    """영상을 처음부터 끝까지 화면 없이 돌려 프레임별 트랙을 모은다."""
    cap = cv2.VideoCapture(str(video))
    an = VideoAnalyzer(copy.deepcopy(cfg))
    out = TrackOutput({})
    masks = {}
    i = -1
    t0 = cv2.getTickCount()
    while True:
        ok, frame = cap.read()
        if not ok or (max_frames is not None and i + 1 >= max_frames):
            break
        i += 1
        if light:
            frame = apply_lighting(frame, gain_at(light, i))
        r = an.step(frame)
        out.tracks[i] = [(t.tid, t.bbox) for t in r.tracks]
        out.detections[i] = [d.bbox for d in r.detections]
        out.fg_ratio[i] = float((r.mask > 0).mean())
        if keep_masks_at and i in keep_masks_at:
            masks[i] = (frame.copy(), r.raw_mask.copy(), r.mask.copy())
    cap.release()
    out.ids_issued = an.tracker.next_id - 1
    out.seconds = (cv2.getTickCount() - t0) / cv2.getTickFrequency()
    return (out, masks) if keep_masks_at else out


# --------------------------------------------------------------------------- 정답과 짝짓기
def _valid(g: GTBox, b: tuple) -> tuple[bool, float]:
    """출력 박스 b가 정답 g를 "잡았다"고 볼 수 있는가. IoU 0.2 이상이거나,
    정답 중심이 출력 박스 안에 있고 출력 박스가 정답보다 3배 이상 크지 않으면 인정."""
    gb = (g.x, g.y, g.w, g.h)
    v = iou(gb, b)
    cx, cy = g.center
    inside = b[0] <= cx <= b[0] + b[2] and b[1] <= cy <= b[1] + b[3]
    return (v >= 0.2 or (inside and b[2] * b[3] <= 3 * g.w * g.h)), v


def match_frame(gts: list[GTBox], outs: list[tuple[int, tuple]]) -> dict[int, int | None]:
    """한 프레임에서 정답 사람마다 짝이 된 트랙 ID (없으면 None). 한 트랙은 한 사람에게만 짝지어진다.
    두 사람이 한 덩어리로 합쳐져 박스가 1개면, 한 사람만 그 ID를 받고 다른 사람은 '놓침'이 된다."""
    res = {g.gid: None for g in gts}
    if not gts or not outs:
        return res
    cost = np.full((len(gts), len(outs)), 1e6)
    for i, g in enumerate(gts):
        for j, (_, b) in enumerate(outs):
            ok, v = _valid(g, b)
            if ok:
                cost[i, j] = 1.0 - v
    for i, j in hungarian(cost):
        if cost[i, j] < 1e6:
            res[gts[i].gid] = outs[j][0]
    return res


def occlusion_ratio(g: GTBox, others: list[GTBox]) -> float:
    """다른 사람 박스들에 덮인 비율(가장 많이 덮은 한 명 기준)."""
    best = 0.0
    for o in others:
        iw = max(0, min(g.x + g.w, o.x + o.w) - max(g.x, o.x))
        ih = max(0, min(g.y + g.h, o.y + o.h) - max(g.y, o.y))
        best = max(best, iw * ih / max(1, g.w * g.h))
    return best


@dataclass
class PersonTimeline:
    frames: list[int]
    ids: list[int | None]
    occluded: list[bool]


def timeline(gt: dict[int, list[GTBox]], out: TrackOutput, gid: int, f0: int, f1: int) -> PersonTimeline:
    """정답 사람 gid의 [f0, f1] 구간 프레임별 매칭 ID와 가림 여부."""
    tl = PersonTimeline([], [], [])
    for f in range(f0, f1 + 1):
        gts = gt.get(f, [])
        me = [g for g in gts if g.gid == gid]
        if not me:
            continue
        m = match_frame(gts, out.tracks.get(f, []))
        tl.frames.append(f)
        tl.ids.append(m[gid])
        tl.occluded.append(occlusion_ratio(me[0], [g for g in gts if g.gid != gid]) >= OCCLUDED_RATIO)
    return tl


# --------------------------------------------------------------------------- 세기
def count_id_switches(ids: list[int | None], min_frames: int = ID_SWITCH_MIN_FRAMES) -> tuple[int, list[tuple]]:
    """ID가 바뀐 뒤 그 새 ID가 min_frames 프레임 이상 이어진 경우만 1회로 센다.
    놓친 프레임(None)은 건너뛰고 ID가 붙은 프레임만 이어 본다. (ID 끊김 뒤 새 ID로 다시 잡힌 것도 포함)"""
    runs = []                                    # [(ID, 길이)]
    for v in ids:
        if v is None:
            continue
        if runs and runs[-1][0] == v:
            runs[-1][1] += 1
        else:
            runs.append([v, 1])
    stable = [r for r in runs if r[1] >= min_frames]
    switches = [(a[0], b[0]) for a, b in zip(stable, stable[1:]) if a[0] != b[0]]
    return len(switches), switches


def count_failures(tl: PersonTimeline, min_frames: int = FAIL_MIN_FRAMES) -> tuple[int, int, int]:
    """연속 min_frames 프레임 이상 ID가 없으면 추적 실패 1회. 가림 프레임은 실패에서 제외(연속을 끊음).
    돌려주는 값: (실패 수, 가림 프레임 수, 가림 때문에 제외된 미검출 프레임 수)."""
    fails, run, occ, occ_missed = 0, 0, 0, 0
    for v, o in zip(tl.ids, tl.occluded):
        if o:
            occ += 1
            occ_missed += v is None
            if run >= min_frames:
                fails += 1
            run = 0
            continue
        if v is None:
            run += 1
        else:
            if run >= min_frames:
                fails += 1
            run = 0
    if run >= min_frames:
        fails += 1
    return fails, occ, occ_missed


def keep_rate(tl: PersonTimeline) -> float:
    """추적 유지율: 가려지지 않은 프레임 중, 그 사람의 대표 ID(가장 많이 붙은 ID)로 잡힌 비율."""
    vis = [v for v, o in zip(tl.ids, tl.occluded) if not o]
    if not vis:
        return float("nan")
    ids = [v for v in vis if v is not None]
    if not ids:
        return 0.0
    main = max(set(ids), key=ids.count)
    return sum(v == main for v in vis) / len(vis)
