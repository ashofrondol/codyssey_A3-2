"""CAVIAR 정답에서 명세 표의 "테스트 1회"에 해당하는 장면(이벤트)을 규칙으로 골라낸다.

사람이 영상을 보며 장면을 고르면 기준이 흔들리므로, 아래 규칙으로 정답 XML에서 자동으로 고른다.
영상 순서(VIDEO_ORDER)와 규칙이 같으면 언제나 같은 장면이 뽑힌다.

- 단일 객체 이동: 한 사람이 걷는(walking/running) 동안, 다른 사람 박스와 겹치지 않고 중심 거리 60픽셀 이상 떨어진
  구간이 50프레임(2초) 이상 이어지는 장면. 구간이 길면 앞 125프레임(5초)만 쓴다.
- 두 객체 겹침: 두 사람의 정답 박스가 겹치는(교집합 > 0) 구간(30프레임 안에 다시 겹치면 한 번으로 묶음).
  겹치기 전과 후에 둘이 함께 15프레임 이상 보이고, 측정 구간 안에서 두 사람 모두 걷는 순간이 있어야 한다.
  겹침이 150프레임(6초)보다 길면 "같이 걷기"나 "같이 앉아 있기"라서 뺀다.
  측정 구간 = 겹침 시작 25프레임 전 ~ 끝 25프레임 후.
- 객체 일시 정지: 걷던 사람이 inactive(제자리에 서 있음) 상태로 25~250프레임(1~10초) 있다가 다시 걷는 장면.
  측정 구간 = 정지 25프레임 전 ~ 정지 끝 25프레임 후.
- 조명 변화: 단일 객체 이동 장면과 같은 규칙으로 고른 구간 중간에 화면 밝기를 갑자기 바꾼다(lighting.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from groundtruth import GTBox

WARMUP_SKIP = 40          # 배경 학습(30프레임) + ID 부여(3프레임)가 끝난 뒤부터 쓴다
MOVING = ("walking", "running")


@dataclass
class Event:
    video: str
    condition: str            # single / overlap / pause / lighting
    f0: int                   # 측정 구간 시작 프레임
    f1: int                   # 측정 구간 끝 프레임
    persons: list[int]        # 측정 대상 정답 사람 번호
    note: str = ""
    light: list[tuple[int, float]] = field(default_factory=list)   # 조명 변화 일정 (lighting.py 형식)

    @property
    def label(self) -> str:
        return f"{self.video} [{self.f0}-{self.f1}] 사람 {','.join(map(str, self.persons))}"


def _tracks_by_person(gt: dict[int, list[GTBox]]) -> dict[int, dict[int, GTBox]]:
    per: dict[int, dict[int, GTBox]] = {}
    for f, boxes in gt.items():
        for b in boxes:
            per.setdefault(b.gid, {})[f] = b
    return per


def _overlap(a: GTBox, b: GTBox) -> bool:
    return min(a.x + a.w, b.x + b.w) > max(a.x, b.x) and min(a.y + a.h, b.y + b.h) > max(a.y, b.y)


def _runs(frames: list[int], max_gap: int = 1) -> list[tuple[int, int]]:
    """정렬된 프레임 번호를 연속 구간 [(시작, 끝)]으로 묶는다."""
    out = []
    for f in frames:
        if out and f - out[-1][1] <= max_gap:
            out[-1][1] = f
        else:
            out.append([f, f])
    return [tuple(r) for r in out]


def single_events(video: str, gt, min_len: int = 50, max_len: int = 125, min_gap: float = 60) -> list[Event]:
    per = _tracks_by_person(gt)
    events = []
    for gid, fr in sorted(per.items()):
        ok_frames = []
        for f, b in sorted(fr.items()):
            if f < WARMUP_SKIP or b.movement not in MOVING or b.w * b.h < 200:
                continue
            others = [o for o in gt[f] if o.gid != gid]
            far = all(not _overlap(b, o) and np.hypot(b.center[0] - o.center[0], b.center[1] - o.center[1]) >= min_gap
                      for o in others)
            if far:
                ok_frames.append(f)
        runs = [r for r in _runs(ok_frames) if r[1] - r[0] + 1 >= min_len]
        if runs:
            s, e = max(runs, key=lambda r: r[1] - r[0])
            events.append(Event(video, "single", s, min(e, s + max_len - 1), [gid]))
    return events


def overlap_events(video: str, gt, margin: int = 25, min_side: int = 15, max_len: int = 150) -> list[Event]:
    per = _tracks_by_person(gt)
    ids = sorted(per)
    events = []
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            both = sorted(set(per[a]) & set(per[b]))
            hit = [f for f in both if f >= WARMUP_SKIP and _overlap(per[a][f], per[b][f])]
            for s, e in _runs(hit, max_gap=30):
                if s - min_side < WARMUP_SKIP or e - s + 1 > max_len:
                    continue
                before = [f for f in range(s - min_side, s) if f in per[a] and f in per[b]]
                after = [f for f in range(e + 1, e + 1 + min_side) if f in per[a] and f in per[b]]
                win = range(s - margin, e + margin + 1)
                a_moves = any(per[a].get(f) and per[a][f].movement in MOVING for f in win)
                b_moves = any(per[b].get(f) and per[b][f].movement in MOVING for f in win)
                if len(before) == min_side and len(after) == min_side and a_moves and b_moves:
                    f0 = max(min(per[a]), min(per[b]), s - margin, WARMUP_SKIP)
                    f1 = min(max(per[a]), max(per[b]), e + margin)
                    events.append(Event(video, "overlap", f0, f1, [a, b], note=f"겹침 {s}-{e} ({e - s + 1}프레임)"))
    return events


def pause_events(video: str, gt, min_pause: int = 25, max_pause: int = 250, margin: int = 25) -> list[Event]:
    per = _tracks_by_person(gt)
    events = []
    for gid, fr in sorted(per.items()):
        frames = sorted(fr)
        inactive = [f for f in frames if fr[f].movement == "inactive" and f >= WARMUP_SKIP]
        for s, e in _runs(inactive):
            if e - s + 1 < min_pause or e - s + 1 > max_pause or s - margin < WARMUP_SKIP:
                continue
            walked_before = any(fr.get(f) and fr[f].movement in MOVING for f in range(s - 50, s))
            walks_after = any(fr.get(f) and fr[f].movement in MOVING for f in range(e + 1, e + 51))
            if walked_before and walks_after:
                f0 = max(min(frames), s - margin, WARMUP_SKIP)
                f1 = min(max(frames), e + margin)
                events.append(Event(video, "pause", f0, f1, [gid], note=f"정지 {s}-{e} ({e - s + 1}프레임)"))
    return events


def pick(events_by_video: dict[str, list[Event]], n: int) -> list[Event]:
    """영상 순서대로 한 개씩 번갈아 뽑아(round-robin) n개를 고른다. 한 영상에 쏠리지 않게 하려는 것."""
    queues = {v: list(evs) for v, evs in events_by_video.items() if evs}
    out = []
    while len(out) < n and any(queues.values()):
        for v in list(queues):
            if queues[v] and len(out) < n:
                out.append(queues[v].pop(0))
    return out
