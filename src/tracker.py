"""Tracker: 프레임마다 들어오는 감지 결과(Detection)에 고유 ID를 붙이고 유지한다.

메인 루프(main.py / pipeline.py)와의 역할 분담
- 메인 루프: 영상 읽기, 배경 차분, 감지, 화면 그리기, 키 입력. "이번 프레임에 무엇이 보이는가"
- Tracker:   "이번 프레임에 보인 것이 지난 프레임의 누구인가"만 책임진다. 영상도 화면도 모른다.
  입력은 Detection 목록, 출력은 ID가 붙은 Track 목록이다. 그래서 감지 방법을 바꿔도 Tracker는 그대로 쓴다.

update() 한 번의 순서
1. (칼만 필터를 켰으면) 각 트랙의 다음 위치를 예측한다.
2. 이전 트랙 n개와 현재 감지 m개 사이의 비용 행렬(n x m)을 만든다.
   - distance: 중심점 사이의 유클리드 거리 sqrt((x1-x2)^2 + (y1-y2)^2)
   - iou:      1 - IoU(박스 겹친 넓이 / 합친 넓이)
3. 임계값(max_distance 또는 min_iou)을 넘는 칸은 "짝 불가"로 막는다.
4. greedy(가까운 짝부터) 또는 hungarian으로 짝을 정한다. hungarian은 "짝이 안 된 트랙·감지 하나마다
   임계값의 절반만큼 벌점"을 주는 가짜 행·열을 덧붙여 푼다(assign 참고). 그래서 임계값보다 싼 짝만 맺고,
   그 안에서 (임계값 - 비용)의 합이 가장 큰 짝을 고른다.
5. 짝이 된 트랙: 위치 갱신, 궤적에 점 추가, disappeared = 0.
   짝이 없는 트랙: disappeared += 1. max_disappeared를 넘으면 삭제(ID 폐기).
   짝이 없는 감지: 새 트랙(ID 없는 후보) 생성. 매칭 횟수가 min_hits에 닿으면 그때 새 ID를 준다.
   후보는 한 프레임 놓치는 것까지는 봐주고, 두 프레임 연속 놓치면 지운다.

재식별(re-ID, 선택): 딥러닝 없이 색 히스토그램만으로 "다시 나타난 사람"을 알아본다.
- 실종자 명단: ID가 있던 트랙을 지울 때 그 색 히스토그램과 마지막 위치를 reid_frames 프레임 동안 보관한다.
- 후보가 ID를 받을 때(min_hits 도달) 새 번호를 주기 전에 명단부터 본다. 색 차이 < reid_max_color 이고
  마지막 위치에서 reid_max_distance 안이면, 그중 색이 가장 비슷한 사람의 예전 ID를 돌려준다.
- 겹칠 때 갱신 멈춤(freeze_on_overlap): 두 사람이 붙어 있으면 박스 안에 남의 색이 섞이므로,
  그 프레임에는 색 히스토그램을 갱신하지 않는다. 평균(0.8 x 기존 + 0.2 x 새것)이 오염되는 것을 막는다.

"사라진 객체"와 "새로 등장한 객체"의 구분 기준
- 사라진 객체: 기존 트랙인데 이번 프레임 감지 중 임계값 안에 짝이 없다. 바로 지우지 않고
  max_disappeared 프레임 동안 마지막 위치(칼만이면 예측 위치)를 기억한다. 잠깐 가려지거나
  배경 차분이 한두 프레임 놓쳐도 같은 ID로 다시 이어 붙이기 위해서다.
- 새 객체: 살아 있는 어떤 트랙과도 임계값 안에서 짝이 되지 않은 감지. 한두 프레임 깜빡이는
  잡음에 ID를 낭비하지 않도록 min_hits번 매칭된 뒤에 ID를 준다. 이때 "연속"을 엄격히 요구하지 않고,
  중간에 한 프레임 빠진 것은 허용한다(예: 보임-안 보임-보임-보임이면 4번째 프레임에 ID).
  배경 차분이 사람을 한 프레임씩 놓치는 일이 잦아서다.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from config import TrackerConfig
from hungarian import greedy, hungarian

BLOCKED = 1e6   # "짝 불가" 칸의 비용


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """두 박스 (x, y, w, h)의 IoU = 겹친 넓이 / 합친 넓이 (0~1)."""
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """박스 배열 (n,4)와 (m,4) 사이의 IoU 행렬 (n, m)."""
    a = boxes_a[:, None, :]
    b = boxes_b[None, :, :]
    iw = np.clip(np.minimum(a[..., 0] + a[..., 2], b[..., 0] + b[..., 2]) - np.maximum(a[..., 0], b[..., 0]), 0, None)
    ih = np.clip(np.minimum(a[..., 1] + a[..., 3], b[..., 1] + b[..., 3]) - np.maximum(a[..., 1], b[..., 1]), 0, None)
    inter = iw * ih
    union = a[..., 2] * a[..., 3] + b[..., 2] * b[..., 3] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def distance_matrix(points_a: np.ndarray, points_b: np.ndarray) -> np.ndarray:
    """중심점 배열 (n,2)와 (m,2) 사이의 유클리드 거리 행렬 (n, m)."""
    diff = points_a[:, None, :] - points_b[None, :, :]
    return np.sqrt((diff ** 2).sum(axis=2))


def color_hist(frame: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray | None:
    """박스 안 색 분포(HSV의 H, S 2차원 히스토그램, 합 1로 정규화). 규칙 실험(color_weight)과 재식별(reid_frames)용."""
    x, y, w, h = bbox
    roi = frame[max(0, y):y + h, max(0, x):x + w]
    if roi.size == 0:
        return None
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    return cv2.normalize(hist, None, 1.0, 0, cv2.NORM_L1)


def make_kalman(cx: float, cy: float) -> cv2.KalmanFilter:
    """등속도 모델 칼만 필터. 상태 = [x, y, vx, vy], 관측 = [x, y].
    다음 위치 = 현재 위치 + 속도 (한 프레임 = 1 시간 단위)."""
    kf = cv2.KalmanFilter(4, 2)
    kf.transitionMatrix = np.array([[1, 0, 1, 0],
                                    [0, 1, 0, 1],
                                    [0, 0, 1, 0],
                                    [0, 0, 0, 1]], np.float32)
    kf.measurementMatrix = np.array([[1, 0, 0, 0],
                                     [0, 1, 0, 0]], np.float32)
    kf.processNoiseCov = np.diag([1e-2, 1e-2, 5e-2, 5e-2]).astype(np.float32)   # 움직임이 얼마나 불규칙한가
    kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 4.0                   # 감지 중심점이 얼마나 흔들리는가
    kf.errorCovPost = np.diag([10, 10, 25, 25]).astype(np.float32)
    kf.statePost = np.array([[cx], [cy], [0], [0]], np.float32)
    return kf


@dataclass
class Track:
    key: int                                  # 내부 번호 (ID를 받기 전에도 있음)
    bbox: tuple[int, int, int, int]
    centroid: tuple[float, float]
    area: float
    tid: int | None = None                    # 화면에 보이는 고유 ID (min_hits 이후 부여)
    hits: int = 1                             # 지금까지 매칭된 횟수
    disappeared: int = 0                      # 연속으로 짝을 못 찾은 프레임 수
    trail: deque = field(default_factory=deque)
    kf: cv2.KalmanFilter | None = None
    predicted: tuple[float, float] | None = None
    hist: np.ndarray | None = None
    lost_at: int = 0                          # 실종자 명단에 올라간 프레임 번호

    def match_point(self) -> tuple[float, float]:
        """매칭에 쓸 위치: 칼만 예측이 있으면 예측, 없으면 마지막으로 본 위치."""
        return self.predicted if self.predicted is not None else self.centroid

    def match_box(self) -> tuple[float, float, float, float]:
        """매칭에 쓸 박스: 마지막 박스를 예측 위치로 평행 이동."""
        px, py = self.match_point()
        x, y, w, h = self.bbox
        return (x + px - self.centroid[0], y + py - self.centroid[1], w, h)


def hungarian_gated(cost: np.ndarray, gate: float) -> list[tuple[int, int]]:
    """막힌 칸이 있는 비용 행렬을 Hungarian으로 풀되, "짝을 안 맺는 선택"도 허용한다.

    그냥 막힌 칸을 아주 큰 수(BLOCKED)로 두고 풀면, Hungarian은 큰 수를 피하려고 "막히지 않은 짝의 수"를
    먼저 최대로 만든다. 예: [[5, 30], [35, 막힘]] 이면 5짜리 짝 대신 30 + 35 두 짝을 고른다.
    그래서 n x m 행렬에 가짜 행 m개, 가짜 열 n개를 덧붙인다. 트랙 i가 가짜 열 i와 짝이 되면 "짝 없음"이고
    비용은 gate / 2, 감지도 마찬가지다. 짝 하나를 맺으면 "짝 없음" 두 개(합 gate)를 없애므로,
    비용이 gate보다 싼 짝만 이득이고, 전체로는 sum(gate - 비용)이 가장 큰 짝 집합을 고른다.
    위 예에서는 (5) + 짝 없음 2개(20 + 20) = 45 < 30 + 35 = 65 이므로 5짜리 짝 하나만 맺는다.
    """
    n, m = cost.shape
    half = gate / 2.0
    big = np.full((n + m, m + n), BLOCKED)
    big[:n, :m] = cost
    big[np.arange(n), m + np.arange(n)] = half          # 트랙 i: 짝 없음
    big[n + np.arange(m), np.arange(m)] = half          # 감지 j: 짝 없음
    big[n:, m:] = 0.0                                    # 가짜끼리는 공짜
    return [(r, c) for r, c in hungarian(big) if r < n and c < m and cost[r, c] < BLOCKED]


class Tracker:
    def __init__(self, cfg: TrackerConfig | None = None):
        self.cfg = cfg or TrackerConfig()
        self.tracks: list[Track] = []
        self.next_key = 0
        self.next_id = 1
        self.frame_index = -1
        self.lost: list[Track] = []          # 실종자 명단 (re-ID)
        self.reidentified = 0                # 명단에서 예전 ID를 돌려준 횟수

    # ------------------------------------------------------------------ 비용 행렬
    def cost_matrix(self, dets: list, frame: np.ndarray | None = None) -> np.ndarray:
        """행 = 기존 트랙, 열 = 현재 감지. 짝이 될 수 없는 칸은 BLOCKED."""
        cfg = self.cfg
        if cfg.metric == "distance":
            t_pts = np.array([t.match_point() for t in self.tracks], dtype=np.float64)
            d_pts = np.array([d.centroid for d in dets], dtype=np.float64)
            cost = distance_matrix(t_pts, d_pts)
            blocked = cost > cfg.max_distance
        elif cfg.metric == "iou":
            t_box = np.array([t.match_box() for t in self.tracks], dtype=np.float64)
            d_box = np.array([d.bbox for d in dets], dtype=np.float64)
            ious = iou_matrix(t_box, d_box)
            cost = 1.0 - ious
            blocked = ious < cfg.min_iou
        else:
            raise ValueError(f"알 수 없는 metric: {cfg.metric}")

        if cfg.size_gate > 0:                     # 규칙 1: 넓이가 너무 많이 바뀌면 다른 객체
            ta = np.array([t.area for t in self.tracks])[:, None]
            da = np.array([d.area for d in dets])[None, :]
            ratio = np.maximum(ta, da) / np.maximum(np.minimum(ta, da), 1e-9)
            blocked |= ratio > cfg.size_gate
        if cfg.color_weight > 0 and frame is not None:   # 규칙 2: 색 분포 차이를 비용에 더함
            d_hist = [color_hist(frame, d.bbox) for d in dets]
            for i, t in enumerate(self.tracks):
                for j, dh in enumerate(d_hist):
                    if t.hist is not None and dh is not None:
                        bh = cv2.compareHist(t.hist, dh, cv2.HISTCMP_BHATTACHARYYA)   # 0(같음)~1(다름)
                        cost[i, j] += cfg.color_weight * bh
        return np.where(blocked, BLOCKED, cost)

    @property
    def use_hist(self) -> bool:
        return self.cfg.color_weight > 0 or self.cfg.reid_frames > 0

    def gate(self) -> float:
        """짝으로 인정하는 가장 큰 비용 (거리 임계값 또는 1 - 최소 IoU, 색 비용을 켜면 그 최댓값도 더함)."""
        base = self.cfg.max_distance if self.cfg.metric == "distance" else 1.0 - self.cfg.min_iou
        return base + max(0.0, self.cfg.color_weight)

    def assign(self, cost: np.ndarray) -> list[tuple[int, int]]:
        if self.cfg.matcher != "hungarian":
            pairs = greedy(cost)
            return [(r, c) for r, c in pairs if cost[r, c] < BLOCKED]
        return hungarian_gated(cost, self.gate())


    # ------------------------------------------------------------------ 한 프레임 갱신
    def update(self, dets: list, frame: np.ndarray | None = None) -> list[Track]:
        """감지 목록을 받아 트랙을 갱신하고, 이번 프레임에 보인 ID 있는 트랙을 돌려준다."""
        cfg = self.cfg
        self.frame_index += 1

        if cfg.use_kalman:                                       # 1. 예측
            for t in self.tracks:
                p = t.kf.predict()
                t.predicted = (float(p[0, 0]), float(p[1, 0]))

        matched_t, matched_d = set(), set()
        if self.tracks and dets:                                 # 2~4. 비용 행렬과 짝짓기
            cost = self.cost_matrix(dets, frame)
            pairs = self.assign(cost)
            frozen = self._overlapping(pairs, dets) if cfg.freeze_on_overlap else set()
            for r, c in pairs:
                self._update_track(self.tracks[r], dets[c], frame, update_hist=c not in frozen)
                matched_t.add(r)
                matched_d.add(c)

        survivors = []                                           # 5. 짝 없는 트랙: 사라짐 카운트
        for i, t in enumerate(self.tracks):
            if i not in matched_t:
                t.disappeared += 1
                if t.disappeared > cfg.max_disappeared or (t.tid is None and t.disappeared > 1):
                    if cfg.reid_frames > 0 and t.tid is not None and t.hist is not None:
                        t.lost_at = self.frame_index
                        self.lost.append(t)                      # 실종자 명단에 올린다
                    continue                                     # ID 삭제 (ID 받기 전 후보는 2프레임 연속 놓치면 삭제)
            survivors.append(t)
        self.tracks = survivors
        self.lost = [t for t in self.lost if self.frame_index - t.lost_at <= cfg.reid_frames]

        for j, d in enumerate(dets):                             # 5. 짝 없는 감지: 새 트랙
            if j not in matched_d:
                self._new_track(d, frame)

        return self.visible_tracks()

    def _overlapping(self, pairs: list[tuple[int, int]], dets: list) -> set[int]:
        """짝이 된 감지 중, 박스가 다른 트랙(예측 박스) 또는 다른 감지와 겹치는 감지 번호."""
        out = set()
        for r, c in pairs:
            box = dets[c].bbox
            others = [t.match_box() for i, t in enumerate(self.tracks) if i != r and t.tid is not None]
            others += [d.bbox for j, d in enumerate(dets) if j != c]
            if any(iou(box, o) > 0 for o in others):
                out.add(c)
        return out

    def _reidentify(self, t: Track) -> int | None:
        """실종자 명단에서 t와 같은 사람을 찾아 그 예전 ID를 돌려준다(없으면 None)."""
        if t.hist is None:
            return None
        best, best_d = None, self.cfg.reid_max_color
        for k, old in enumerate(self.lost):
            dx, dy = t.centroid[0] - old.centroid[0], t.centroid[1] - old.centroid[1]
            if (dx * dx + dy * dy) ** 0.5 > self.cfg.reid_max_distance:
                continue
            d = cv2.compareHist(old.hist, t.hist, cv2.HISTCMP_BHATTACHARYYA)
            if d < best_d:
                best, best_d = k, d
        if best is None:
            return None
        self.reidentified += 1
        return self.lost.pop(best).tid

    def visible_tracks(self) -> list[Track]:
        return [t for t in self.tracks if t.tid is not None and t.disappeared == 0]

    def _new_track(self, d, frame) -> None:
        t = Track(key=self.next_key, bbox=d.bbox, centroid=d.centroid, area=d.area,
                  trail=deque([(int(d.cx), int(d.cy))], maxlen=self.cfg.trail_length))
        self.next_key += 1
        if self.cfg.use_kalman:
            t.kf = make_kalman(d.cx, d.cy)
        if self.use_hist and frame is not None:
            t.hist = color_hist(frame, d.bbox)
        self._maybe_confirm(t)
        self.tracks.append(t)

    def _update_track(self, t: Track, d, frame, update_hist: bool = True) -> None:
        t.bbox, t.centroid, t.area = d.bbox, d.centroid, d.area
        t.disappeared = 0
        t.hits += 1
        t.trail.append((int(d.cx), int(d.cy)))
        if t.kf is not None:
            t.kf.correct(np.array([[d.cx], [d.cy]], np.float32))
        if self.use_hist and frame is not None and (update_hist or t.hist is None):
            h = color_hist(frame, d.bbox)
            if h is not None:
                t.hist = h if t.hist is None else cv2.addWeighted(t.hist, 0.8, h, 0.2, 0)
        self._maybe_confirm(t)

    def _maybe_confirm(self, t: Track) -> None:
        if t.tid is None and t.hits >= self.cfg.min_hits:
            old = self._reidentify(t) if self.lost else None
            if old is not None:
                t.tid = old
                return
            t.tid = self.next_id
            self.next_id += 1
