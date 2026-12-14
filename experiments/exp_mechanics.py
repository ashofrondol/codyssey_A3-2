"""단계 안에서 일어나는 계산을 실제 값으로 보여 주는 그림 (README "어떻게 동작하나"용).

exp_architecture.py가 "단계마다 결과"를 보여 준다면, 이 스크립트는 단계 **안에서** 숫자가 어떻게
바뀌는지를 보여 준다. 앱과 같은 src/ 코드와 같은 기본값(config.py)을 쓰고, 중간값만 꺼낸다.
측정 결과(logs/exp_tracking.log 등)는 바꾸지 않는다.

그림 (figures/)
  overview_tracking.png      한눈에 보기: 원본 -> 전경 마스크 -> ID·궤적 -> TARGET DETECTED
  mech_background_pixel.png  픽셀 하나의 밝기와 배경 모델 (absdiff 배경 B, MOG2 판정)
  mech_morphology.png        열림·닫힘 전후 (실제 마스크 확대, 커널 모양)
  mech_contour.png           윤곽선, 면적 필터, 박스, 무게중심 계산
  mech_assign.png            거리 행렬, 막기, Greedy vs Hungarian (실제 프레임)
  mech_id_life.png           후보 -> ID 부여 -> 사라짐 카운트 -> 삭제 (타임라인)
  mech_kalman_step.png       칼만 예측·보정과 이득(K)의 변화
  mech_orb_fast.png          FAST 원 16칸 검사, 이미지 피라미드 층별 특징점 수
  mech_orb_brief.png         방향, 256비트 기술자, 해밍 거리, 1등·2등
  mech_ratio.png             비율 검사: 1등 거리 vs 2등 거리
  mech_ransac.png            RANSAC: 4쌍 뽑기 반복, 재투영 오차

실행: uv run python experiments/exp_mechanics.py   (결과: logs/exp_mechanics.log, 위 그림)
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from config import AppConfig, FeatureConfig, MotionConfig, TrackerConfig  # noqa: E402
from feature_match import TargetMatcher  # noqa: E402
from hungarian import greedy  # noqa: E402
from motion import BackgroundModel, clean_mask, detect_objects  # noqa: E402
from overlay import draw  # noqa: E402
from pipeline import FrameResult, VideoAnalyzer  # noqa: E402
from plotting import plain_log_axis, save, setup_korean  # noqa: E402
from tracker import BLOCKED, Tracker, hungarian_gated  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

VIDEO = ROOT / "data" / "caviar" / "Meet_WalkSplit" / "Meet_WalkSplit.mpg"
TARGET = ROOT / "data" / "target" / "box.png"
SCENE = ROOT / "data" / "target" / "box_in_scene.png"
DEMO = ROOT / "data" / "target" / "target_demo.mp4"
FIG = ROOT / "figures"

FRAME_MORPH = 111        # exp_architecture.py와 같은 프레임
FRAME_ASSIGN = 222       # Greedy와 Hungarian이 다른 짝을 고르는 프레임 (이 영상 624프레임 중 2번)

LOG: list[str] = []


def p(line: str = "") -> None:
    print(line, flush=True)
    LOG.append(line)


def read_frames(path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    return frames


def rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img


class StepRecorder:
    """VideoAnalyzer.step과 같은 순서를 풀어서 돌리며 프레임마다 중간값을 남긴다."""

    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        self.an = VideoAnalyzer(cfg)

    def step(self, frame: np.ndarray, before_update=None):
        an, m = self.an, self.cfg.motion
        an.frame_index += 1
        raw = an.background.apply(frame)
        mask = clean_mask(raw, m.open_kernel, m.close_kernel)
        dets = detect_objects(mask, m.min_area, m.max_area_ratio)
        if an.frame_index < m.warmup_frames:
            dets = []
        if before_update is not None:
            before_update(an.frame_index, an.tracker, dets, frame)
        tracks = an.tracker.update(dets, frame)
        return FrameResult(raw, mask, dets, tracks, None)


# =========================================================================== 0. 한눈에 보기
def overview(frames: list[np.ndarray]) -> None:
    p("=" * 70)
    p("0. 한눈에 보기 (figures/overview_tracking.png)")
    # 사람 2~3명이 보이고 궤적이 가장 긴 프레임을 고른다
    rec = StepRecorder(AppConfig())
    best, res = (-1, 0), None
    for i, f in enumerate(frames):
        r = rec.step(f)
        if 2 <= len(r.tracks) <= 3:
            score = sum(len(t.trail) for t in r.tracks)
            if score > best[0]:
                best = (score, i)
    fo = best[1]
    rec = StepRecorder(AppConfig())
    for f in frames[:fo + 1]:
        res = rec.step(f)
    frame = frames[fo]
    tracked = draw(frame, res, fps=None, frame_index=fo, show_help=False)
    p(f"Meet_WalkSplit {fo}프레임(사람 2~3명이 보이는 프레임 중 궤적 점이 가장 많은 곳): 전경 픽셀 {np.count_nonzero(res.mask)}개, "
      f"감지 {len(res.detections)}개, 화면에 보인 ID {[t.tid for t in res.tracks]}")

    demo = read_frames(DEMO)
    labels = [ln.split(",") for ln in (ROOT / "data" / "target" / "target_demo_labels.csv").read_text().splitlines()[1:]]
    idx = next(int(r[0]) for r in labels if r[1] == "정면 이동") + 25
    matcher = TargetMatcher(cv2.imread(str(TARGET)), FeatureConfig())
    mres = matcher.match(demo[idx])
    demo_res = FrameResult(None, np.zeros(demo[idx].shape[:2], np.uint8), [], [], mres)
    found = draw(demo[idx], demo_res, fps=None, show_help=False)
    p(f"시연 영상 {idx}프레임(정면 이동): inlier {mres.inliers}, 검출 {mres.detected}")

    fig, axes = plt.subplots(1, 4, figsize=(17, 3.9))
    panels = [(rgb(frame), "① 입력 프레임 (CAVIAR Meet_WalkSplit)"),
              (res.mask, "② 움직이는 곳(전경 마스크)"),
              (rgb(tracked), "③ 박스·ID·궤적"),
              (rgb(found), "④ 등록한 물체를 다시 찾음")]
    for ax, (img, title) in zip(axes, panels):
        ax.imshow(img, cmap="gray" if img.ndim == 2 else None)
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    save(fig, FIG / "overview_tracking.png")


# =========================================================================== 1. 배경 모델: 픽셀 하나
def background_pixel(frames: list[np.ndarray]) -> None:
    p("=" * 70)
    p("1. 배경 차분: 픽셀 하나의 시간 변화 (figures/mech_background_pixel.png)")
    mog_cfg = MotionConfig()
    abs_cfg = MotionConfig(method="absdiff")
    mog, absd = BackgroundModel(mog_cfg), BackgroundModel(abs_cfg)
    p(f"MOG2 기본값: 가우시안 {mog.mog.getNMixtures()}개, varThreshold {mog.mog.getVarThreshold():g}, "
      f"분산 처음 {mog.mog.getVarInit():g}, 최소 {mog.mog.getVarMin():g}, 최대 {mog.mog.getVarMax():g}")
    p(f"  -> 전경 기준: (밝기 차)^2 > 16 x 분산. 분산 4~75이면 밝기 차 {4 * np.sqrt(4):.1f}~{4 * np.sqrt(75):.1f} 이상")

    # 두 방법 모두 끝까지 돌려 픽셀마다 전경 프레임을 모은 뒤,
    # "사람이 한 번 짧게 지나가고 나머지는 조용한" 픽셀 하나를 고른다
    warm = mog_cfg.warmup_frames
    grays, bgs, am_s, mm_s = [], [], [], []
    for f in frames:
        mm_s.append(mog.apply(f) > 200)
        am_s.append(absd.apply(f) > 200)
        grays.append(cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (5, 5), 0))
        bgs.append(absd.bg.copy())
    A, M = np.array(am_s)[warm:], np.array(mm_s)[warm:]
    ca, cm = A.sum(0), M.sum(0)
    starts = (A[1:] & ~A[:-1]).sum(0)               # 전경 구간이 몇 번 시작했나
    ok = (ca >= 15) & (ca <= 40) & (cm >= 10) & (starts <= 1) & ((A & M).sum(0) >= 10)
    ys, xs = np.nonzero(ok)
    j = int(np.argmax((A & M).sum(0)[ys, xs]))
    py, px = int(ys[j]), int(xs[j])
    p(f"고른 픽셀: ({px}, {py}) (30프레임 뒤 absdiff 전경 15~40프레임이 한 덩어리로 이어지고 MOG2도 전경인 곳, 후보 {len(xs)}곳)")
    gray_v = [float(gg[py, px]) for gg in grays]
    bg_v = [float(bb[py, px]) for bb in bgs]
    abs_m = [bool(a[py, px]) for a in am_s]
    mog_m = [bool(m_[py, px]) for m_ in mm_s]
    b = [int(f[py, px, 0]) for f in frames]
    g = [int(f[py, px, 1]) for f in frames]
    r = [int(f[py, px, 2]) for f in frames]
    gray_v, bg_v = np.array(gray_v), np.array(bg_v)
    abs_m, mog_m = np.array(abs_m), np.array(mog_m)
    on = np.nonzero(abs_m[warm:])[0] + warm
    p(f"absdiff 배경 B: 갱신식 B <- (1 - {abs_cfg.learning_rate}) x B + {abs_cfg.learning_rate} x 현재, "
      f"|현재 - B| > {abs_cfg.diff_threshold}이면 전경")
    p(f"  처음 {warm}프레임은 학습률 1/(i+1): 0프레임 1.0, 1프레임 0.5, 9프레임 0.1 -> 지금까지의 평균")
    p(f"  {warm}프레임 뒤 전경 프레임: absdiff {int(abs_m[warm:].sum())}개, MOG2 {int(mog_m[warm:].sum())}개 "
      f"(둘 다 전경 {int((abs_m & mog_m)[warm:].sum())}개)")
    if len(on):
        k = int(on[np.argmax(np.abs(gray_v[on] - bg_v[on]))])
        p(f"  가장 크게 벗어난 {k}프레임: 현재 {gray_v[k]:.0f}, 배경 B {bg_v[k]:.1f}, 차 {abs(gray_v[k] - bg_v[k]):.1f} > 25 -> 전경")
        p(f"    그 프레임의 원래 색 (B, G, R) = ({b[k]}, {g[k]}, {r[k]}), MOG2 판정 {'전경' if mog_m[k] else '배경'}")
    quiet = np.arange(warm, len(frames))[~abs_m[warm:] & ~mog_m[warm:]]
    p(f"  두 방법 모두 배경인 프레임 {len(quiet)}개: 현재 밝기 표준편차 {gray_v[quiet].std():.2f}, "
      f"|현재 - B| 최대 {np.abs(gray_v[quiet] - bg_v[quiet]).max():.1f}")
    # 사람이 서 있으면 배경에 섞여 드는 속도 (학습률 0.005)
    p(f"  학습률 0.005: 같은 밝기가 계속되면 B가 차이의 절반을 따라잡는 데 ln 2 / 0.005 = {np.log(2) / 0.005:.0f}프레임"
      f"({np.log(2) / 0.005 / 25:.1f}초)")

    t = np.arange(len(frames))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 5.6), sharex=True, gridspec_kw=dict(height_ratios=[3, 1]))
    ax1.plot(t, gray_v, color="#333", lw=1, label="현재 밝기 (흑백, 5×5 흐림)")
    ax1.plot(t, bg_v, color="#1f77b4", lw=2, label="absdiff 배경 B (이동 평균, 학습률 0.005)")
    ax1.fill_between(t, bg_v - abs_cfg.diff_threshold, bg_v + abs_cfg.diff_threshold, color="#1f77b4", alpha=0.15,
                     label="B ± 25: 이 안이면 배경")
    ax1.axvspan(0, warm, color="#ccc", alpha=0.5)
    ax1.text(warm + 3, gray_v.max() + 18, "← 처음 30프레임: 배경 학습", ha="left", va="top", fontsize=9)
    ax1.set_ylabel("밝기 (0~255)")
    ax1.set_title(f"픽셀 ({px}, {py}) 한 곳의 밝기: 사람이 지나갈 때만 배경 띠를 벗어난다", fontsize=12)
    ax1.legend(loc="lower left", fontsize=9)
    ax2.fill_between(t, 0, abs_m.astype(int), step="mid", color="#1f77b4", alpha=0.8, label="absdiff 전경")
    ax2.fill_between(t, 1.2, 1.2 + mog_m.astype(int), step="mid", color="#d62728", alpha=0.8, label="MOG2 전경")
    ax2.axvspan(0, warm, color="#ccc", alpha=0.5)
    ax2.set_yticks([0.5, 1.7])
    ax2.set_yticklabels(["absdiff", "MOG2"])
    ax2.set_xlabel("프레임 번호")
    save(fig, FIG / "mech_background_pixel.png")


# =========================================================================== 2. 모폴로지
def morphology(frames: list[np.ndarray]) -> dict:
    p("=" * 70)
    p(f"2. 열림·닫힘 (figures/mech_morphology.png), Meet_WalkSplit {FRAME_MORPH}프레임")
    cfg = AppConfig()
    an = VideoAnalyzer(cfg)
    for f in frames[:FRAME_MORPH]:
        an.step(f)
    frame = frames[FRAME_MORPH]
    raw = an.background.apply(frame)
    _, th = cv2.threshold(raw, 200, 255, cv2.THRESH_BINARY)
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    opened = cv2.morphologyEx(th, cv2.MORPH_OPEN, k3)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, k7)
    assert np.array_equal(closed, clean_mask(raw, 3, 7))
    p("커널 3×3 타원 (1 = 쓰는 칸):")
    for row in k3:
        p("  " + " ".join(str(v) for v in row))
    p("커널 7×7 타원:")
    for row in k7:
        p("  " + " ".join(str(v) for v in row))

    def comps(m):
        n, _, st, _ = cv2.connectedComponentsWithStats(m, 8)
        return n - 1, st[1:, cv2.CC_STAT_AREA]

    for name, m in (("배경 차분 직후", th), ("열림 3 뒤", opened), ("닫힘 7 뒤", closed)):
        n, areas = comps(m)
        p(f"  {name}: 흰 픽셀 {np.count_nonzero(m)}개 ({np.count_nonzero(m) / m.size * 100:.2f}%), "
          f"덩어리 {n}개, 넓이 10 미만 덩어리 {int((areas < 10).sum())}개")

    dets = detect_objects(closed, cfg.motion.min_area, cfg.motion.max_area_ratio)
    big = max(dets, key=lambda d: d.area)
    x0, y0 = max(0, big.x - 12), max(0, big.y - 12)
    x1, y1 = min(raw.shape[1], big.x + big.w + 12), min(raw.shape[0], big.y + big.h + 12)
    crop = (slice(y0, y1), slice(x0, x1))
    for name, m in (("배경 차분 직후", th), ("열림 3 뒤", opened), ("닫힘 7 뒤", closed)):
        n, areas = comps(np.ascontiguousarray(m[crop]))
        p(f"  확대 영역 x {x0}~{x1 - 1}, y {y0}~{y1 - 1} ({name}): 흰 픽셀 {np.count_nonzero(m[crop])}, 덩어리 {n}")
    # 열림이 지운 점, 닫힘이 메운 칸
    removed = (th > 0) & (opened == 0)
    filled = (opened == 0) & (closed > 0)
    p(f"  전체: 열림이 지운 흰 픽셀 {int(removed.sum())}개, 닫힘이 메운 검은 픽셀 {int(filled.sum())}개")

    fig, axes = plt.subplots(1, 5, figsize=(17, 4.4), gridspec_kw=dict(width_ratios=[1, 1, 1, 1, 0.8]))
    show = [(frame[crop], "원본 (확대)"), (th[crop], "① 배경 차분 직후"),
            (opened[crop], "② 열림 3×3 뒤\n(작은 흰 점 지움)"),
            (closed[crop], "③ 닫힘 7×7 뒤 (검은 틈 메움)\n빨강: 열림이 지운 곳, 초록: 닫힘이 메운 곳")]
    for ax, (img, title) in zip(axes[:4], show):
        ax.imshow(rgb(img) if img.ndim == 3 else img, cmap="gray", interpolation="nearest")
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    # 열림이 지운 곳(빨강)과 닫힘이 메운 곳(초록)을 ③ 위에 표시
    ov = np.zeros((*closed[crop].shape, 4))
    ov[removed[crop]] = (1, 0.1, 0.1, 0.9)
    ov[filled[crop]] = (0.1, 0.9, 0.1, 0.9)
    axes[3].imshow(ov, interpolation="nearest")
    ax = axes[4]
    ax.axis("off")
    ax.set_title("커널 모양 (1 = 이웃으로 보는 칸)", fontsize=11)
    ax.imshow(np.pad(k3, 2), cmap="Greys", extent=(0, 7, 15, 8), vmin=0, vmax=1.5)
    ax.imshow(k7, cmap="Greys", extent=(0, 7, 7, 0), vmin=0, vmax=1.5)
    ax.set_xlim(0, 7)
    ax.set_ylim(15, 0)
    ax.text(3.5, 15.6, "3×3 (열림)", ha="center", fontsize=10)
    ax.text(3.5, 7.6, "7×7 (닫힘)", ha="center", fontsize=10)
    save(fig, FIG / "mech_morphology.png")
    return dict(frame=frame, closed=closed, dets=dets, big=big)


# =========================================================================== 3. 윤곽선과 무게중심
def contour(info: dict) -> None:
    p("=" * 70)
    p("3. 윤곽선·면적·박스·중심점 (figures/mech_contour.png)")
    closed, frame, big = info["closed"], info["frame"], info["big"]
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    areas = sorted((cv2.contourArea(c) for c in contours), reverse=True)
    p(f"바깥 윤곽선 {len(contours)}개, 넓이(큰 순): {', '.join(f'{a:g}' for a in areas)}")
    p(f"  면적 40 미만으로 버린 것 {sum(a < 40 for a in areas)}개, 남은 감지 {len(info['dets'])}개")
    c = max(contours, key=cv2.contourArea)
    m = cv2.moments(c)
    p(f"가장 큰 덩어리: 윤곽선 점 {len(c)}개(CHAIN_APPROX_SIMPLE, 곧은 구간은 양 끝점만), 넓이 m00 = {m['m00']:g}")
    p(f"  m10 = {m['m10']:.0f}, m01 = {m['m01']:.0f}")
    p(f"  중심 x = m10 / m00 = {m['m10'] / m['m00']:.1f}, 중심 y = m01 / m00 = {m['m01'] / m['m00']:.1f}")
    x, y, w, h = cv2.boundingRect(c)
    p(f"  박스 (x, y, 폭, 높이) = ({x}, {y}, {w}, {h}), 박스 가운데 = ({x + w / 2:.1f}, {y + h / 2:.1f})")
    p(f"  Detection: 중심 ({big.cx:.1f}, {big.cy:.1f}), 넓이 {big.area:g}")
    ys, xs = np.nonzero(closed[y:y + h, x:x + w])
    p(f"  참고: 박스 안 흰 픽셀 {len(xs)}개의 평균 좌표 ({xs.mean() + x:.1f}, {ys.mean() + y:.1f})")

    pad = 10
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(closed.shape[1], x + w + pad), min(closed.shape[0], y + h + pad)
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.2))
    axes[0].imshow(closed, cmap="gray")
    for cc in contours:
        a = cv2.contourArea(cc)
        pts = cc.reshape(-1, 2)
        col = "#2ca02c" if a >= 40 else "#d62728"
        axes[0].plot(np.r_[pts[:, 0], pts[0, 0]], np.r_[pts[:, 1], pts[0, 1]], color=col, lw=1.3)
        bx, by, _, _ = cv2.boundingRect(cc)
        axes[0].text(bx, by - 3, f"{a:g}", color=col, fontsize=8)
    axes[0].set_title("윤곽선과 넓이 (초록: 40 이상 남김, 빨강: 버림)", fontsize=11)
    axes[0].axis("off")
    ax = axes[1]
    ax.imshow(closed[y0:y1, x0:x1], cmap="gray", extent=(x0 - 0.5, x1 - 0.5, y1 - 0.5, y0 - 0.5), interpolation="nearest")
    pts = c.reshape(-1, 2)
    ax.plot(np.r_[pts[:, 0], pts[0, 0]], np.r_[pts[:, 1], pts[0, 1]], "-o", color="#2ca02c", ms=3, lw=1.5, label=f"윤곽선 점 {len(pts)}개")
    ax.add_patch(Rectangle((x - 0.5, y - 0.5), w, h, fill=False, ec="#ffbf00", lw=2, label=f"박스 {w}×{h}"))
    ax.plot(big.cx, big.cy, "o", color="#d62728", ms=9, label=f"무게중심 ({big.cx:.1f}, {big.cy:.1f})")
    ax.plot(x + w / 2, y + h / 2, "x", color="#1f77b4", ms=9, mew=2, label=f"박스 가운데 ({x + w / 2:.1f}, {y + h / 2:.1f})")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.32), fontsize=9, ncol=2)
    ax.set_title("가장 큰 덩어리 확대", fontsize=11)
    ax = axes[2]
    ax.axis("off")
    txt = (f"넓이 m00 = 윤곽선 안쪽 넓이 = {m['m00']:g}\n\n"
           f"m10 = Σ x  (안쪽 모든 점의 x를 더함)\n     = {m['m10']:.0f}\n"
           f"m01 = Σ y = {m['m01']:.0f}\n\n"
           f"중심 x = m10 ÷ m00 = {m['m10']:.0f} ÷ {m['m00']:g}\n       = {m['m10'] / m['m00']:.1f}\n"
           f"중심 y = m01 ÷ m00 = {m['m01'] / m['m00']:.1f}\n\n"
           "→ 덩어리 안 모든 점의 '평균 위치'.\n박스 가운데는 가장 바깥 네 끝만으로\n정해지지만, 무게중심은 모든 점을 쓴다.")
    ax.text(0.02, 0.98, txt, va="top", fontsize=11, family="AppleGothic")
    ax.set_title("무게중심 계산 (cv2.moments)", fontsize=11)
    save(fig, FIG / "mech_contour.png")


# =========================================================================== 4. 거리 행렬과 할당
def assignment(frames: list[np.ndarray]) -> None:
    p("=" * 70)
    p(f"4. 거리 행렬·막기·Greedy vs Hungarian (figures/mech_assign.png), {FRAME_ASSIGN}프레임")
    captured = {}

    def hook(i, tr, dets, frame):
        if i == FRAME_ASSIGN and tr.tracks and dets:
            captured["tracks"] = [(t.key, t.tid, t.match_point(), t.disappeared) for t in tr.tracks]
            captured["dets"] = [d.centroid for d in dets]
            captured["cost"] = tr.cost_matrix(dets, frame)
            captured["frame"] = frame.copy()

    rec = StepRecorder(AppConfig())
    for f in frames[:FRAME_ASSIGN + 1]:
        rec.step(f, hook)
    cost = captured["cost"]
    tracks, dets = captured["tracks"], captured["dets"]
    n, m = cost.shape
    pairs_g = sorted((r, c) for r, c in greedy(cost) if cost[r, c] < BLOCKED)
    pairs_h = sorted(hungarian_gated(cost, 40.0))
    name = [f"T{k}(ID {tid})" if tid else f"T{k}(후보)" for k, tid, _, _ in tracks]
    p(f"트랙 {n}개 × 감지 {m}개 = {n * m}칸, 40px 넘어 막힌 칸 {int((cost >= BLOCKED).sum())}개")
    for i, (k, tid, pt, dis) in enumerate(tracks):
        row = "  ".join("  막힘" if v >= BLOCKED else f"{v:6.1f}" for v in cost[i])
        p(f"  {name[i]:12s} ({pt[0]:6.1f},{pt[1]:6.1f}) 안 보인 {dis}: {row}")
    for j, (cx, cy) in enumerate(dets):
        p(f"  d{j}: ({cx:.1f}, {cy:.1f})")
    sg = sum(cost[r, c] for r, c in pairs_g)
    sh = sum(cost[r, c] for r, c in pairs_h)
    p("Greedy 순서 (작은 칸부터, 쓴 행·열은 다시 안 씀): " +
      ", ".join(f"{name[r]}→d{c} {cost[r, c]:.1f}" for r, c in sorted(pairs_g, key=lambda rc: cost[rc])))
    p(f"  합 {sg:.1f}")
    p("Hungarian (짝 수는 같게, 합이 가장 작게): " + ", ".join(f"{name[r]}→d{c} {cost[r, c]:.1f}" for r, c in pairs_h))
    p(f"  합 {sh:.1f}")
    diff_rows = sorted({r for r, c in pairs_g} ^ {r for r, c in pairs_h} | {r for (r, c) in set(pairs_g) ^ set(pairs_h)})
    p(f"  다르게 고른 트랙: {[name[r] for r in diff_rows]}")

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), gridspec_kw=dict(width_ratios=[1.1, 1, 1]))
    ax = axes[0]
    ax.imshow(rgb(captured["frame"]))
    for i, (k, tid, pt, dis) in enumerate(tracks):
        ax.plot(*pt, "s", mfc="none", mec="#ffbf00", ms=9, mew=2)
        ax.text(pt[0] + 4, pt[1] - 4, name[i].split("(")[0], color="#ffbf00", fontsize=9)
    for j, (cx, cy) in enumerate(dets):
        ax.plot(cx, cy, "o", color="#00d0ff", ms=6)
        ax.text(cx + 4, cy + 10, f"d{j}", color="#00d0ff", fontsize=9)
    allx = [pt[0] for _, _, pt, _ in tracks] + [d[0] for d in dets]
    ally = [pt[1] for _, _, pt, _ in tracks] + [d[1] for d in dets]
    ax.set_xlim(min(allx) - 25, max(allx) + 30)
    ax.set_ylim(max(ally) + 20, min(ally) - 20)
    ax.set_title(f"{FRAME_ASSIGN}프레임 확대: 노랑 = 지난 트랙, 파랑 = 이번 감지", fontsize=11)
    ax.axis("off")
    for ax, pairs, title in ((axes[1], pairs_g, f"Greedy: 작은 칸부터 → 합 {sg:.1f}"),
                             (axes[2], pairs_h, f"Hungarian: 합이 최소 → 합 {sh:.1f}")):
        shown = np.where(cost >= BLOCKED, np.nan, cost)
        ax.imshow(shown, cmap="YlGnBu_r", vmin=0, vmax=40)
        for i in range(n):
            for j in range(m):
                v = cost[i, j]
                ax.text(j, i, "막힘" if v >= BLOCKED else f"{v:.1f}", ha="center", va="center",
                        fontsize=10, color="#999" if v >= BLOCKED else "black")
        for r, c in pairs:
            ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, ec="#d62728", lw=3))
        ax.set_xticks(range(m))
        ax.set_xticklabels([f"d{j}" for j in range(m)])
        ax.set_yticks(range(n))
        ax.set_yticklabels(name)
        ax.set_title(title, fontsize=11)
    save(fig, FIG / "mech_assign.png")


# =========================================================================== 5. ID의 일생
def id_life(frames: list[np.ndarray]) -> None:
    p("=" * 70)
    p("5. 후보 -> ID -> 사라짐 -> 삭제 (figures/mech_id_life.png)")
    cfg = AppConfig()
    rec = StepRecorder(cfg)
    state = defaultdict(dict)        # key -> {frame: (상태, 값)}
    tid_of = {}
    for i, f in enumerate(frames):
        rec.step(f)
        for t in rec.an.tracker.tracks:
            if t.tid is not None:
                tid_of[t.key] = t.tid
            if t.disappeared == 0:
                state[t.key][i] = ("id" if t.tid is not None else "cand", t.hits)
            else:
                state[t.key][i] = ("miss", t.disappeared)
    # 사라짐 15프레임을 넘겨 지워진 ID 트랙을 하나 고른다
    deleted = []
    for k, st in state.items():
        if k in tid_of:
            last = max(st)
            if st[last][0] == "miss" and st[last][1] == cfg.tracker.max_disappeared and last < len(frames) - 1:
                deleted.append((last, k))
    last, kdel = deleted[0]
    lo, hi = last - 45, last + 4
    keys = [k for k, st in state.items() if any(lo <= f <= hi for f in st)]
    # 그 구간에서 ID를 새로 받은 트랙 하나와, 잠깐 놓쳤다가 다시 이은 트랙 하나를 함께 보여 준다
    born = [k for k in keys if k in tid_of and min(state[k]) >= lo]
    gap = [k for k in keys if k in tid_of and any(v[0] == "miss" for f, v in state[k].items() if lo <= f <= hi)
           and any(v[0] == "id" for f, v in state[k].items() if f > min(ff for ff, vv in state[k].items() if vv[0] == "miss" and lo <= ff <= hi))]
    cands = [k for k in keys if k not in tid_of]
    rows = [kdel] + born[:1] + [k for k in gap if k not in (kdel, *born[:1])][:1] + cands[:2]
    for k in rows:
        st = state[k]
        frs = sorted(f for f in st if lo <= f <= hi)
        first_id = next((f for f in sorted(st) if st[f][0] == "id"), None)
        desc = f"T{k}" + (f"(ID {tid_of[k]})" if k in tid_of else "(후보로 끝남)")
        p(f"  {desc}: 구간 안 {frs[0]}~{frs[-1]}프레임, 처음 생김 {min(st)}, ID 받음 {first_id}, 마지막 {max(st)} "
          f"{'(사라짐 ' + str(st[max(st)][1]) + ')' if st[max(st)][0] == 'miss' else ''}")
        if k == kdel:
            miss_start = max(f for f in st if st[f][0] != "miss") + 1
            p(f"    {miss_start}프레임부터 짝 없음 1, 2, ..., 15 -> {last + 1}프레임에 16이 되어 삭제")
        if k in born[:1]:
            seq = [st[f] for f in sorted(st)[:6]]
            p(f"    처음 6프레임 (상태, 매칭 횟수): {seq}")

    colors = {"cand": "#bbbbbb", "id": "#2ca02c", "miss": "#ff9f1c"}
    fig, ax = plt.subplots(figsize=(15, 0.8 + 0.75 * len(rows)))
    for r, k in enumerate(rows):
        for f, (s, v) in state[k].items():
            if lo <= f <= hi:
                ax.add_patch(Rectangle((f - 0.5, r - 0.4), 1, 0.8, color=colors[s]))
                if s == "miss" or (s == "cand") or (s == "id" and v <= cfg.tracker.min_hits + 1):
                    ax.text(f, r, str(v), ha="center", va="center", fontsize=7)
        end = max(state[k])
        if end < hi and k in tid_of and state[k][end][0] == "miss":
            ax.text(end + 1, r, "x 삭제", va="center", fontsize=9, color="#d62728")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"T{k}" + (f" (ID {tid_of[k]})" if k in tid_of else " (후보)") for k in rows])
    ax.set_xlim(lo - 0.5, hi + 3)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlabel("프레임 번호")
    for s, lab in (("cand", "후보 (숫자 = 매칭 횟수)"), ("id", "ID 있음, 이번에 보임"), ("miss", "안 보임 (숫자 = 연속 안 보인 프레임)")):
        ax.add_patch(Rectangle((0, 0), 0, 0, color=colors[s], label=lab))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25 - 0.1 / len(rows)), ncol=3, fontsize=9)
    ax.set_title("트랙 상태 타임라인: 3번 매칭되면 ID, 15프레임 넘게 안 보이면 삭제", fontsize=12)
    save(fig, FIG / "mech_id_life.png")


# =========================================================================== 6. 칼만 한 걸음
def kalman_step(frames: list[np.ndarray]) -> None:
    p("=" * 70)
    p("6. 칼만 필터 예측·보정 (figures/mech_kalman_step.png)")
    cfg = AppConfig(tracker=TrackerConfig(use_kalman=True))
    rec = StepRecorder(cfg)
    hist = defaultdict(list)          # key -> [(frame, 예측 x, y, 측정 x, y, 보정 x, y, vx, vy, K_x, P_xx 예측)]
    for i, f in enumerate(frames):
        before = {t.key: (t.kf.statePost.copy(), t.kf.errorCovPost.copy()) for t in rec.an.tracker.tracks}
        rec.step(f)
        for t in rec.an.tracker.tracks:
            if t.key in before and t.disappeared == 0 and t.predicted is not None:
                sp = t.kf.statePost
                hist[t.key].append((i, *t.predicted, *t.centroid, float(sp[0, 0]), float(sp[1, 0]),
                                    float(sp[2, 0]), float(sp[3, 0]), float(t.kf.gain[0, 0]),
                                    float(t.kf.errorCovPre[0, 0]), before[t.key][0].ravel().tolist()))
    key = max(hist, key=lambda k: len(hist[k]))
    h = hist[key]
    p(f"가장 오래 이어진 트랙 T{key}: 측정 {len(h)}번")
    p("상태 = [x, y, 속도 x, 속도 y], 전이 F: x <- x + 속도 x, 속도는 그대로. Q = diag(0.01, 0.01, 0.05, 0.05), R = 4·I")
    for s in (0, 1, 2, 10, len(h) // 2):
        fr, prx, pry, mx, my, cx, cy, vx, vy, K, Ppre, prev = h[s]
        p(f"  {s + 1}번째 측정 ({fr}프레임): 이전 x {prev[0]:.2f}, 속도 {prev[2]:+.2f} -> 예측 x {prx:.2f} "
          f"(분산 P {Ppre:.2f}) | 측정 x {mx:.2f} | 이득 K = P / (P + R) = {Ppre:.2f} / ({Ppre:.2f} + 4) = {K:.3f} "
          f"| 보정 x = {prx:.2f} + {K:.3f} × ({mx:.2f} - {prx:.2f}) = {cx:.2f}, 새 속도 {vx:+.2f}")
    Ks = np.array([r[9] for r in h])
    p(f"  이득 K: 첫 측정 {Ks[0]:.3f} -> 10번째 {Ks[9]:.3f} -> 마지막 {Ks[-1]:.3f} (예측을 믿는 쪽으로 수렴)")
    err_pred = np.array([np.hypot(r[1] - r[3], r[2] - r[4]) for r in h])
    p(f"  이 트랙에서 예측과 측정의 평균 거리 {err_pred.mean():.2f}px (최대 {err_pred.max():.2f}px)")

    n = min(60, len(h))
    fr = [r[0] for r in h[:n]]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 4.6), gridspec_kw=dict(width_ratios=[1.7, 1]))
    ax1.plot(fr, [r[3] for r in h[:n]], "o", color="#333", ms=4, label="측정 (감지 중심 x)")
    ax1.plot(fr, [r[1] for r in h[:n]], "s", mfc="none", color="#ff7f0e", ms=6, label="예측 (보기 전에 x + 속도)")
    ax1.plot(fr, [r[5] for r in h[:n]], "-", color="#1f77b4", lw=2, label="보정 (예측과 측정을 K로 섞음)")
    ax1.set_xlabel("프레임 번호")
    ax1.set_ylabel("x 좌표 (픽셀)")
    ax1.set_title(f"T{key}의 처음 {n}번 측정: 예측 → 측정 → 보정", fontsize=11)
    ax1.legend(fontsize=9)
    ax2.plot(np.arange(1, len(Ks) + 1), Ks, color="#2ca02c", lw=2)
    ax2.set_xscale("log")
    plain_log_axis(ax2, "x")
    ax2.set_xlabel("측정 횟수 (로그)")
    ax2.set_ylabel("이득 K (위치 x)")
    ax2.set_ylim(0, 1)
    ax2.set_title("K: 1에 가까우면 측정을, 0에 가까우면 예측을 믿는다\n(튀는 곳: 몇 프레임 안 보여 예측만 반복 → 불확실성 P가 커짐)", fontsize=10)
    ax2.annotate(f"{Ks[0]:.2f}", (1, Ks[0]), textcoords="offset points", xytext=(8, -4), fontsize=9)
    ax2.annotate(f"{Ks[-1]:.2f}", (len(Ks), Ks[-1]), textcoords="offset points", xytext=(-30, 8), fontsize=9)
    save(fig, FIG / "mech_kalman_step.png")


# =========================================================================== 7. ORB: FAST와 피라미드
CIRCLE = [(0, -3), (1, -3), (2, -2), (3, -1), (3, 0), (3, 1), (2, 2), (1, 3),
          (0, 3), (-1, 3), (-2, 2), (-3, 1), (-3, 0), (-3, -1), (-2, -2), (-1, -3)]


def longest_run(flags: list[bool]) -> int:
    best = cur = 0
    for v in flags + flags:            # 원이므로 한 바퀴 이어 붙여 센다
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return min(best, len(flags))


def orb_fast() -> None:
    p("=" * 70)
    p("7. ORB 특징점: FAST 검사와 피라미드 (figures/mech_orb_fast.png)")
    img = cv2.imread(str(TARGET))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(nfeatures=FeatureConfig().n_features)
    kps = orb.detect(gray, None)
    t = orb.getFastThreshold()
    p(f"ORB 기본값: FAST 임계값 {t}, 피라미드 {orb.getNLevels()}층, 층마다 {orb.getScaleFactor():.1f}배 축소, "
      f"패치 {orb.getPatchSize()}, 가장자리 {orb.getEdgeThreshold()}px 제외, 점수 Harris")
    levels = np.bincount([k.octave for k in kps], minlength=orb.getNLevels())
    p(f"box.png {gray.shape[1]}×{gray.shape[0]}에서 특징점 {len(kps)}개, 층별: " +
      ", ".join(f"{i}층 {c}" for i, c in enumerate(levels)))
    # 0층에서 반응이 가장 큰 점 하나로 FAST 검사를 손으로 다시 한다
    k0 = max((k for k in kps if k.octave == 0), key=lambda k: k.response)
    cx, cy = int(round(k0.pt[0])), int(round(k0.pt[1]))
    c = int(gray[cy, cx])
    ring = [int(gray[cy + dy, cx + dx]) for dx, dy in CIRCLE]
    bright = [v > c + t for v in ring]
    dark = [v < c - t for v in ring]
    rb, rd = longest_run(bright), longest_run(dark)
    p(f"0층 Harris 점수 1등 점 ({cx}, {cy}): 가운데 밝기 {c}, 기준 {c - t} 미만이면 '어두움', {c + t} 초과면 '밝음'")
    p(f"  원 16칸: {ring}")
    p(f"  밝음 {sum(bright)}칸(가장 긴 연속 {rb}), 어두움 {sum(dark)}칸(가장 긴 연속 {rd}) "
      f"-> 연속 9칸 이상이 있으므로 모서리" if max(rb, rd) >= 9 else "  -> 9칸 연속 없음")
    # 평평한 곳과 곧은 테두리의 예
    def fast_at(x, y):
        cc = int(gray[y, x])
        rr = [int(gray[y + dy, x + dx]) for dx, dy in CIRCLE]
        return cc, rr, longest_run([v > cc + t for v in rr]), longest_run([v < cc - t for v in rr])
    flat = None
    for y in range(10, gray.shape[0] - 10, 3):
        for x in range(10, gray.shape[1] - 10, 3):
            cc, rr, a, b = fast_at(x, y)
            if np.ptp(rr) < 6 and flat is None:
                flat = (x, y, cc, rr, a, b)
    p(f"  비교: 평평한 곳 ({flat[0]}, {flat[1]}) 가운데 {flat[2]}, 원 16칸 최대-최소 {np.ptp(flat[3])} -> 밝음·어두움 연속 {flat[4]}, {flat[5]}칸 -> 아님")

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4), gridspec_kw=dict(width_ratios=[1.3, 1.1, 1]))
    ax = axes[0]
    ax.imshow(gray, cmap="gray")
    cols = plt.cm.viridis(np.linspace(0, 1, orb.getNLevels()))
    for k in kps:
        ax.add_patch(plt.Circle(k.pt, k.size / 2, fill=False, ec=cols[k.octave], lw=0.6))
    ax.plot(cx, cy, "r+", ms=14, mew=2)
    ax.set_title(f"box.png 특징점 {len(kps)}개 (원 크기 = 찾은 층의 크기)", fontsize=11)
    ax.axis("off")
    ax = axes[1]
    r = 5
    patch = gray[cy - r:cy + r + 1, cx - r:cx + r + 1]
    ax.imshow(patch, cmap="gray", vmin=0, vmax=255, extent=(-r - 0.5, r + 0.5, r + 0.5, -r - 0.5))
    for (dx, dy), v, bb, dd in zip(CIRCLE, ring, bright, dark):
        col = "#ffbf00" if bb else ("#1f77b4" if dd else "#999")
        ax.add_patch(Rectangle((dx - 0.5, dy - 0.5), 1, 1, fill=False, ec=col, lw=2.5))
        ax.text(dx, dy, str(v), ha="center", va="center", fontsize=8, color="white" if v < 128 else "black")
    ax.add_patch(Rectangle((-0.5, -0.5), 1, 1, fill=False, ec="#d62728", lw=2.5))
    ax.text(0, 0, str(c), ha="center", va="center", fontsize=9, color="#d62728")
    ax.set_title(f"FAST: 원 16칸을 가운데 {c} ± {t}와 비교\n노랑 = 밝음({c + t} 초과) {sum(bright)}칸, "
                 f"파랑 = 어두움({c - t} 미만) {sum(dark)}칸, 연속 최대 {max(rb, rd)}칸 (9칸 이상이면 모서리)", fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    ax = axes[2]
    sizes = [(gray.shape[1] / orb.getScaleFactor() ** i, gray.shape[0] / orb.getScaleFactor() ** i)
             for i in range(orb.getNLevels())]
    ax.bar(range(len(levels)), levels, color=cols)
    for i, cnum in enumerate(levels):
        ax.text(i, cnum + 3, f"{cnum}\n{sizes[i][0]:.0f}×{sizes[i][1]:.0f}", ha="center", fontsize=8)
    ax.set_xlabel("피라미드 층 (층마다 1.2배 작게)")
    ax.set_ylabel("특징점 수")
    ax.set_ylim(0, levels.max() * 1.3)
    ax.set_title("같은 물체가 멀리(작게) 보여도 찾도록\n작게 줄인 사진 8장에서 모두 찾는다", fontsize=11)
    save(fig, FIG / "mech_orb_fast.png")


# =========================================================================== 8~10. BRIEF, 비율 검사, RANSAC
def orb_match() -> None:
    p("=" * 70)
    p("8. ORB 기술자·해밍 거리 (figures/mech_orb_brief.png)")
    tgt = cv2.cvtColor(cv2.imread(str(TARGET)), cv2.COLOR_BGR2GRAY)
    scn = cv2.cvtColor(cv2.imread(str(SCENE)), cv2.COLOR_BGR2GRAY)
    cfg = FeatureConfig()
    orb = cv2.ORB_create(nfeatures=cfg.n_features)
    kp_t, des_t = orb.detectAndCompute(tgt, None)
    kp_s, des_s = orb.detectAndCompute(scn, None)
    knn = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(des_t, des_s, k=2)
    good = [a for a, b in knn if a.distance < cfg.ratio * b.distance]
    src = np.float32([kp_t[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp_s[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, cfg.ransac_threshold)
    inl = mask.ravel().astype(bool)
    # TargetMatcher와 같은 결과인지 확인
    res = TargetMatcher(cv2.imread(str(TARGET)), cfg).match(cv2.imread(str(SCENE)))
    p(f"등록 {len(kp_t)}점, 장면 {len(kp_s)}점, 비율 검사 통과 {len(good)}쌍, inlier {int(inl.sum())} "
      f"(TargetMatcher: {res.good_matches}쌍, inlier {res.inliers})")

    good_q = [g.queryIdx for g in good]
    inl_q = {q for q, ok in zip(good_q, inl) if ok}
    # README 표의 예(1등 56, 2등 76)는 비율 검사는 통과했지만 RANSAC에서 outlier가 된 쌍이다
    for a, b in knn:
        if a.distance == 56 and b.distance == 76:
            p(f"README 예시 쌍 등록점 #{a.queryIdx}: 1등 56 < 0.75 × 76 = 57.0 통과, RANSAC inlier {a.queryIdx in inl_q}")
    # 그림 예시: inlier 중 1등 거리가 중앙값인 쌍
    cand = sorted(((a, b) for a, b in knn if a.queryIdx in inl_q), key=lambda ab: ab[0].distance)
    a, b = cand[len(cand) // 2]
    bt = np.unpackbits(des_t[a.queryIdx])
    b1 = np.unpackbits(des_s[a.trainIdx])
    b2 = np.unpackbits(des_s[b.trainIdx])
    d1, d2 = int((bt != b1).sum()), int((bt != b2).sum())
    assert d1 == a.distance and d2 == b.distance
    kt, ks1, ks2 = kp_t[a.queryIdx], kp_s[a.trainIdx], kp_s[b.trainIdx]
    is_inlier = a.queryIdx in inl_q
    p(f"예시 등록점 #{a.queryIdx} ({kt.pt[0]:.0f}, {kt.pt[1]:.0f}), 방향 {kt.angle:.1f}도, {kt.octave}층")
    p(f"  1등 장면점 #{a.trainIdx} ({ks1.pt[0]:.0f}, {ks1.pt[1]:.0f}) 방향 {ks1.angle:.1f}도: 다른 비트 {d1}/256")
    p(f"  2등 장면점 #{b.trainIdx} ({ks2.pt[0]:.0f}, {ks2.pt[1]:.0f}) 방향 {ks2.angle:.1f}도: 다른 비트 {d2}/256")
    p(f"  비율 검사: {d1} < 0.75 × {d2} = {0.75 * d2:.1f} -> {'통과' if d1 < 0.75 * d2 else '탈락'}, RANSAC inlier {is_inlier}")
    p(f"  방향 차이 {((ks1.angle - kt.angle + 180) % 360) - 180:+.1f}도: 기술자를 이 방향 기준으로 뽑아서, 물체가 돌아도 같은 비트가 나온다")
    rnd = np.random.default_rng(0)
    pairs = [(int((np.unpackbits(des_t[rnd.integers(len(kp_t))]) != np.unpackbits(des_s[rnd.integers(len(kp_s))])).sum()))
             for _ in range(2000)]
    p(f"  참고: 아무 등록점·장면점 2000쌍의 해밍 거리 평균 {np.mean(pairs):.1f} (무작위면 128 근처)")

    fig = plt.figure(figsize=(16, 6.2))
    gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 0.08, 1.5])

    def patch(img, k, ax, title, col):
        r = int(k.size / 2 + 6)
        x, y = int(k.pt[0]), int(k.pt[1])
        y0, y1, x0, x1 = max(0, y - r), y + r + 1, max(0, x - r), x + r + 1
        ax.imshow(img[y0:y1, x0:x1], cmap="gray", extent=(x0 - 0.5, x1 - 0.5, min(y1, img.shape[0]) - 0.5, y0 - 0.5))
        ax.add_patch(plt.Circle(k.pt, k.size / 2, fill=False, ec=col, lw=1.5))
        th = np.deg2rad(k.angle)
        ax.annotate("", xy=(k.pt[0] + np.cos(th) * k.size / 2, k.pt[1] + np.sin(th) * k.size / 2), xytext=k.pt,
                    arrowprops=dict(arrowstyle="->", color=col, lw=2))
        ax.set_title(title, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])

    patch(tgt, kt, fig.add_subplot(gs[0, 0]), f"등록점 (방향 {kt.angle:.0f}°)", "#2ca02c")
    patch(scn, ks1, fig.add_subplot(gs[0, 1]), f"1등 후보 (방향 {ks1.angle:.0f}°)", "#1f77b4")
    patch(scn, ks2, fig.add_subplot(gs[0, 2]), f"2등 후보 (방향 {ks2.angle:.0f}°)", "#d62728")
    for col, bits, title in ((0, bt, "등록점 256비트"), (1, bt != b1, f"등록 XOR 1등: 다른 비트 {d1}"),
                             (2, bt != b2, f"등록 XOR 2등: 다른 비트 {d2}")):
        ax = fig.add_subplot(gs[1, col])
        ax.imshow(bits.reshape(16, 16), cmap="Greys", vmin=0, vmax=1.3, interpolation="nearest")
        ax.set_title(title, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    ax = fig.add_subplot(gs[:, 4])
    ax.axis("off")
    txt = ("기술자 = 점 주변 패치 안에서 미리 정한\n256쌍 (p, q)의 밝기를 비교한 결과\n"
           "  p가 q보다 어두우면 1, 아니면 0\n\n"
           "패치는 점의 '방향'(밝기 무게중심 쪽,\n화살표)에 맞춰 돌려서 읽는다\n→ 물체가 돌아도 같은 비트\n\n"
           f"해밍 거리 = 서로 다른 비트 수\n  1등 {d1}, 2등 {d2} (무작위 쌍 평균 {np.mean(pairs):.0f})\n\n"
           f"비율 검사: {d1}이 0.75 × {d2} = {0.75 * d2:.1f}보다 작다\n→ 1등이 확실히 가까워 통과")
    ax.text(0, 0.95, txt, va="top", fontsize=11)
    save(fig, FIG / "mech_orb_brief.png")

    # ------------------------------------------------------------------ 9. 비율 검사
    p("=" * 70)
    p("9. 비율 검사 (figures/mech_ratio.png)")
    d1s = np.array([a.distance for a, b in knn])
    d2s = np.array([b.distance for a, b in knn])
    passed = d1s < cfg.ratio * d2s
    is_in = np.array([a.queryIdx in inl_q for a, b in knn])
    p(f"등록점 {len(knn)}개 모두 1등·2등이 있음. 통과 {int(passed.sum())}개, 그중 inlier {int(is_in.sum())}개")
    p(f"  통과한 점의 1등 거리 중앙값 {np.median(d1s[passed]):.0f}, 탈락한 점 {np.median(d1s[~passed]):.0f}")
    p(f"  1등 거리만으로 거르면? 1등 < 50인 점 {int((d1s < 50).sum())}개 중 inlier {int(is_in[d1s < 50].sum())}개 / "
      f"1등 < 64인 점 {int((d1s < 64).sum())}개 중 inlier {int(is_in[d1s < 64].sum())}개")
    p(f"  비율 0.8로 늘리면 통과 {int((d1s < 0.8 * d2s).sum())}개, 0.7이면 {int((d1s < 0.7 * d2s).sum())}개")
    fig, ax = plt.subplots(figsize=(8.5, 6.2))
    ax.scatter(d2s[~passed], d1s[~passed], s=10, color="#bbb", label=f"탈락 {int((~passed).sum())}개 (1등·2등이 비슷 = 헷갈림)")
    ax.scatter(d2s[passed & ~is_in], d1s[passed & ~is_in], s=40, color="#d62728", marker="x",
               label=f"통과했지만 RANSAC outlier {int((passed & ~is_in).sum())}개")
    ax.scatter(d2s[is_in], d1s[is_in], s=28, color="#2ca02c", label=f"통과 + RANSAC inlier {int(is_in.sum())}개")
    xs = np.linspace(0, d2s.max() + 5, 10)
    ax.plot(xs, cfg.ratio * xs, "k--", lw=1.2, label="1등 = 0.75 × 2등 (이 선보다 아래만 통과)")
    ax.plot(xs, xs, ":", color="#888", lw=1)
    ax.set_xlabel("2등 후보까지 해밍 거리")
    ax.set_ylabel("1등 후보까지 해밍 거리")
    ax.set_xlim(0, d2s.max() + 5)
    ax.set_ylim(0, d1s.max() + 5)
    ax.legend(fontsize=9, loc="upper left")
    ax.set_title(f"등록점 {len(knn)}개의 1등·2등 거리: 비율 검사가 '헷갈리는 점'을 걸러 낸다", fontsize=11)
    save(fig, FIG / "mech_ratio.png")

    # ------------------------------------------------------------------ 10. RANSAC
    p("=" * 70)
    p("10. RANSAC 호모그래피 (figures/mech_ransac.png)")
    s2, d2p = src.reshape(-1, 2), dst.reshape(-1, 2)
    proj = cv2.perspectiveTransform(src, H).reshape(-1, 2)
    err = np.linalg.norm(proj - d2p, axis=1)
    p(f"최종 H로 옮긴 위치와 실제 위치의 거리(재투영 오차): inlier {int(inl.sum())}쌍 중앙값 {np.median(err[inl]):.2f}px, "
      f"최대 {err[inl].max():.2f}px / outlier {int((~inl).sum())}쌍: {', '.join(f'{e:.1f}' for e in err[~inl])}px")
    rng = np.random.default_rng(0)
    trials = 1000
    counts, samples = [], []
    for _ in range(trials):
        idx = rng.choice(len(good), 4, replace=False)
        try:
            Hs = cv2.getPerspectiveTransform(s2[idx].astype(np.float32), d2p[idx].astype(np.float32))
        except cv2.error:
            counts.append(0)
            samples.append(idx)
            continue
        e = np.linalg.norm(cv2.perspectiveTransform(src, Hs).reshape(-1, 2) - d2p, axis=1)
        counts.append(int((e < cfg.ransac_threshold).sum()))
        samples.append(idx)
    counts = np.array(counts)
    has_out = np.array([(~inl[i]).any() for i in samples])
    p(f"설명용 재현: 4쌍을 무작위로 {trials}번 뽑아 H를 만들고 5px 안에 드는 쌍을 셈 (seed 0)")
    p(f"  outlier가 섞인 뽑기 {int(has_out.sum())}번: 맞는 쌍 중앙값 {np.median(counts[has_out]):.0f}, 최대 {counts[has_out].max()}")
    p(f"  inlier만 뽑은 {int((~has_out).sum())}번: 맞는 쌍 중앙값 {np.median(counts[~has_out]):.0f}, 최대 {counts[~has_out].max()}")
    p(f"  가장 많이 맞은 뽑기: {counts.max()}쌍 (OpenCV findHomography inlier {int(inl.sum())})")
    w = inl.mean()
    for ww in (w, 0.5, 0.3, 0.1):
        nn = np.log(1 - 0.99) / np.log(1 - ww ** 4)
        p(f"  inlier 비율 {ww:.2f}일 때 99% 확률로 한 번은 inlier만 뽑으려면 {nn:.0f}번")

    fig, axes = plt.subplots(1, 3, figsize=(17, 5), gridspec_kw=dict(width_ratios=[1.6, 1, 1]))
    ax = axes[0]
    tgt_c = cv2.cvtColor(tgt, cv2.COLOR_GRAY2RGB)
    scn_c = cv2.cvtColor(scn, cv2.COLOR_GRAY2RGB)
    hh = max(tgt.shape[0], scn.shape[0])
    canvas = np.full((hh, tgt.shape[1] + scn.shape[1], 3), 255, np.uint8)
    canvas[:tgt.shape[0], :tgt.shape[1]] = tgt_c
    canvas[:scn.shape[0], tgt.shape[1]:] = scn_c
    ax.imshow(canvas)
    for (a0, b0), ok in zip(zip(s2, d2p), inl):
        ax.plot([a0[0], b0[0] + tgt.shape[1]], [a0[1], b0[1]], "-", color="#2ca02c" if ok else "#d62728",
                lw=0.8 if ok else 2)
    quad = cv2.perspectiveTransform(np.float32([[0, 0], [tgt.shape[1], 0], [tgt.shape[1], tgt.shape[0]],
                                                [0, tgt.shape[0]]]).reshape(-1, 1, 2), H).reshape(-1, 2)
    q = np.vstack([quad, quad[:1]])
    ax.plot(q[:, 0] + tgt.shape[1], q[:, 1], "-", color="#ffbf00", lw=2.5)
    ax.set_title(f"비율 검사 통과 {len(good)}쌍: 초록 inlier {int(inl.sum())}, 빨강 outlier {int((~inl).sum())}\n"
                 "노랑 = H로 옮긴 등록 사진의 네 모서리", fontsize=10)
    ax.axis("off")
    ax = axes[1]
    order = np.argsort(err)
    ax.bar(range(len(err)), err[order], color=["#2ca02c" if inl[i] else "#d62728" for i in order])
    ax.axhline(cfg.ransac_threshold, color="k", ls="--", lw=1)
    ax.text(1, cfg.ransac_threshold * 1.15, "허용 오차 5px", fontsize=9)
    ax.set_yscale("log")
    plain_log_axis(ax, "y")
    ax.set_xlabel("쌍 (오차 작은 순)")
    ax.set_ylabel("재투영 오차 (픽셀, 로그)")
    ax.set_title("최종 H의 쌍별 오차", fontsize=11)
    ax = axes[2]
    bins = np.arange(0, len(good) + 2) - 0.5
    ax.hist(counts[~has_out], bins=bins, color="#2ca02c", alpha=0.8, label="4쌍 모두 inlier")
    ax.hist(counts[has_out], bins=bins, color="#d62728", alpha=0.8, label="outlier가 섞임")
    ax.set_xlabel("이 H에 5px 안으로 맞는 쌍 수")
    ax.set_ylabel(f"뽑기 횟수 (총 {trials}번)")
    ax.legend(fontsize=9)
    ax.set_title("4쌍 뽑기 → H → 맞는 쌍 세기 반복\n가장 많이 맞는 H를 고른다", fontsize=11)
    save(fig, FIG / "mech_ransac.png")


def main() -> None:
    setup_korean()
    frames = read_frames(VIDEO)
    p(f"Meet_WalkSplit: {len(frames)}프레임, {frames[0].shape[1]}×{frames[0].shape[0]}")
    overview(frames)
    background_pixel(frames)
    info = morphology(frames)
    contour(info)
    assignment(frames)
    id_life(frames)
    kalman_step(frames)
    orb_fast()
    orb_match()
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "logs" / "exp_mechanics.log").write_text("\n".join(LOG) + "\n", encoding="utf-8")
    print("로그 저장: logs/exp_mechanics.log")


if __name__ == "__main__":
    main()
