"""직접 구현한 부분을 실제 라이브러리와 같은 입력으로 비교한다.

1. Hungarian:  src/hungarian.py  vs  scipy.optimize.linear_sum_assignment
   - 무작위 비용 행렬(정사각, 직사각)에서 총비용이 같은지, 한 번 푸는 데 걸리는 시간
   - 실제 Tracker가 만든 비용 행렬(Meet_WalkSplit 전 프레임, 막힌 칸 1e6 포함)에서 고른 짝이 같은지
   - 막힌 칸을 무한대(inf)로 주면 어떻게 되는지
2. 칼만 필터:  cv2.KalmanFilter (앱이 쓰는 것)  vs  filterpy.kalman.KalmanFilter
   - 같은 행렬과 같은 측정값(CAVIAR 정답 중심점)에서 예측값이 같은지, 한 단계 시간
3. 단일 객체 추적기:  내 Tracker(배경 차분 + 거리 매칭)  vs  OpenCV 내장 cv2.TrackerMIL
   - 단일 객체 이동 10개 장면에서 정답 박스를 잡은 프레임 비율과 속도

scipy, filterpy는 프로젝트 의존성에 넣지 않고 이 실험을 돌릴 때만 임시로 설치한다:
  uv run --with scipy --with filterpy python experiments/exp_framework_compare.py
(결과: logs/exp_framework_compare.log)
"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from config import AppConfig  # noqa: E402
from evaluate import _valid, load_gt, video_paths  # noqa: E402
from hungarian import greedy, hungarian  # noqa: E402
from pipeline import VideoAnalyzer  # noqa: E402
from tracker import BLOCKED, make_kalman  # noqa: E402

try:
    import filterpy
    import scipy
    from filterpy.kalman import KalmanFilter
    from scipy.optimize import linear_sum_assignment
except ImportError:
    raise SystemExit("uv run --with scipy --with filterpy python experiments/exp_framework_compare.py 로 실행하세요.")

LOG: list[str] = []


def p(line: str = "") -> None:
    print(line, flush=True)
    LOG.append(line)


def timeit(fn, repeat: int) -> float:
    """한 번 실행에 걸린 시간의 중앙값(마이크로초)."""
    ts = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts)) * 1e6


# --------------------------------------------------------------------------- 1. Hungarian
def compare_hungarian() -> None:
    p(f"== 1. Hungarian: src/hungarian.py vs scipy {scipy.__version__} linear_sum_assignment ==")
    rng = np.random.default_rng(0)
    p("크기 | 행렬 수 | 총비용 일치 | Greedy가 더 큰 합 | 내 구현 시간 | scipy 시간 | Greedy 시간  (시간 = 한 번 푸는 데 걸린 중앙값)")
    for shape, n in [((3, 3), 500), ((5, 5), 500), ((5, 8), 500), ((8, 5), 500), ((10, 10), 300),
                     ((50, 50), 50), ((100, 100), 20), ((200, 200), 5)]:
        same = worse = 0
        t_me = t_sp = t_gr = 0.0
        for _ in range(n):
            c = rng.random(shape) * 100
            mine = hungarian(c)
            r, k = linear_sum_assignment(c)
            s_me = sum(c[i, j] for i, j in mine)
            s_sp = float(c[r, k].sum())
            same += abs(s_me - s_sp) < 1e-9 and len(mine) == len(r)
            worse += sum(c[i, j] for i, j in greedy(c)) > s_sp + 1e-9
        c = rng.random(shape) * 100
        rep = 50 if shape[0] <= 10 else 5
        t_me = timeit(lambda: hungarian(c), rep)
        t_sp = timeit(lambda: linear_sum_assignment(c), rep)
        t_gr = timeit(lambda: greedy(c), rep)
        p(f"{shape[0]}x{shape[1]} | {n} | {same}/{n} | {worse}/{n} | {t_me:,.0f}us | {t_sp:,.1f}us | {t_gr:,.0f}us")

    # 실제 Tracker 비용 행렬 (막힌 칸 1e6 포함)
    cfg = AppConfig()
    an = VideoAnalyzer(cfg)
    cap = cv2.VideoCapture(str(video_paths("Meet_WalkSplit")[0]))
    mats = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        tr = an.tracker
        orig = tr.update

        def spy(dets, frame=None, _orig=orig, _tr=tr):
            if _tr.tracks and dets:
                mats.append(_tr.cost_matrix(dets, frame))
            return _orig(dets, frame)
        tr.update = spy
        an.step(frame)
        tr.update = orig
    cap.release()
    diff_pairs = diff_cost = 0
    for c in mats:
        mine = [(i, j) for i, j in hungarian(c) if c[i, j] < BLOCKED]
        r, k = linear_sum_assignment(c)
        sp = [(int(i), int(j)) for i, j in zip(r, k) if c[i, j] < BLOCKED]
        diff_pairs += sorted(mine) != sorted(sp)
        diff_cost += abs(sum(c[i, j] for i, j in mine) - sum(c[i, j] for i, j in sp)) > 1e-9
    sizes = [c.shape for c in mats]
    p(f"실제 Tracker 비용 행렬 {len(mats)}개 (Meet_WalkSplit, 크기 {min(s[0] for s in sizes)}~{max(s[0] for s in sizes)} x "
      f"{min(s[1] for s in sizes)}~{max(s[1] for s in sizes)}): 고른 짝이 다른 프레임 {diff_pairs}개, 총비용이 다른 프레임 {diff_cost}개")
    p("  (총비용이 같은데 짝이 다르면 '합이 같은 다른 답'이 있었다는 뜻이다)")

    # 막힌 칸을 inf로 주면
    c = np.array([[1.0, np.inf], [np.inf, np.inf]])
    try:
        linear_sum_assignment(c)
        res = "풀림"
    except ValueError as e:
        res = f"ValueError: {e}"
    p(f"막힌 칸을 inf로 준 [[1, inf], [inf, inf]] -> scipy: {res}")
    p(f"같은 행렬을 1e6으로 막으면 -> 내 구현 {hungarian(np.where(np.isinf(c), BLOCKED, c))}, 막힌 짝을 버리면 [(0, 0)]")


# --------------------------------------------------------------------------- 2. 칼만
def compare_kalman() -> None:
    p(f"\n== 2. 칼만 필터: cv2.KalmanFilter (OpenCV {cv2.__version__}) vs filterpy {filterpy.__version__} ==")
    gt = load_gt(video_paths("Meet_WalkSplit")[1])
    per: dict[int, list] = {}
    for f in sorted(gt):
        for g in gt[f]:
            per.setdefault(g.gid, []).append(g.center)
    gid = max(per, key=lambda k: len(per[k]))
    z = np.array(per[gid], dtype=np.float64)
    cv = make_kalman(*z[0])
    fp = KalmanFilter(dim_x=4, dim_z=2)
    fp.F = cv.transitionMatrix.astype(np.float64)
    fp.H = cv.measurementMatrix.astype(np.float64)
    fp.Q = cv.processNoiseCov.astype(np.float64)
    fp.R = cv.measurementNoiseCov.astype(np.float64)
    fp.P = cv.errorCovPost.astype(np.float64)
    fp.x = cv.statePost.astype(np.float64)
    d_pred, d_post = [], []
    for zz in z[1:]:
        a = cv.predict().ravel()
        fp.predict()
        d_pred.append(np.abs(a - fp.x.ravel()).max())
        b = cv.correct(np.array([[zz[0]], [zz[1]]], np.float32)).ravel()
        fp.update(zz.reshape(2, 1))
        d_post.append(np.abs(b - fp.x.ravel()).max())
    p(f"정답 사람 {gid}의 중심점 {len(z)}개를 차례로 넣음 (같은 F, H, Q, R, 초기 P)")
    p(f"  예측값 최대 차이 {max(d_pred):.2e}px, 보정값 최대 차이 {max(d_post):.2e}px  (OpenCV는 float32, filterpy는 float64)")
    cv2_k = make_kalman(*z[0])
    fp2 = KalmanFilter(dim_x=4, dim_z=2)
    fp2.F, fp2.H, fp2.Q, fp2.R, fp2.P, fp2.x = fp.F, fp.H, fp.Q, fp.R, fp.P.copy(), fp.x.copy()
    m32 = np.array([[z[1][0]], [z[1][1]]], np.float32)
    m64 = z[1].reshape(2, 1)
    t_cv = timeit(lambda: (cv2_k.predict(), cv2_k.correct(m32)), 2000)
    t_fp = timeit(lambda: (fp2.predict(), fp2.update(m64)), 2000)
    p(f"  예측+보정 한 단계: cv2 {t_cv:.1f}us, filterpy {t_fp:.1f}us")


# --------------------------------------------------------------------------- 3. TrackerMIL
def compare_mil() -> None:
    from exp_tracking import build_events, gt_of

    p("\n== 3. 단일 객체 이동 10개 장면: 내 Tracker vs OpenCV 내장 cv2.TrackerMIL ==")
    p("MIL은 시작 프레임의 정답 박스를 받아 그 한 물체만 따라간다. 내 Tracker는 아무것도 받지 않고 감지부터 한다.")
    p("잡은 비율 = 정답 박스를 '잡았다'(IoU 0.2 이상 또는 정답 중심이 박스 안, 박스가 정답의 3배 이하)고 본 프레임 비율")
    ours = {}
    with open(ROOT / "results" / "tracking_records.csv") as f:
        for r in csv.DictReader(f):
            if r["조건"] == "단일 객체 이동":
                ours[(r["영상명"], r["프레임 범위"])] = r["추적 유지율"]
    events = [e for e in build_events() if e.condition == "single"]
    repeats = 5
    p(f"MIL은 학습 샘플을 무작위로 뽑아 같은 장면이라도 실행마다 결과가 달라진다(cv2.setRNGSeed로도 고정되지 않음). "
      f"그래서 장면마다 {repeats}번 돌려 평균과 최소~최대를 적는다.")
    p("영상 | 프레임 | 내 Tracker 유지율 (results/tracking_records.csv) | MIL 잡은 비율 평균 (최소~최대) | MIL 속도")
    per_run = np.zeros((repeats, len(events)))
    fpss = []
    for k, e in enumerate(events):
        gt = gt_of(e.video)
        gid = e.persons[0]
        rates = []
        for rep in range(repeats):
            cap = cv2.VideoCapture(str(video_paths(e.video)[0]))
            cap.set(cv2.CAP_PROP_POS_FRAMES, e.f0)
            ok, frame = cap.read()
            g0 = next(g for g in gt[e.f0] if g.gid == gid)
            mil = cv2.TrackerMIL_create()
            mil.init(frame, (g0.x, g0.y, g0.w, g0.h))
            hit = n = 0
            t0 = time.perf_counter()
            for f in range(e.f0 + 1, e.f1 + 1):
                ok, frame = cap.read()
                if not ok:
                    break
                found, box = mil.update(frame)
                g = next((g for g in gt.get(f, []) if g.gid == gid), None)
                if g is None:
                    continue
                n += 1
                hit += bool(found) and _valid(g, tuple(box))[0]
            dt = time.perf_counter() - t0
            cap.release()
            rates.append(hit / max(n, 1))
            fpss.append((e.f1 - e.f0) / dt)
        per_run[:, k] = rates
        p(f"{e.video} | {e.f0}-{e.f1} | {ours.get((e.video, f'{e.f0}-{e.f1}'), '?')} | "
          f"{np.mean(rates) * 100:.1f}% ({min(rates) * 100:.1f}~{max(rates) * 100:.1f}%) | {np.mean(fpss[-repeats:]):.0f}fps")
    mine = [float(v.rstrip('%')) for v in ours.values()]
    run_means = per_run.mean(axis=1) * 100
    p(f"평균: 내 Tracker {np.mean(mine):.1f}% / MIL {run_means.mean():.1f}% "
      f"(실행 {repeats}번의 10장면 평균: {', '.join(f'{v:.1f}' for v in run_means)}), MIL 평균 {np.mean(fpss):.0f}fps")


def main() -> None:
    compare_hungarian()
    compare_kalman()
    compare_mil()
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "logs" / "exp_framework_compare.log").write_text("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
