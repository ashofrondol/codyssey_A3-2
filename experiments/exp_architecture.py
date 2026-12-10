"""구조와 동작 원리 그림: 실제 영상 한 프레임과 실제 값으로 파이프라인 한 바퀴를 보여 준다.

1. 추적 (figures/arch_tracking_steps.png)
   Meet_WalkSplit 111프레임: 원본 -> 배경 차분 마스크 -> 열림·닫힘 -> 감지(박스·중심점)
   -> 거리 비용 행렬(트랙 x 감지) -> 할당 결과(ID 유지 / 새 후보 / 사라짐 카운트)
2. 칼만 필터 (figures/arch_kalman.png)
   같은 영상에서 한 사람의 실제 중심점과 칼만 예측 위치를 비교한다.
   "다음 위치 = 마지막 위치"로 둘 때와 예측 오차(픽셀)를 잰다.
3. 특징점 매칭 (figures/arch_feature_steps.png)
   box.png -> box_in_scene.png: 특징점 -> 비율 검사 -> RANSAC inlier -> 호모그래피 사각형

앱과 같은 코드(VideoAnalyzer, Tracker, TargetMatcher)를 그대로 쓰고, 중간값만 꺼내 그린다.
측정 결과(logs/exp_tracking.log 등)는 바꾸지 않는다.

실행: uv run python experiments/exp_architecture.py   (결과: logs/exp_architecture.log, figures/arch_*.png)
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from config import AppConfig, FeatureConfig  # noqa: E402
from motion import clean_mask, detect_objects  # noqa: E402
from pipeline import VideoAnalyzer  # noqa: E402
from plotting import save, setup_korean  # noqa: E402
from tracker import BLOCKED  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

VIDEO = ROOT / "data" / "caviar" / "Meet_WalkSplit" / "Meet_WalkSplit.mpg"
FRAME = 111            # 트랙 유지, 새 감지, 짝 없는 트랙이 한 프레임에 모두 나오는 장면
TARGET = ROOT / "data" / "target" / "box.png"
SCENE = ROOT / "data" / "target" / "box_in_scene.png"

LOG: list[str] = []


def p(line: str = "") -> None:
    print(line, flush=True)
    LOG.append(line)


# --------------------------------------------------------------------------- 1. 추적 한 바퀴
def label_once(ax, placed: list, x: float, y: float, text: str, color: str, size: int = 10,
               anchor: tuple[float, float] | None = None) -> None:
    """글자가 이미 놓인 글자와 겹치면 아래로 조금씩 내려 놓는다 (확대 그림에서 라벨이 포개지지 않게).
    anchor를 주면 글자에서 그 점까지 가는 가는 선을 긋는다 (밀려난 라벨이 어느 점의 것인지 보이게)."""
    w = 2.6 * len(text) * size / 10
    y0 = y
    while any(abs(x - px) < (w + pw) / 2 and abs(y - py) < 6 for px, py, pw in placed):
        y += 6
    placed.append((x, y, w))
    if anchor is not None and y != y0:
        ax.plot([anchor[0], x], [anchor[1], y], "-", color=color, lw=0.6)
    ax.text(x, y, text, color=color, fontsize=size, ha="center", va="center",
            bbox=dict(facecolor="black", alpha=0.55, pad=1.2, lw=0))


def tracking_steps() -> None:
    cfg = AppConfig()
    an = VideoAnalyzer(cfg)
    m = cfg.motion
    cap = cv2.VideoCapture(str(VIDEO))
    snap = None
    for i in range(FRAME + 1):
        ok, frame = cap.read()
        if not ok:
            raise SystemExit("영상을 끝까지 읽지 못했습니다")
        if i < FRAME:
            an.step(frame)
            continue
        # VideoAnalyzer.step과 같은 순서를 한 줄씩 풀어서 중간값을 남긴다
        an.frame_index += 1
        raw = an.background.apply(frame)
        mask = clean_mask(raw, m.open_kernel, m.close_kernel)
        dets = detect_objects(mask, m.min_area, m.max_area_ratio)
        tr = an.tracker
        before = [(t.key, t.tid, t.centroid, t.bbox, t.disappeared, t.hits) for t in tr.tracks]
        dist = np.array([[np.hypot(t[2][0] - d.cx, t[2][1] - d.cy) for d in dets] for t in before])
        cost = tr.cost_matrix(dets, frame)
        pairs = tr.assign(cost)
        tr.update(dets, frame)
        after = {t.key: t for t in tr.tracks}
        snap = (frame, raw, mask, dets, before, dist, cost, pairs, after)
    cap.release()
    frame, raw, mask, dets, before, dist, cost, pairs, after = snap

    fg_raw = float((raw > 200).mean())
    fg_clean = float((mask > 0).mean())
    p(f"== 1. 추적 한 바퀴: Meet_WalkSplit {FRAME}프레임 (384x288) ==")
    p(f"배경 차분 전경 비율 {fg_raw * 100:.2f}% -> 열림·닫힘 후 {fg_clean * 100:.2f}%")
    p(f"감지 {len(dets)}개 (면적 {m.min_area} 이상):")
    for j, d in enumerate(dets):
        p(f"  d{j}: 박스 x={d.x} y={d.y} w={d.w} h={d.h}, 중심점 ({d.cx:.1f}, {d.cy:.1f}), 넓이 {d.area:.0f}")
    p(f"직전까지의 트랙 {len(before)}개:")
    for key, tid, c, _, dis, hits in before:
        p(f"  트랙 {key} (ID {tid}): 마지막 중심점 ({c[0]:.1f}, {c[1]:.1f}), 안 보인 프레임 {dis}, 매칭 횟수 {hits}")
    p(f"거리 행렬 (행 = 트랙, 열 = 감지, 단위 픽셀, {cfg.tracker.max_distance:.0f} 초과는 막음):")
    for r, row in enumerate(dist):
        cells = " ".join(f"{v:6.1f}" + ("x" if cost[r, c] >= BLOCKED else " ") for c, v in enumerate(row))
        p(f"  트랙 {before[r][0]:>2}: {cells}")
    p("Greedy 할당 (작은 칸부터):")
    matched_r = {r for r, _ in pairs}
    matched_c = {c for _, c in pairs}
    for r, c in sorted(pairs, key=lambda rc: dist[rc]):
        key, tid = before[r][0], before[r][1]
        p(f"  트랙 {key} (ID {tid}) <- d{c}  거리 {dist[r, c]:.1f}px")
    for r, b in enumerate(before):
        if r not in matched_r:
            t = after.get(b[0])
            p(f"  트랙 {b[0]} (ID {b[1]}): 짝 없음 -> 안 보인 프레임 {b[4]} -> "
              f"{t.disappeared if t else '삭제'} ({'유지' if t else '삭제'}, {cfg.tracker.max_disappeared}프레임 넘으면 삭제)")
    for c in range(len(dets)):
        if c not in matched_c:
            new = [t for t in after.values() if t.key not in {b[0] for b in before}]
            p(f"  d{c}: 어떤 트랙과도 짝 없음 -> 새 트랙 {new[0].key if new else '?'} (ID 없음, "
              f"{cfg.tracker.min_hits}번 이어지면 ID)")

    # ---- 그림
    setup_korean()
    mosaic = [["1", "1", "2", "2", "3", "3"], ["4", "4", "4", "6", "6", "6"], [".", "5", "5", "5", "5", "."]]
    fig, ax_d = plt.subplot_mosaic(mosaic, figsize=(16, 13.5), height_ratios=[1, 1.05, 1.0])
    axes = np.array([[ax_d["1"], ax_d["2"], ax_d["3"]], [ax_d["4"], ax_d["5"], ax_d["6"]]], dtype=object)
    rgb = frame[:, :, ::-1]
    ax = axes[0, 0]
    ax.imshow(rgb)
    ax.set_title(f"① 원본 프레임 ({FRAME}번, 384×288)")
    ax = axes[0, 1]
    ax.imshow(raw, cmap="gray")
    ax.set_title(f"② 배경 차분 (MOG2, 학습률 0.005)\n흰색 = 배경과 다른 픽셀 {fg_raw * 100:.2f}%")
    ax = axes[0, 2]
    ax.imshow(mask, cmap="gray")
    ax.set_title(f"③ 열림 3 → 닫힘 7\n잡티 지우고 몸 붙이기: {fg_clean * 100:.2f}%")

    ax = axes[1, 0]
    ax.imshow(rgb)
    placed: list = []
    for j, d in enumerate(dets):
        ax.add_patch(Rectangle((d.x, d.y), d.w, d.h, fill=False, ec="lime", lw=1.5))
        ax.plot(d.cx, d.cy, "o", color="lime", ms=4)
        label_once(ax, placed, d.x + d.w / 2, d.y - 7, f"d{j}", "lime", 11)
    for key, tid, c, _, dis, _ in before:
        ax.plot(c[0], c[1], "x", color="red", ms=8, mew=2)
    for key, tid, c, _, dis, _ in sorted(before, key=lambda b: b[2][1]):
        label_once(ax, placed, c[0], c[1] + 7, f"T{key}" + (f"(ID {tid})" if tid else ""), "#ff6060", 9, anchor=c)
    ax.set_title(f"④ 윤곽선 → 박스·중심점: 감지 {len(dets)}개(초록)\n빨간 ×: 직전 프레임 트랙 {len(before)}개의 위치")

    ax = axes[1, 1]
    show = np.minimum(dist, cfg.tracker.max_distance * 2)
    ax.imshow(show, cmap="Blues_r", vmin=0, vmax=cfg.tracker.max_distance * 2)
    for r in range(dist.shape[0]):
        for c in range(dist.shape[1]):
            blocked = cost[r, c] >= BLOCKED
            txt = f"{dist[r, c]:.0f}" + ("\n막음" if blocked else "")
            ax.text(c, r, txt, ha="center", va="center", fontsize=9,
                    color="gray" if blocked else ("white" if dist[r, c] < 20 else "black"))
    for r, c in pairs:
        ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, ec="red", lw=2.5))
    ax.set_xticks(range(len(dets)), [f"d{j}" for j in range(len(dets))])
    ax.set_yticks(range(len(before)), [f"T{b[0]}" + (f" ID{b[1]}" if b[1] else "") for b in before])
    ax.set_title(f"⑤ 거리 행렬 {len(before)}×{len(dets)} (픽셀)\n{cfg.tracker.max_distance:.0f}px 넘으면 막음, 빨간 칸 = Greedy가 고른 짝")

    ax = axes[1, 2]
    ax.imshow(rgb)
    placed = []
    for t in sorted(after.values(), key=lambda t: t.disappeared):
        x, y, w, h = t.bbox
        if t.disappeared:
            ax.add_patch(Rectangle((x, y), w, h, fill=False, ec="orange", lw=1.5, ls="--"))
            label_once(ax, placed, x + w / 2, y + h + 9, f"ID {t.tid} 짝 없음 {t.disappeared}", "orange", 9)
            continue
        color = "lime" if t.tid else "yellow"
        ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=color, lw=1.5))
        pts = np.array(t.trail)
        if len(pts) > 1:
            ax.plot(pts[:, 0], pts[:, 1], "-", color="red", lw=1.2)
        label_once(ax, placed, x + w / 2, y - 7, f"ID {t.tid}" if t.tid else f"새 후보 T{t.key}", color, 10)
    ax.set_title("⑥ 할당 결과: 초록 = ID 유지, 노랑 = 새 후보(3번 이어지면 ID)\n주황 점선 = 짝 없음(15프레임까지 기억), 빨간 선 = 궤적")
    # ④, ⑥은 사람이 있는 곳만 확대 (감지 박스와 트랙 위치를 모두 담는 범위)
    xs = [d.x for d in dets] + [d.x + d.w for d in dets] + [b[2][0] for b in before]
    ys = [d.y for d in dets] + [d.y + d.h for d in dets] + [b[2][1] for b in before]
    x0, x1 = max(0, min(xs) - 12), min(rgb.shape[1], max(xs) + 20)
    y0, y1 = max(0, min(ys) - 18), min(rgb.shape[0], max(ys) + 40)
    for a in (axes[1, 0], axes[1, 2]):
        a.set_xlim(x0, x1)
        a.set_ylim(y1, y0)
    axes[1, 0].set_title(axes[1, 0].get_title() + f" (x {x0:.0f}~{x1:.0f}, y {y0:.0f}~{y1:.0f} 확대)")
    for a in axes.flat[[0, 1, 2, 3, 5]]:
        a.axis("off")
    save(fig, ROOT / "figures" / "arch_tracking_steps.png")


# --------------------------------------------------------------------------- 2. 칼만 예측
def kalman_demo() -> None:
    cfg = AppConfig()
    cfg.tracker.use_kalman = True
    an = VideoAnalyzer(cfg)
    cap = cv2.VideoCapture(str(VIDEO))
    rec: dict[int, list] = {}          # ID -> [(프레임, 실제 중심, 예측 중심, 직전 중심)]
    i = -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        i += 1
        prev = {t.key: t.centroid for t in an.tracker.tracks}
        r = an.step(frame)
        for t in r.tracks:
            if t.predicted is not None and t.key in prev:
                rec.setdefault(t.tid, []).append((i, t.centroid, t.predicted, prev[t.key]))
    cap.release()
    tid = max(rec, key=lambda k: len(rec[k]))
    rows = rec[tid]
    f = np.array([r[0] for r in rows])
    meas = np.array([r[1] for r in rows])
    pred = np.array([r[2] for r in rows])
    last = np.array([r[3] for r in rows])
    e_pred = np.hypot(*(pred - meas).T)
    e_last = np.hypot(*(last - meas).T)
    all_rows = [r for v in rec.values() for r in v]
    ep_all = np.array([np.hypot(r[2][0] - r[1][0], r[2][1] - r[1][1]) for r in all_rows])
    el_all = np.array([np.hypot(r[3][0] - r[1][0], r[3][1] - r[1][1]) for r in all_rows])
    p(f"\n== 2. 칼만 필터 예측 (Meet_WalkSplit, 등속도 모델) ==")
    p(f"가장 오래 이어진 ID {tid}: {len(rows)}프레임 ({f[0]}~{f[-1]})")
    p(f"  다음 위치 = 마지막 위치  -> 평균 오차 {e_last.mean():.2f}px")
    p(f"  다음 위치 = 칼만 예측     -> 평균 오차 {e_pred.mean():.2f}px")
    p(f"모든 ID {len(rec)}개, {len(all_rows)}개 (트랙, 프레임): 마지막 위치 {el_all.mean():.2f}px, 칼만 {ep_all.mean():.2f}px")
    k = len(rows) // 2
    p(f"예: {f[k]}프레임  직전 중심 ({last[k][0]:.1f}, {last[k][1]:.1f}) / 칼만 예측 ({pred[k][0]:.1f}, {pred[k][1]:.1f}) "
      f"/ 실제 ({meas[k][0]:.1f}, {meas[k][1]:.1f})")

    setup_korean()
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    ax = axes[0]
    ax.plot(meas[:, 0], meas[:, 1], "o-", ms=3, color="green", label="실제 중심점 (감지)")
    ax.plot(pred[:, 0], pred[:, 1], "x", ms=5, color="red", label="칼만 예측 (감지 전에 계산)")
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.set_xlabel("x (픽셀)")
    ax.set_ylabel("y (픽셀, 아래로 증가)")
    ax.set_title(f"ID {tid}의 경로 ({len(rows)}프레임)")
    ax.legend()
    ax = axes[1]
    ax.plot(f, e_last, color="gray", label=f"마지막 위치 그대로 (평균 {e_last.mean():.2f}px)")
    ax.plot(f, e_pred, color="red", label=f"칼만 예측 (평균 {e_pred.mean():.2f}px)")
    ax.set_xlabel("프레임")
    ax.set_ylabel("실제 위치와의 거리 (픽셀)")
    ax.set_title("다음 위치를 얼마나 잘 맞혔나")
    ax.legend()
    save(fig, ROOT / "figures" / "arch_kalman.png")


# --------------------------------------------------------------------------- 3. 특징점 매칭
def feature_steps() -> None:
    cfg = FeatureConfig()
    target = cv2.imread(str(TARGET), cv2.IMREAD_GRAYSCALE)
    scene = cv2.imread(str(SCENE), cv2.IMREAD_GRAYSCALE)
    orb = cv2.ORB_create(nfeatures=cfg.n_features)
    kp_t, des_t = orb.detectAndCompute(target, None)
    kp_s, des_s = orb.detectAndCompute(scene, None)
    knn = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(des_t, des_s, k=2)
    good = [a for a, b in (pr for pr in knn if len(pr) == 2) if a.distance < cfg.ratio * b.distance]
    src = np.float32([kp_t[g.queryIdx].pt for g in good]).reshape(-1, 1, 2)
    dst = np.float32([kp_s[g.trainIdx].pt for g in good]).reshape(-1, 1, 2)
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, cfg.ransac_threshold)
    inl = inl.ravel().astype(bool)
    h, w = target.shape
    quad = cv2.perspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2), H)
    # 비율 검사 예시: 통과한 것 하나, 떨어진 것 하나
    pairs = [pr for pr in knn if len(pr) == 2]
    ok_ex = next(pr for pr in pairs if pr[0].distance < cfg.ratio * pr[1].distance)
    bad_ex = next(pr for pr in pairs if pr[0].distance >= cfg.ratio * pr[1].distance)

    p(f"\n== 3. 특징점 매칭 한 바퀴: box.png ({w}x{h}) -> box_in_scene.png ({scene.shape[1]}x{scene.shape[0]}), ORB ==")
    p(f"특징점: 등록 이미지 {len(kp_t)}개, 장면 {len(kp_s)}개 (ORB 기술자 = 256비트)")
    p(f"1등·2등 후보 쌍 {len(pairs)}개 -> 비율 검사(1등 < {cfg.ratio} x 2등) 통과 {len(good)}개")
    p(f"  통과 예: 1등 거리 {ok_ex[0].distance:.0f}비트, 2등 {ok_ex[1].distance:.0f}비트 -> "
      f"{ok_ex[0].distance:.0f} < {cfg.ratio} x {ok_ex[1].distance:.0f} = {cfg.ratio * ok_ex[1].distance:.1f}")
    p(f"  탈락 예: 1등 거리 {bad_ex[0].distance:.0f}비트, 2등 {bad_ex[1].distance:.0f}비트 -> "
      f"{bad_ex[0].distance:.0f} >= {cfg.ratio * bad_ex[1].distance:.1f} (헷갈리는 점)")
    p(f"RANSAC 호모그래피(허용 오차 {cfg.ransac_threshold}px): inlier {int(inl.sum())}개 / outlier {int((~inl).sum())}개")
    p(f"매칭률 = inlier / 등록 특징점 = {int(inl.sum())} / {len(kp_t)} = {inl.sum() / len(kp_t) * 100:.1f}%")
    p(f"판정: inlier {int(inl.sum())} >= {cfg.min_inliers} -> TARGET DETECTED")
    p("호모그래피 H (3x3, 등록 이미지 좌표 -> 장면 좌표):")
    for row in H:
        p("  [" + "  ".join(f"{v:9.4f}" for v in row) + "]")

    setup_korean()
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    ax = axes[0, 0]
    ax.imshow(cv2.drawKeypoints(target, kp_t, None, color=(0, 255, 0))[:, :, ::-1])
    ax.set_title(f"① 등록 이미지 특징점 {len(kp_t)}개 (모서리처럼 눈에 띄는 점)")
    ax = axes[0, 1]
    ax.imshow(cv2.drawKeypoints(scene, kp_s, None, color=(0, 255, 0))[:, :, ::-1])
    ax.set_title(f"② 장면 특징점 {len(kp_s)}개")
    ax = axes[1, 0]
    img = cv2.drawMatches(target, kp_t, scene, kp_s, good, None, matchColor=(0, 200, 255),
                          flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    ax.imshow(img[:, :, ::-1])
    ax.set_title(f"③ 비율 검사 통과 {len(good)}쌍 (1등이 2등보다 확실히 가까운 것만)\n"
                 f"아직 틀린 짝이 섞여 있다")
    ax = axes[1, 1]
    inl_matches = [g for g, k in zip(good, inl) if k]
    img = cv2.drawMatches(target, kp_t, scene, kp_s, inl_matches, None, matchColor=(0, 255, 0),
                          flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    q = quad.reshape(-1, 2) + np.array([w, 0])
    img = cv2.polylines(img, [np.int32(q)], True, (0, 255, 255), 3, cv2.LINE_AA)
    ax.imshow(img[:, :, ::-1])
    ax.set_title(f"④ RANSAC: 한 평면 변환에 맞는 {int(inl.sum())}쌍만 남김 (inlier ≥ {cfg.min_inliers})\n"
                 f"노란 사각형 = 호모그래피로 옮긴 등록 이미지 테두리 → TARGET DETECTED")
    for a in axes.flat:
        a.axis("off")
    save(fig, ROOT / "figures" / "arch_feature_steps.png")


def main() -> None:
    tracking_steps()
    kalman_demo()
    feature_steps()
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "logs" / "exp_architecture.log").write_text("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
