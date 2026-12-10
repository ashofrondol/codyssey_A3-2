"""특징점 매칭 성능 측정 (보고서 ②, ⑤).

등록 물체: OpenCV 예제 이미지 data/target/box.png (324x223, 흑백)
장면: CAVIAR Walk1 첫 프레임(640x480으로 키움, 흑백) 위에 물체를 0.8배로 변형해 붙이고 잡음(표준편차 3)을 더한다.

측정 값
- 추출된 특징점 수: 등록 이미지에서 뽑은 특징점 수 (조건이 바뀌어도 같다)
- 장면 특징점 수: 장면에서 뽑은 특징점 수
- 매칭된 특징점 수: 비율 검사(0.75)를 통과하고 RANSAC 호모그래피에도 맞는 매칭(inlier) 수
- 매칭률 = 매칭된 특징점 수 / 추출된 특징점 수
- 성공: inlier 15개 이상 + 찾은 사각형이 정상 (TARGET DETECTED 조건과 같음)
- 꼭짓점 오차: 찾은 네 꼭짓점과 정답 꼭짓점의 평균 거리(픽셀). 성공했는데 엉뚱한 곳이면 커진다.
- 가림: 왼쪽·오른쪽·위·아래 네 방향에서 각각 가려 평균을 낸다. 등록 이미지의 특징점이 한쪽에 몰려 있으면
  한 방향만 가렸을 때 결과가 그 위치에 좌우되기 때문이다(방향별 결과도 로그에 남긴다).

실행: uv run python experiments/exp_feature_matching.py   (결과: logs/, results/, figures/)
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from config import FeatureConfig  # noqa: E402
from feature_match import TargetMatcher  # noqa: E402
from plotting import save, setup_korean  # noqa: E402
from synth import OCCLUSION_SIDES, corner_error, place  # noqa: E402

TARGET = ROOT / "data" / "target" / "box.png"
REAL_SCENE = ROOT / "data" / "target" / "box_in_scene.png"
SCALE = 0.8

CONDITIONS = [   # (이름, place()에 줄 값)
    ("정면", {}),
    ("30도 회전 (평면)", {"inplane": 30}),
    ("60도 회전 (평면)", {"inplane": 60}),
    ("30도 회전 (3D)", {"yaw": 30}),
    ("60도 회전 (3D)", {"yaw": 60}),
    ("30% 가림", {"occlusion": 0.3}),
    ("50% 가림", {"occlusion": 0.5}),
    ("어둡게 (x0.4)", {"gain": 0.4}),
    ("밝게 (x1.8)", {"gain": 1.8}),
]


def background() -> np.ndarray:
    cap = cv2.VideoCapture(str(ROOT / "data" / "caviar" / "Walk1" / "Walk1.mpg"))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit("data/caviar/Walk1/Walk1.mpg 가 필요합니다: uv run python scripts/download_data.py")
    return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (640, 480))


def evaluate(matcher: TargetMatcher, bg: np.ndarray, kw: dict, seeds=range(5)) -> dict:
    """잡음 seed 5개로 반복해 평균을 낸다 (잡음 한 번에 따른 우연을 줄이려고).
    가림이 있고 방향을 정하지 않았으면 네 방향 x seed 5개 = 20장면의 평균이다."""
    rows = []
    sides = OCCLUSION_SIDES if kw.get("occlusion", 0) > 0 and "occ_side" not in kw else (None,)
    for s, side in ((s, side) for side in sides for s in seeds):
        extra = {} if side is None else {"occ_side": side}
        scene, quad = place(target_img, bg, scale=SCALE, seed=s, **kw, **extra)
        r = matcher.match(scene)
        rows.append((r.target_keypoints, r.frame_keypoints, r.good_matches, r.inliers, r.detected,
                     corner_error(r.corners, quad)))
    a = np.array(rows, dtype=np.float64)
    return {"target_kp": int(a[0, 0]), "scene_kp": a[:, 1].mean(), "good": a[:, 2].mean(),
            "inliers": a[:, 3].mean(), "rate": a[:, 3].mean() / a[0, 0], "success": a[:, 4].mean(),
            "corner_err": np.nanmean(a[:, 5]) if np.any(a[:, 4] > 0) else float("nan")}


def main() -> None:
    global target_img
    setup_korean()
    target_img = cv2.imread(str(TARGET), cv2.IMREAD_GRAYSCALE)
    if target_img is None:
        raise SystemExit("data/target/box.png 가 필요합니다: uv run python scripts/download_data.py")
    bg = background()
    log = []

    def p(line=""):
        print(line)
        log.append(line)

    # ---------------------------------------------------------------- ① 조건별 표
    p("== 특징점 매칭 성능 (장면 5개 평균, 물체 크기 0.8배, 잡음 sigma=3) ==")
    table = []
    for method in ("orb", "sift"):
        m = TargetMatcher(target_img, FeatureConfig(method=method))
        p(f"\n[{method.upper()}] 등록 이미지 특징점 {m.target_keypoints}개")
        p(f"{'조건':<16}{'추출':>6}{'장면':>8}{'비율검사':>9}{'매칭(inlier)':>13}{'매칭률':>8}{'성공':>7}{'꼭짓점오차':>10}")
        for name, kw in CONDITIONS:
            r = evaluate(m, bg, kw)
            table.append({"method": method, "condition": name, **r})
            p(f"{name:<16}{r['target_kp']:>6}{r['scene_kp']:>8.0f}{r['good']:>9.1f}{r['inliers']:>13.1f}"
              f"{r['rate'] * 100:>7.1f}%{r['success'] * 100:>6.0f}%{r['corner_err']:>9.1f}px")
        real = cv2.imread(str(REAL_SCENE), cv2.IMREAD_GRAYSCALE)
        r = m.match(real)
        p(f"{'실제 사진':<16}{r.target_keypoints:>6}{r.frame_keypoints:>8}{r.good_matches:>9}{r.inliers:>13}"
          f"{r.match_rate * 100:>7.1f}%{'성공' if r.detected else '실패':>6}   (box_in_scene.png, 정답 꼭짓점 없음)")
        table.append({"method": method, "condition": "실제 사진", "target_kp": r.target_keypoints,
                      "scene_kp": r.frame_keypoints, "good": r.good_matches, "inliers": r.inliers,
                      "rate": r.match_rate, "success": float(r.detected), "corner_err": float("nan")})
        r = m.match(bg)
        p(f"{'물체 없는 배경':<16}{r.target_keypoints:>6}{r.frame_keypoints:>8}{r.good_matches:>9}{r.inliers:>13}"
          f"{r.match_rate * 100:>7.1f}%{'오탐' if r.detected else '정상(없음)':>6}")
    with open(ROOT / "results" / "feature_matching.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        w.writeheader()
        for row in table:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})

    # ---------------------------------------------------------------- ①-2 가림 방향별
    h_t, w_t = target_img.shape
    p("\n== 등록 이미지 특징점이 어디에 있나 (가림 방향에 따라 결과가 달라지는 이유) ==")
    for method in ("orb", "sift"):
        m = TargetMatcher(target_img, FeatureConfig(method=method))
        xs = np.array([k.pt[0] for k in m.templates[0][0]])
        ys = np.array([k.pt[1] for k in m.templates[0][0]])
        p(f"{method.upper()} {len(xs)}개: 왼쪽 절반 {(xs < w_t / 2).mean() * 100:.1f}% / 오른쪽 절반 {(xs >= w_t / 2).mean() * 100:.1f}% / "
          f"위 절반 {(ys < h_t / 2).mean() * 100:.1f}% / 아래 절반 {(ys >= h_t / 2).mean() * 100:.1f}%")
    p("\n== 가림 방향별 (inlier 평균 / 성공률, seed 5개) ==")
    p("방법 가림 | " + " | ".join(OCCLUSION_SIDES) + " | 네 방향 평균")
    for method in ("orb", "sift"):
        m = TargetMatcher(target_img, FeatureConfig(method=method))
        for frac in (0.3, 0.5, 0.7):
            res = [evaluate(m, bg, {"occlusion": frac, "occ_side": s}) for s in OCCLUSION_SIDES]
            avg = evaluate(m, bg, {"occlusion": frac})
            p(f"{method.upper()} {frac * 100:.0f}% | " + " | ".join(f"{r['inliers']:.1f}/{r['success'] * 100:.0f}%" for r in res)
              + f" | {avg['inliers']:.1f}/{avg['success'] * 100:.0f}%")

    # ---------------------------------------------------------------- ② 각도·가림 sweep 그래프
    sweeps = {
        "평면 회전 (도)": ("inplane", list(range(0, 181, 15))),
        "3D 회전 (도)": ("yaw", list(range(0, 81, 10))),
        "가림 비율 (%)": ("occlusion", [i / 10 for i in range(0, 10)]),
    }
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    sweep_log = {}
    for ax, (label, (key, values)) in zip(axes, sweeps.items()):
        for method, color in (("orb", "#1f77b4"), ("sift", "#d62728")):
            m = TargetMatcher(target_img, FeatureConfig(method=method))
            ys, succ = [], []
            for v in values:
                r = evaluate(m, bg, {key: v}, seeds=range(3))
                ys.append(r["inliers"])
                succ.append(r["success"])
            xs = [v * 100 for v in values] if key == "occlusion" else values
            ax.plot(xs, ys, "o-", color=color, label=method.upper())
            sweep_log[(label, method)] = list(zip(xs, ys, succ))
        ax.axhline(15, color="gray", ls="--", lw=1, label="성공 기준 (15)")
        ax.set_xlabel(label)
        ax.set_ylabel("매칭된 특징점 수 (inlier)")
        ax.grid(alpha=0.3)
        ax.legend()
    axes[0].set_title("평면 회전: ORB·SIFT 모두 방향을 보정한다")
    axes[1].set_title("3D 회전: 50~60도부터 무너진다")
    axes[2].set_title("가림 (네 방향 평균)")
    save(fig, ROOT / "figures" / "feature_sweep.png")
    p("\n== sweep (값, inlier 평균, 성공률) ==")
    for (label, method), pts in sweep_log.items():
        p(f"{label} {method.upper()}: " + ", ".join(f"{x:g}:{y:.0f}({s * 100:.0f}%)" for x, y, s in pts))

    # ---------------------------------------------------------------- ③ 완화 시도
    p("\n== 완화 시도: 3D 60도 / 70도와 50% 가림 ==")
    # 여러 각도 등록용 템플릿: 비스듬히 본 모습을 미리 만들어 둔다 (물체 영역만 잘라냄)
    templates = [target_img]
    for a in (30, 50, 65):
        img, quad = place(target_img, np.zeros((600, 600), np.uint8), yaw=a, noise=0, center=(300, 300))
        x, y, w, h = cv2.boundingRect(quad.astype(np.int32))
        templates.append(img[y:y + h, x:x + w])
    attempts = [
        ("ORB 기본 (1000개, ratio 0.75)", FeatureConfig(method="orb"), [target_img]),
        ("ORB 특징점 3000개", FeatureConfig(method="orb", n_features=3000), [target_img]),
        ("ORB ratio 0.85 (느슨하게)", FeatureConfig(method="orb", ratio=0.85), [target_img]),
        ("SIFT", FeatureConfig(method="sift"), [target_img]),
        ("ORB + 여러 각도 등록 (0/30/50/65도)", FeatureConfig(method="orb"), templates),
        ("SIFT + 여러 각도 등록 (0/30/50/65도)", FeatureConfig(method="sift"), templates),
    ]
    p(f"{'방법':<34}{'60도(3D)':>12}{'70도(3D)':>12}{'50% 가림':>12}{'정면':>10}  (inlier 평균 / 성공률)")
    mitig = []
    for name, cfg, tmpl in attempts:
        m = TargetMatcher(tmpl, cfg)
        res = [evaluate(m, bg, kw) for kw in ({"yaw": 60}, {"yaw": 70}, {"occlusion": 0.5}, {})]
        mitig.append((name, res))
        p(f"{name:<34}" + "".join(f"{r['inliers']:>7.1f}/{r['success'] * 100:>3.0f}%" for r in res))
    with open(ROOT / "results" / "feature_mitigation.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["attempt", "yaw60_inliers", "yaw60_success", "yaw70_inliers", "yaw70_success",
                    "occ50_inliers", "occ50_success", "front_inliers", "front_success"])
        for name, res in mitig:
            w.writerow([name] + [v for r in res for v in (round(r["inliers"], 1), r["success"])])

    # ---------------------------------------------------------------- ④ 예시 그림
    m = TargetMatcher(target_img, FeatureConfig(method="orb"))
    tiles = []
    for name, kw in [("정면", {}), ("60도 회전 (평면)", {"inplane": 60}), ("60도 회전 (3D)", {"yaw": 60}),
                     ("50% 가림 (왼쪽)", {"occlusion": 0.5, "occ_side": "left"})]:
        scene, quad = place(target_img, bg, scale=SCALE, **kw)
        r = m.match(scene)
        vis = cv2.cvtColor(scene, cv2.COLOR_GRAY2BGR)
        cv2.polylines(vis, [quad.astype(np.int32)], True, (255, 200, 0), 1)
        if r.detected:
            cv2.polylines(vis, [np.int32(r.corners)], True, (0, 255, 0), 3)
        tiles.append((name, vis[:, :, ::-1], r))
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
    for ax, (name, img, r) in zip(axes, tiles):
        ax.imshow(img)
        ax.set_title(f"{name}\ninlier {r.inliers}개 → {'찾음' if r.detected else '못 찾음'}")
        ax.axis("off")
    fig.suptitle("ORB 매칭 결과 (파란 선: 정답 위치, 초록 선: 찾은 위치)", y=1.06)
    save(fig, ROOT / "figures" / "feature_examples.png")

    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "logs" / "exp_feature_matching.log").write_text("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
