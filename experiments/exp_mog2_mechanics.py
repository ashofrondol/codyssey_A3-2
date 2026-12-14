"""MOG2가 픽셀 하나에서 프레임마다 하는 일을 NumPy로 그대로 다시 짜고, OpenCV와 같은 답을 내는지 확인한다.

README "MOG2는 프레임마다 무엇을 하나"와 발표 자료의 숫자·그림을 만든다.

1. mog2_step(): OpenCV `BackgroundSubtractorMOG2`(Zivkovic 2004·2006)의 픽셀 갱신을 흑백 한 채널로 옮긴 것.
   가우시안은 무게가 큰 순서로 정렬해 둔다. 프레임마다
   (가) 앞에서부터 무게를 더해 가며, 지금까지 더한 무게가 90%(backgroundRatio)를 넘기 전의 가우시안을 "배경"으로 본다.
   (나) 현재 밝기 x가 배경 가우시안과 (x - 평균)² < 16 × 분산이면 배경, 아니면 전경.
   (다) (x - 평균)² < 9 × 분산인 첫 가우시안이 "맞은" 가우시안이다. 맞은 것은 무게 + a, 평균·분산을 x 쪽으로 a/무게만큼.
        모든 가우시안의 무게는 (1 - a)배, 그리고 a × 0.05를 뺀다(거의 안 쓰는 가우시안을 지우는 감점). 0 아래면 지운다.
   (라) 맞은 것이 없으면 새 가우시안(무게 a, 평균 x, 분산 15)을 만든다. 5개가 꽉 찼으면 가장 가벼운 것을 바꾼다.
2. 같은 밝기 줄을 OpenCV MOG2(흑백 입력)에도 넣어, 프레임마다 전경/배경 판정이 같은지 센다.
3. 세 가지 픽셀을 프레임마다 추적한다.
   - 실제 CAVIAR 바닥 픽셀(사람이 한 번 지나감)
   - 깜빡이는 픽셀(밝기 100과 160을 오가는 모니터·나뭇잎 같은 곳): 가우시안 두 개가 모두 배경이 된다
   - 멈춘 물체: 학습률 0.005에서 21프레임 뒤 배경으로 흡수

실행: uv run python experiments/exp_mog2_mechanics.py   (결과: logs/exp_mog2_mechanics.log, figures/mog2_mechanics.png)
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from plotting import setup_korean  # noqa: E402

N_MIX, BG_RATIO, T_B, T_G = 5, 0.9, 16.0, 9.0      # 가우시안 수, 배경 무게 비율, 전경 판정, "맞음" 판정
VAR_INIT, VAR_MIN, VAR_MAX, CT = 15.0, 4.0, 75.0, 0.05
WARMUP = 30
LOG: list[str] = []


def p(*a) -> None:
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.append(s)


def mog2_step(modes: list[list[float]], x: float, a: float) -> tuple[list[list[float]], bool, int | None, bool]:
    """modes: [[무게, 평균, 분산], ...] (무게 큰 순). 돌려주는 값: 새 modes, 배경 여부, 맞은 가우시안 번호, 새로 만들었나."""
    modes = [m[:] for m in modes]
    total, background, fit = 0.0, False, None
    keep = []
    for k, (w, mu, var) in enumerate(modes):
        w = (1 - a) * w - a * CT
        d2 = (x - mu) ** 2
        if fit is None:
            if total < BG_RATIO and d2 < T_B * var:
                background = True
            if d2 < T_G * var:
                fit = k
                w += a
                r = a / w
                mu += r * (x - mu)
                var = min(max(var + r * (d2 - var), VAR_MIN), VAR_MAX)
        if w < 0:                                   # 감점으로 무게가 0 아래면 지운다 (맞은 것은 + a라 지워지지 않음)
            continue
        keep.append([w, mu, var])
        total += w
    keep.sort(key=lambda m: -m[0])
    s = sum(m[0] for m in keep)
    keep = [[w / s, mu, var] for w, mu, var in keep] if s > 0 else keep
    created = fit is None
    if created:
        if len(keep) == N_MIX:
            keep.pop()                              # 가장 가벼운 것을 버리고
        if not keep:
            keep = [[1.0, x, VAR_INIT]]
        else:
            keep = [[w * (1 - a), mu, var] for w, mu, var in keep] + [[a, x, VAR_INIT]]
        keep.sort(key=lambda m: -m[0])
    return keep, background, fit, created


def rate_at(i: int, lr: float) -> float:
    return max(lr, 1.0 / (i + 1)) if i < WARMUP else lr


def run(values: np.ndarray, lr: float):
    """NumPy 구현과 OpenCV를 같은 밝기 줄에 돌린다. 돌려주는 값: 프레임별 기록, OpenCV 전경 여부."""
    mog = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=T_B, detectShadows=False)
    modes: list[list[float]] = []
    rec, cv_fg = [], []
    for i, v in enumerate(values):
        a = rate_at(i, lr)
        modes, bg, fit, created = mog2_step(modes, float(v), a)
        rec.append({"i": i, "x": int(v), "a": a, "fg": not bg, "fit": fit, "new": created, "modes": [m[:] for m in modes]})
        m = mog.apply(np.full((4, 4), v, np.uint8), learningRate=a)
        cv_fg.append(bool(m[0, 0] > 200))
    return rec, np.array(cv_fg)


def describe(r: dict) -> str:
    ms = "  ".join(f"[w {w:.3f}, μ {mu:.1f}, σ² {var:.1f}]" for w, mu, var in r["modes"])
    fit = "새로 만듦" if r["new"] else f"{r['fit'] + 1}번에 맞음"
    return f"{r['i']:4d} | x {r['x']:3d} | a {r['a']:.3f} | {'전경' if r['fg'] else '배경'} | {fit} | {ms}"


def background_count(modes) -> int:
    total = 0.0
    for k, (w, _, _) in enumerate(modes):
        if total >= BG_RATIO:
            return k
        total += w
    return len(modes)


def caviar_pixel() -> np.ndarray:
    path = ROOT / "data" / "caviar" / "Walk1" / "Walk1.mpg"
    cap = cv2.VideoCapture(str(path))
    vals = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        vals.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)[152, 172])
    return np.array(vals, np.uint8)


def main() -> None:
    rng = np.random.default_rng(0)
    p(f"OpenCV {cv2.__version__}, 흑백 한 채널, 가우시안 최대 {N_MIX}개, backgroundRatio {BG_RATIO}, "
      f"varThreshold {T_B:g}, varThresholdGen {T_G:g}, 분산 처음 {VAR_INIT:g} (범위 {VAR_MIN:g}~{VAR_MAX:g}), 감점 {CT}")
    p(f"학습률: 처음 {WARMUP}프레임은 max(a, 1/(i+1)), 그 뒤 a (앱과 같음)")
    p()

    # ---------------------------------------------------------------- 1. OpenCV와 같은가
    p("== 1. NumPy 구현과 OpenCV의 전경/배경 판정 비교 ==")
    tests = {
        "실제 영상 Walk1 바닥 픽셀 (172, 152)": (caviar_pixel(), 0.005),
        "바닥 132 + 잡음(표준편차 3), 300프레임 뒤 물체 24": (
            np.clip(np.r_[132 + rng.normal(0, 3, 300), 24 + rng.normal(0, 3, 200)], 0, 255).astype(np.uint8), 0.005),
        "깜빡이는 픽셀 100/160 + 잡음": (
            np.clip(np.where(rng.random(600) < 0.5, 100, 160) + rng.normal(0, 3, 600), 0, 255).astype(np.uint8), 0.005),
        "무작위 밝기 0~255": (rng.integers(0, 256, 600).astype(np.uint8), 0.01),
    }
    for lr in (0.001, 0.05, 0.3):
        tests[f"바닥 132 + 물체 24, 학습률 {lr}"] = (tests["바닥 132 + 잡음(표준편차 3), 300프레임 뒤 물체 24"][0], lr)
    total_same = total_n = 0
    for name, (vals, lr) in tests.items():
        rec, cv_fg = run(vals, lr)
        mine = np.array([r["fg"] for r in rec])
        same = int((mine == cv_fg).sum())
        total_same += same
        total_n += len(vals)
        p(f"{name}: {len(vals)}프레임 중 {same}프레임 일치 ({same / len(vals) * 100:.1f}%)")
    p(f"합계: {total_n}프레임 중 {total_same}프레임 일치 ({total_same / total_n * 100:.2f}%)")
    p()

    # ---------------------------------------------------------------- 2. 실제 픽셀 따라가기
    vals = caviar_pixel()
    rec, _ = run(vals, 0.005)
    fg = [r["i"] for r in rec if r["fg"] and r["i"] >= WARMUP]
    p("== 2. 실제 영상 Walk1 바닥 픽셀 (172, 152), 학습률 0.005 ==")
    p(f"프레임 {len(vals)}개, 밝기 중앙값 {np.median(vals):.0f}, 30프레임 이후 전경 {len(fg)}프레임: {fg[:3]} ... {fg[-3:]}")
    p("프레임 | 밝기 | 학습률 | 판정 | 맞은 가우시안 | 가우시안 [무게, 평균, 분산] (무게 큰 순)")
    show = [0, 1, 2, 29, 30, 100] + list(range(fg[0] - 1, fg[0] + 3)) if fg else [0, 1, 2, 29, 30]
    after = fg[-1] + 1 if fg else None
    if after:
        show += [330, after, after + 50, len(vals) - 1]
    for i in show:
        p(describe(rec[i]))
    dark_bg = [r["i"] for r in rec if r["i"] > fg[-1] and any(
        mu < 60 for (_, mu, _) in r["modes"][:background_count(r["modes"])])]
    if dark_bg:
        p(f"사람이 떠난 뒤 어두운 옷의 가우시안(평균 60 미만)이 배경에 들어 있던 프레임: {dark_bg[0]}~{dark_bg[-1]} "
          f"({len(dark_bg)}프레임). 바닥 가우시안 무게가 0.9 아래로 내려가 있었기 때문")
    p()

    # ---------------------------------------------------------------- 3. 깜빡이는 픽셀
    p("== 3. 깜빡이는 픽셀 (밝기 100과 160을 무작위로 오감, 잡음 표준편차 3), 학습률 0.005 ==")
    flick = tests["깜빡이는 픽셀 100/160 + 잡음"][0]
    rec_f, _ = run(flick, 0.005)
    for lo, hi in ((30, 100), (100, 200), (200, 600)):
        n = sum(r["fg"] for r in rec_f[lo:hi])
        p(f"프레임 {lo}~{hi - 1}: 전경 {n}/{hi - lo} ({n / (hi - lo) * 100:.0f}%), "
          f"마지막 가우시안 {['[w %.3f, μ %.1f, σ² %.1f]' % tuple(m) for m in rec_f[hi - 1]['modes']]}, "
          f"배경 가우시안 {background_count(rec_f[hi - 1]['modes'])}개")
    absd = 0
    b = float(flick[0])
    for i, v in enumerate(flick):
        a = rate_at(i, 0.005)
        if i >= 200 and abs(float(v) - b) > 25:
            absd += 1
        b = (1 - a) * b + a * float(v)
    p(f"같은 픽셀을 absdiff(배경 한 값, 문턱 25)로 보면 프레임 200~599 중 전경 {absd}/400 ({absd / 4:.0f}%). 배경이 두 밝기의 중간 {b:.0f}에 머문다")
    p()

    # ---------------------------------------------------------------- 4. 멈춘 물체
    p("== 4. 멈춘 물체 (바닥 132에서 300프레임 뒤 물체 24가 멈춤), 학습률 0.005 ==")
    stop = tests["바닥 132 + 잡음(표준편차 3), 300프레임 뒤 물체 24"][0]
    rec_s, _ = run(stop, 0.005)
    first_bg = next(r["i"] for r in rec_s[300:] if not r["fg"])
    for i in (299, 300, 301, 310, first_bg - 1, first_bg):
        p(describe(rec_s[i]) + f" | 배경 가우시안 {background_count(rec_s[i]['modes'])}개")
    p(f"물체가 나타난 뒤 {first_bg - 300}프레임째에 배경으로 판정 (이론 ln 0.9 / ln 0.995 = {np.log(0.9) / np.log(0.995):.1f})")

    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "logs" / "exp_mog2_mechanics.log").write_text("\n".join(LOG) + "\n")
    draw(rec, rec_f, rec_s)


def draw(rec, rec_f, rec_s) -> None:
    import matplotlib.pyplot as plt

    setup_korean()
    fig, axes = plt.subplots(3, 1, figsize=(11, 9.5))
    cases = [
        (rec, "① 실제 영상 바닥 픽셀: 사람이 한 번 지나감", (0, len(rec))),
        (rec_f, "② 깜빡이는 픽셀 (100 ↔ 160): 가우시안 두 개가 모두 배경", (0, 300)),
        (rec_s, "③ 멈춘 물체 (132 → 24): 22프레임 동안 전경, 그 뒤 배경으로 흡수", (270, 340)),
    ]
    for ax, (r, title, (lo, hi)) in zip(axes, cases):
        r = r[lo:hi]
        t = [q["i"] for q in r]
        for q in r:
            total = 0.0
            for w, mu, var in q["modes"]:
                is_bg = total < BG_RATIO
                total += w
                half = np.sqrt(T_B * var)
                ax.plot([q["i"], q["i"]], [mu - half, mu + half], color="#4C9AFF" if is_bg else "#FFAB00",
                        alpha=min(1.0, 0.25 + w), lw=2.2, solid_capstyle="butt")
        x = np.array([q["x"] for q in r])
        f = np.array([q["fg"] for q in r])
        ax.plot(t, x, color="#172B4D", lw=0.9, label="현재 밝기 x")
        ax.scatter(np.array(t)[f], x[f], color="#DE350B", s=14, zorder=3, label="전경 판정")
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_ylim(0, 255)
        ax.set_xlim(lo, hi - 1)
        ax.set_ylabel("밝기")
    axes[0].plot([], [], color="#4C9AFF", lw=4, label="배경 가우시안 (평균 ± √(16 × 분산))")
    axes[0].plot([], [], color="#FFAB00", lw=4, label="배경이 아닌 가우시안")
    axes[0].legend(loc="lower left", fontsize=8, ncol=2)
    axes[-1].set_xlabel("프레임")
    fig.tight_layout()
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / "mog2_mechanics.png", dpi=130)


if __name__ == "__main__":
    main()
