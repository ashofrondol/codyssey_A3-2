"""MOG2의 학습률이 하는 일: 멈춘 물체가 몇 프레임 만에 배경이 되는가.

README "MOG2는 어떤 모델이고, 왜 학습률이 있나"의 숫자를 만든다.

장면: 20×20 픽셀, 색은 (132, 132, 132)에 잡음(표준편차 3)을 더한 바닥.
300프레임 동안 바닥만 보여 준 뒤, 그 자리에 어두운 물체(24)가 멈춰 200프레임 서 있다.
앱과 같은 설정(history 500, varThreshold 16, 그림자 판정 끔, 처음 30프레임은 학습률 1/(i+1))으로
MOG2에 넣고, 물체가 나타난 뒤 전경 픽셀이 절반 아래로 떨어지는 프레임 수를 잰다.

이론값: 배경 가우시안의 무게는 매 프레임 (1 - a)배가 되고, 무게 큰 순서로 더해 90%(backgroundRatio 0.9)를
넘을 때까지만 배경으로 본다. 그래서 옛 배경의 무게가 0.9 아래로 내려가는 n = ln 0.9 / ln(1 - a)부터
새 물체의 가우시안도 배경이 된다.

실행: uv run python experiments/exp_mog2_learning_rate.py   (결과: logs/exp_mog2_learning_rate.log)
"""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LEARNING_RATES = [0.001, 0.005, 0.01, 0.05, 0.3]
QUIET, STAY, WARMUP, FPS = 300, 200, 30, 25
LOG: list[str] = []


def p(*a) -> None:
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.append(s)


def frames_until_background(lr: float, seed: int = 0) -> int | None:
    rng = np.random.default_rng(seed)
    mog = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=False)
    for i in range(QUIET + STAY):
        value = 132 if i < QUIET else 24
        frame = np.clip(value + rng.normal(0, 3, (20, 20, 3)), 0, 255).astype(np.uint8)
        rate = max(lr, 1.0 / (i + 1)) if i < WARMUP else lr
        mask = mog.apply(frame, learningRate=rate)
        if i >= QUIET and (mask > 200).mean() < 0.5:
            return i - QUIET
    return None


def main() -> None:
    mog = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=False)
    p(f"OpenCV {cv2.__version__} MOG2 설정")
    p(f"  가우시안 수 {mog.getNMixtures()}, backgroundRatio {mog.getBackgroundRatio():.2f}, "
      f"varThreshold {mog.getVarThreshold():g}, varThresholdGen {mog.getVarThresholdGen():g}, "
      f"varInit {mog.getVarInit():g}, varMin {mog.getVarMin():g}, varMax {mog.getVarMax():g}, "
      f"complexityReduction {mog.getComplexityReductionThreshold():.2f}, history {mog.getHistory()}")
    h, w = 288, 384
    p(f"  기억하는 숫자: {w}×{h} = {w * h:,}픽셀 × 가우시안 5개 × (무게 1 + 평균 색 3 + 분산 1) = {w * h * 5 * 5:,}개")
    p()
    p("멈춘 물체가 배경이 되기까지 (바닥 132 → 물체 24, 잡음 표준편차 3, seed 0~4 평균)")
    p("학습률 | 측정 (프레임) | 이론 ln0.9/ln(1-a) | 초 (25fps, 측정)")
    for lr in LEARNING_RATES:
        runs = [frames_until_background(lr, s) for s in range(5)]
        got = float(np.mean(runs))
        theory = math.log(0.9) / math.log(1 - lr)
        p(f"{lr:g} | {got:.1f} (seed별 {runs}) | {theory:.1f} | {got / FPS:.2f}")
    p()
    p("한 번의 갱신 예 (한 채널로 단순화, 학습률 0.005, 배경 가우시안 평균 132, 분산 20, 무게 1)")
    mu, var, a = 132.0, 20.0, 0.005
    x = 134
    d2 = (x - mu) ** 2
    p(f"  새 값 {x}: 차이² {d2:g} < 9 × 분산 {9 * var:g} → 이 가우시안에 속함. 16 × 분산 {16 * var:g} 이하 → 배경")
    p(f"  평균 {mu:g} + 0.005 × ({x} − {mu:g}) = {mu + a * (x - mu):.3f}, 분산 {var:g} + 0.005 × ({d2:g} − {var:g}) = {var + a * (d2 - var):.3f}")
    x = 24
    d2 = (x - mu) ** 2
    p(f"  새 값 {x}: 차이² {d2:,.0f} > 16 × 분산 {16 * var:g} → 전경. 어느 가우시안과도 안 맞아 새 가우시안(무게 0.005, 평균 {x}, 분산 15)을 만든다")
    (ROOT / "logs" / "exp_mog2_learning_rate.log").write_text("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
