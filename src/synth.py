"""특징점 매칭 실험용 장면 만들기: 등록 물체를 배경 위에 돌리고, 기울이고, 가려서 붙인다.

물체를 직접 들고 찍을 카메라가 없어서, 물체 사진(OpenCV 예제 box.png)을 수학적으로 변형해 장면을 만든다.
장점: 각도와 가림 비율을 정확히 정할 수 있고, 정답 위치(네 꼭짓점)를 알아 매칭이 맞았는지 검사할 수 있다.
한계: 실제 촬영과 달리 조명 반사, 원근에 따른 흐림, 손 그림자 같은 효과가 없다.

- 평면 회전(in-plane): 물체를 화면 안에서 시계 방향으로 돌린다. 책을 책상 위에서 돌리는 것과 같다.
- 3D 회전(yaw): 물체를 세로축으로 돌려 비스듬히 보이게 한다. 책을 펼친 채 옆으로 돌리는 것과 같다.
  가로 폭이 cos(각도)만큼 줄고, 먼 쪽이 작아지는 원근이 생긴다.
"""
from __future__ import annotations

import cv2
import numpy as np


def yaw_corners(w: int, h: int, yaw_deg: float, dist_ratio: float = 2.5) -> np.ndarray:
    """폭 w, 높이 h인 평면을 세로축으로 yaw도 돌렸을 때 핀홀 카메라에 비친 네 꼭짓점(원점 중심).
    카메라 거리 D = dist_ratio x w, 초점거리 f = D (정면일 때 크기가 그대로 보이게)."""
    D = dist_ratio * w
    f = D
    t = np.deg2rad(yaw_deg)
    pts = []
    for X0, Y0 in [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]:
        X = X0 * np.cos(t)
        Z = D + X0 * np.sin(t)
        pts.append((f * X / Z, f * Y0 / Z))
    return np.float32(pts)


OCCLUSION_SIDES = ("left", "right", "top", "bottom")


def occlude(img: np.ndarray, frac: float, rng: np.random.Generator, side: str = "right") -> np.ndarray:
    """물체의 side 쪽부터 넓이의 frac만큼을 회색 종이(약한 잡음 포함)로 덮는다.

    가리는 방향에 따라 결과가 크게 달라진다. box.png의 ORB 특징점은 90.6%가 왼쪽 절반에 몰려 있어서,
    오른쪽 50%를 가리면 특징점이 9.4%만 사라지고 왼쪽 50%를 가리면 90.6%가 사라진다.
    그래서 실험(exp_feature_matching.py)은 네 방향을 모두 가려 평균을 낸다."""
    out = img.copy()
    if frac <= 0:
        return out
    h, w = out.shape[:2]
    if side == "right":
        region = (slice(None), slice(int(round(w * (1 - frac))), None))
    elif side == "left":
        region = (slice(None), slice(0, int(round(w * frac))))
    elif side == "bottom":
        region = (slice(int(round(h * (1 - frac))), None), slice(None))
    elif side == "top":
        region = (slice(0, int(round(h * frac))), slice(None))
    else:
        raise ValueError(f"알 수 없는 가림 방향: {side}")
    out[region] = np.clip(170 + rng.normal(0, 4, out[region].shape), 0, 255).astype(out.dtype)
    return out


def place(target: np.ndarray, background: np.ndarray, *, scale: float = 1.0, inplane: float = 0.0,
          yaw: float = 0.0, occlusion: float = 0.0, occ_side: str = "right", center: tuple[float, float] | None = None,
          gain: float = 1.0, noise: float = 3.0, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """target을 변형해 background에 붙인 장면과, 장면 위 물체의 네 꼭짓점(정답)을 돌려준다."""
    rng = np.random.default_rng(seed)
    obj = occlude(target, occlusion, rng, occ_side)
    h, w = obj.shape[:2]
    bh, bw = background.shape[:2]
    cx, cy = center if center is not None else (bw / 2, bh / 2)

    quad = yaw_corners(w, h, yaw) * scale                      # 3D 회전 + 크기
    r = np.deg2rad(inplane)
    R = np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]], np.float32)
    quad = quad @ R.T + np.float32([cx, cy])                   # 평면 회전 + 위치
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    H = cv2.getPerspectiveTransform(src, quad)

    warped = cv2.warpPerspective(obj, H, (bw, bh), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), H, (bw, bh), flags=cv2.INTER_NEAREST)
    scene = background.copy()
    scene[mask > 0] = warped[mask > 0]
    scene = scene.astype(np.float32) * gain
    if noise > 0:
        scene += rng.normal(0, noise, scene.shape)
    return np.clip(scene, 0, 255).astype(np.uint8), quad


def corner_error(pred: np.ndarray | None, truth: np.ndarray) -> float:
    """찾은 네 꼭짓점과 정답 꼭짓점 사이 평균 거리(픽셀). 못 찾으면 nan."""
    if pred is None:
        return float("nan")
    return float(np.linalg.norm(pred.reshape(-1, 2) - truth.reshape(-1, 2), axis=1).mean())
