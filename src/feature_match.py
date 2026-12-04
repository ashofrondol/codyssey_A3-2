"""특징점 매칭으로 미리 등록한 물체(타깃)를 영상에서 다시 찾는다.

순서
1. 등록 이미지 1장에서 특징점(모서리처럼 눈에 띄는 점)과 기술자(그 점 주변 무늬를 숫자로 요약)를 뽑는다.
   - ORB: 256비트 이진 기술자. 비교는 해밍 거리(다른 비트 수).
   - SIFT: 128차원 실수 기술자. 비교는 유클리드 거리.
2. 프레임에서도 같은 방법으로 특징점을 뽑는다.
3. 등록 이미지의 점마다 프레임에서 가장 가까운 점 2개를 찾고(knnMatch, k=2),
   1등이 2등보다 확실히 가까울 때만(1등 < ratio x 2등) 매칭으로 인정한다(Lowe 비율 검사).
4. 매칭된 점들로 호모그래피(평면 물체가 어떻게 보이는지 나타내는 3x3 변환)를 RANSAC으로 구한다.
   이 변환에 맞는 점(inlier)이 min_inliers개 이상이면 "TARGET DETECTED".
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from config import FeatureConfig


@dataclass
class MatchResult:
    target_keypoints: int          # 등록 이미지에서 뽑은 특징점 수
    frame_keypoints: int           # 프레임에서 뽑은 특징점 수
    good_matches: int              # 비율 검사를 통과한 매칭 수
    inliers: int                   # 호모그래피에 맞는 매칭 수 (= 최종 "매칭된 특징점 수")
    detected: bool
    corners: np.ndarray | None     # 프레임 위 타깃의 네 꼭짓점 (그리기용)

    @property
    def match_rate(self) -> float:
        """매칭률 = 최종 매칭된 특징점 수 / 등록 이미지의 특징점 수."""
        return self.inliers / self.target_keypoints if self.target_keypoints else 0.0


def make_detector(cfg: FeatureConfig):
    if cfg.method == "orb":
        return cv2.ORB_create(nfeatures=cfg.n_features), cv2.NORM_HAMMING
    if cfg.method == "sift":
        return cv2.SIFT_create(), cv2.NORM_L2
    raise ValueError(f"알 수 없는 특징점 방법: {cfg.method}")


class TargetMatcher:
    def __init__(self, target_images: np.ndarray | list[np.ndarray], cfg: FeatureConfig | None = None):
        """target_images: 등록 이미지 1장(BGR) 또는 여러 장(여러 각도 등록 실험용)."""
        self.cfg = cfg or FeatureConfig()
        self.detector, norm = make_detector(self.cfg)
        self.matcher = cv2.BFMatcher(norm)
        if isinstance(target_images, np.ndarray):
            target_images = [target_images]
        self.templates = []
        for img in target_images:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
            kp, des = self.detector.detectAndCompute(gray, None)
            h, w = gray.shape
            corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
            self.templates.append((kp, des, corners))
        self.last: MatchResult | None = None

    @property
    def target_keypoints(self) -> int:
        return len(self.templates[0][0])

    def match(self, frame: np.ndarray) -> MatchResult:
        """프레임 한 장에서 타깃을 찾는다. 등록 이미지가 여러 장이면 inlier가 가장 많은 것을 고른다."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        kp_f, des_f = self.detector.detectAndCompute(gray, None)
        best = None
        for kp_t, des_t, corners in self.templates:
            res = self._match_one(kp_t, des_t, corners, kp_f, des_f)
            if best is None or res.inliers > best.inliers:
                best = res
        self.last = best
        return best

    def _match_one(self, kp_t, des_t, corners, kp_f, des_f) -> MatchResult:
        cfg = self.cfg
        n_t, n_f = len(kp_t), len(kp_f)
        if des_t is None or des_f is None or n_t < 2 or n_f < 2:
            return MatchResult(n_t, n_f, 0, 0, False, None)
        good = []
        for pair in self.matcher.knnMatch(des_t, des_f, k=2):
            if len(pair) == 2 and pair[0].distance < cfg.ratio * pair[1].distance:
                good.append(pair[0])
        inliers, quad = 0, None
        if len(good) >= 4:
            src = np.float32([kp_t[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            dst = np.float32([kp_f[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
            H, mask = cv2.findHomography(src, dst, cv2.RANSAC, cfg.ransac_threshold)
            if H is not None:
                inliers = int(mask.sum())
                quad = cv2.perspectiveTransform(corners, H)
        detected = inliers >= cfg.min_inliers and quad is not None and _is_sane_quad(quad)
        return MatchResult(n_t, n_f, len(good), inliers, detected, quad if detected else None)


def _is_sane_quad(quad: np.ndarray) -> bool:
    """호모그래피로 옮긴 사각형이 꼬이지 않았는지(볼록하고 넓이가 있는지) 확인. 엉뚱한 매칭 거르기."""
    pts = quad.reshape(-1, 2)
    return bool(cv2.isContourConvex(pts.astype(np.float32)) and cv2.contourArea(pts.astype(np.float32)) > 100)
