"""배경 차분(움직임 찾기)과 객체 감지(덩어리 -> 바운딩 박스).

흐름:  프레임 --(BackgroundModel.apply)--> 전경 마스크 --(clean_mask)--> 정리된 마스크
                                                         --(detect_objects)--> Detection 목록
각 단계를 함수 하나로 나눠, 실험 스크립트가 단계별 결과(마스크, 감지 수)를 따로 측정할 수 있게 했다.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from config import MotionConfig


@dataclass
class Detection:
    """움직이는 덩어리 하나."""

    x: int
    y: int
    w: int
    h: int
    cx: float      # 중심점 x (덩어리 픽셀의 무게중심)
    cy: float      # 중심점 y
    area: float    # 윤곽선 안쪽 넓이 (픽셀)

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.w, self.h)

    @property
    def centroid(self) -> tuple[float, float]:
        return (self.cx, self.cy)


class BackgroundModel:
    """배경 모델. "움직이지 않는 장면"을 기억했다가 현재 프레임과 다른 곳을 전경(흰색 255)으로 돌려준다.

    - mog2:    픽셀마다 밝기 분포를 가우시안 여러 개로 기억하는 OpenCV 구현
               (cv2.createBackgroundSubtractorMOG2). 그림자는 회색(127)으로 따로 표시된다.
    - absdiff: 직접 구현한 방법. 배경 B를 이동 평균으로 갱신하고 |현재 - B| 가 임계값보다 크면 전경.
               B <- (1 - a) * B + a * 현재   (a = 학습률)
    """

    def __init__(self, cfg: MotionConfig):
        self.cfg = cfg
        self.frame_index = 0
        self.prev_ratio = 0.0     # 직전 프레임의 전경 비율 (relearn 판단용)
        if cfg.method == "mog2":
            self.mog = cv2.createBackgroundSubtractorMOG2(
                history=cfg.history, varThreshold=cfg.var_threshold, detectShadows=cfg.detect_shadows)
        elif cfg.method == "absdiff":
            self.bg: np.ndarray | None = None
        else:
            raise ValueError(f"알 수 없는 배경 차분 방법: {cfg.method}")

    def current_rate(self) -> float:
        """이번 프레임에 쓸 학습률. 처음 warmup_frames 동안은 1/(i+1)로 크게 잡아
        "지금까지 본 프레임의 평균"이 곧바로 배경이 되게 한다. 그 뒤에는 설정한 학습률을 쓴다."""
        lr = self.cfg.learning_rate
        if self.frame_index < self.cfg.warmup_frames:
            return max(lr, 1.0 / (self.frame_index + 1))
        if self.cfg.relearn_ratio > 0 and self.prev_ratio > self.cfg.relearn_ratio:
            return max(lr, self.cfg.relearn_rate)      # 화면 대부분이 바뀌었으면 조명 변화로 보고 빨리 다시 배운다
        return lr

    def apply(self, frame: np.ndarray) -> np.ndarray:
        """전경 마스크(0 또는 255, 그림자는 127)를 돌려준다."""
        mask = self._apply(frame)
        self.prev_ratio = float(np.count_nonzero(mask > 200)) / mask.size
        return mask

    def _apply(self, frame: np.ndarray) -> np.ndarray:
        lr = self.current_rate()
        self.frame_index += 1
        if self.cfg.method == "mog2":
            return self.mog.apply(frame, learningRate=lr)

        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)
        if self.bg is None:
            self.bg = gray.copy()
        diff = cv2.absdiff(gray, self.bg)
        mask = np.where(diff > self.cfg.diff_threshold, 255, 0).astype(np.uint8)
        cv2.accumulateWeighted(gray, self.bg, lr)   # bg = (1-lr)*bg + lr*gray
        return mask

    def background_image(self) -> np.ndarray | None:
        if self.cfg.method == "mog2":
            return self.mog.getBackgroundImage()
        return None if self.bg is None else self.bg.astype(np.uint8)


def clean_mask(mask: np.ndarray, open_kernel: int, close_kernel: int) -> np.ndarray:
    """그림자 제거 -> 열림 -> 닫힘.

    - 그림자(127)는 사람 몸이 아니라 바닥에 생긴 어두운 영역이라 버린다(> 200만 남김).
    - 열림(침식 후 팽창): 커널보다 작은 흰 점(카메라 잡음, 압축 잡음)을 지운다.
    - 닫힘(팽창 후 침식): 커널보다 작은 검은 틈(옷 색이 배경과 비슷해 끊긴 부분)을 메워 한 덩어리로 만든다.
    커널 크기가 0 이하이면 그 연산을 건너뛴다(실험용).
    """
    _, m = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)
    if open_kernel > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_kernel, open_kernel))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    if close_kernel > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_kernel, close_kernel))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    return m


def detect_objects(mask: np.ndarray, min_area: float, max_area_ratio: float = 1.0) -> list[Detection]:
    """정리된 마스크에서 바깥 윤곽선을 찾고, 면적 필터를 통과한 덩어리를 Detection으로 만든다."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    max_area = max_area_ratio * mask.shape[0] * mask.shape[1]
    dets: list[Detection] = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area or area > max_area:
            continue
        x, y, w, h = cv2.boundingRect(c)
        m = cv2.moments(c)
        if m["m00"] > 0:
            cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
        else:
            cx, cy = x + w / 2, y + h / 2
        dets.append(Detection(x, y, w, h, cx, cy, area))
    return dets
