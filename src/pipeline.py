"""한 프레임을 분석하는 전체 흐름을 묶은 클래스.

main.py(화면이 있는 앱)와 experiments/(화면 없이 숫자만 재는 실험)가 똑같은 VideoAnalyzer를 쓴다.
그래서 실험에서 잰 숫자가 앱에서 보이는 동작과 같다.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from config import AppConfig
from feature_match import MatchResult, TargetMatcher
from motion import BackgroundModel, Detection, clean_mask, detect_objects
from tracker import Track, Tracker


@dataclass
class FrameResult:
    raw_mask: np.ndarray            # 배경 차분 직후 마스크
    mask: np.ndarray                # 모폴로지로 정리한 마스크
    detections: list[Detection]
    tracks: list[Track]             # 이번 프레임에 보인, ID 있는 트랙
    match: MatchResult | None       # 타깃 매칭 결과 (타깃을 등록하지 않았으면 None)


class VideoAnalyzer:
    def __init__(self, cfg: AppConfig, target_images=None):
        self.cfg = cfg
        self.background = BackgroundModel(cfg.motion)
        self.tracker = Tracker(cfg.tracker)
        self.matcher = TargetMatcher(target_images, cfg.feature) if target_images is not None else None
        self.frame_index = -1

    def step(self, frame: np.ndarray) -> FrameResult:
        self.frame_index += 1
        m = self.cfg.motion
        raw = self.background.apply(frame)                              # 배경 차분
        mask = clean_mask(raw, m.open_kernel, m.close_kernel)           # 모폴로지
        dets = detect_objects(mask, m.min_area, m.max_area_ratio)       # 윤곽선 + 면적 필터 + 박스/중심점
        if self.frame_index < m.warmup_frames:                          # 배경을 배우는 동안은 추적하지 않는다
            dets = []
        tracks = self.tracker.update(dets, frame)                       # ID 매칭
        match = None
        if self.matcher is not None:
            every = max(1, self.cfg.feature.every_n_frames)
            if self.frame_index % every == 0 or self.matcher.last is None:
                match = self.matcher.match(frame)
            else:
                match = self.matcher.last
        return FrameResult(raw, mask, dets, tracks, match)
