"""모든 조절 값(파라미터)을 한곳에 모은 파일.

왜 따로 두는가
- 학습률, 면적 임계값, 거리 임계값, 사라짐 허용 프레임 수 같은 값은 영상(해상도, 카메라 높이,
  사람 크기, fps)이 바뀌면 다시 맞춰야 한다. 코드 곳곳에 숫자가 흩어져 있으면 무엇을 고쳐야 하는지
  찾기 어렵다.
- 그래서 값은 이 파일의 dataclass 기본값에만 두고, 실행할 때는 명령줄 옵션(main.py)이나
  실험 스크립트(experiments/)가 이 값을 덮어쓴다.
- 영상에 따라 바꿔야 하는 값과 실험에서 비교한 값은 모두 여기 있다. 다만 알고리즘 코드에 직접 쓴
  숫자도 일부 있다. 실험에서 바꿔 보지 않았고 영상이 바뀌어도 그대로 두는 내부 값들이다:
  칼만 필터의 잡음 크기 Q·R·P(tracker.make_kalman), 색 히스토그램 칸 수 16x8과 갱신 비율 0.8/0.2
  (tracker.color_hist, Tracker._update_track), absdiff 전 흐림 5x5(motion.py), MOG2 마스크에서 사람으로
  남길 값 > 200(motion.clean_mask, 그림자 127을 버림), Hungarian 짝 없음 벌점 = 임계값의 절반
  (tracker.hungarian_gated), 침입 경고 재무장 25프레임(zone.IntrusionZone 인자).

기본값은 CAVIAR 로비 영상(384x288, 25fps, 천장 카메라, 사람 크기 약 20x40 픽셀)에 맞춘 값이다.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class MotionConfig:
    """배경 차분과 객체 감지(motion.py)."""

    method: str = "mog2"          # "mog2": OpenCV 혼합 가우시안 / "absdiff": 직접 구현한 이동 평균 배경
    learning_rate: float = 0.005  # 배경이 새 프레임을 받아들이는 비율. 0이면 배경 고정, 1이면 직전 프레임이 배경
    history: int = 500            # MOG2가 기억하는 프레임 수 (learning_rate < 0일 때 자동 학습률 = 1/history)
    var_threshold: float = 16.0   # MOG2: 픽셀이 배경 분포에서 얼마나 벗어나야 전경인지 (마할라노비스 거리 제곱)
    diff_threshold: int = 25      # absdiff: 배경과 밝기 차이가 이 값보다 크면 전경
    detect_shadows: bool = False  # MOG2 그림자 판정. 켜면 어두운 옷을 그림자(회색 127)로 보고 지워 사람이 끊긴다
                                  # (켰을 때와 끈 때의 감지 재현율 비교: logs/exp_background.log)
    warmup_frames: int = 30       # 처음 이 프레임 수 동안은 배경만 학습 (학습률 1/(i+1)로 평균을 빨리 만든다)
    open_kernel: int = 3          # 열림(침식 후 팽창) 커널 크기: 작은 점 잡음 제거
    close_kernel: int = 7         # 닫힘(팽창 후 침식) 커널 크기: 한 사람 안의 구멍과 끊김 메우기
    min_area: int = 40            # 이보다 작은 덩어리는 무시 (픽셀 수). CAVIAR 사람 박스는 300~1500
    max_area_ratio: float = 0.5   # 화면의 이 비율보다 큰 덩어리는 조명 변화 같은 전체 변화로 보고 버린다
    # 조명 급변 대응 실험용 (0이면 끔): 직전 프레임 전경 비율이 relearn_ratio를 넘으면
    # 그 프레임은 학습률을 relearn_rate로 올려 배경을 빨리 다시 배운다.
    relearn_ratio: float = 0.0
    relearn_rate: float = 0.3


@dataclass
class TrackerConfig:
    """ID 관리(tracker.py)."""

    metric: str = "distance"      # "distance": 중심점 거리 / "iou": 박스 겹침 비율
    matcher: str = "greedy"       # "greedy": 가까운 짝부터 / "hungarian": 거리 합이 최소인 짝 (보너스 1)
    max_distance: float = 40.0    # 이보다 멀면 같은 객체로 보지 않는다 (픽셀). 25fps에서 사람은 프레임당 1~4픽셀 이동
    min_iou: float = 0.05         # metric="iou"일 때 이보다 덜 겹치면 같은 객체로 보지 않는다
    max_disappeared: int = 15     # 이 프레임 수보다 오래 안 보이면 ID 삭제 (25fps에서 0.6초)
    use_kalman: bool = False      # 칼만 필터로 다음 위치를 예측해 매칭 (보너스 4)
    trail_length: int = 64        # 화면에 그릴 궤적 점 개수
    min_hits: int = 3             # 이 프레임 수 이상 매칭된 트랙에만 ID를 주고 화면/측정에 내보낸다 (깜빡이는 잡음 제거)
    # 아래 두 개는 "규칙을 더해 ID Switch를 막아 보는" 실험용 옵션이다(0이면 끈다).
    size_gate: float = 0.0        # 넓이가 이 배수 이상 바뀌면 같은 객체로 보지 않는다 (예: 2.0이면 0.5배~2배만 허용)
    color_weight: float = 0.0     # 색 히스토그램 차이(0~1)에 이 값(픽셀 단위)을 곱해 거리 비용에 더한다
    # 아래는 딥러닝 없이 "다시 나타난 사람을 같은 ID로" 알아보는 재식별(re-ID) 실험용 옵션이다(0/False면 끈다).
    reid_frames: int = 0          # 지운 ID를 색 히스토그램과 함께 이 프레임 수만큼 "실종자 명단"에 보관한다
    reid_max_color: float = 0.35  # 명단과 새 후보의 색 차이(Bhattacharyya 0~1)가 이보다 작아야 같은 사람으로 본다
    reid_max_distance: float = 100.0  # 마지막으로 본 위치에서 이 거리(픽셀) 안에 나타나야 같은 사람으로 본다
    freeze_on_overlap: bool = False   # 감지 박스가 다른 사람 박스와 겹친 프레임에는 색 히스토그램을 갱신하지 않는다


@dataclass
class FeatureConfig:
    """특징점 매칭(feature_match.py)."""

    method: str = "orb"           # "orb" 또는 "sift"
    n_features: int = 1000        # ORB가 뽑는 최대 특징점 수
    ratio: float = 0.75           # Lowe 비율 검사: 1등 거리 < ratio x 2등 거리일 때만 매칭 인정
    min_inliers: int = 15         # RANSAC 호모그래피 inlier가 이 수 이상이면 "TARGET DETECTED"
    ransac_threshold: float = 5.0 # RANSAC 재투영 허용 오차 (픽셀)
    every_n_frames: int = 1       # 몇 프레임마다 매칭할지 (속도 조절용)


@dataclass
class AppConfig:
    motion: MotionConfig = field(default_factory=MotionConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    feature: FeatureConfig = field(default_factory=FeatureConfig)
