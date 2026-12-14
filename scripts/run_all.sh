#!/usr/bin/env bash
# 모든 결과(logs/, results/, figures/)를 처음부터 다시 만든다. 데이터를 받은 뒤 약 11분 (Apple M 시리즈, 2026-12-04 측정).
set -euo pipefail
cd "$(dirname "$0")/.."

uv sync
uv run python scripts/download_data.py              # CAVIAR 영상 19개 + 정답 XML + box.png (이미 있으면 건너뜀)
mkdir -p logs
uv run python scripts/make_target_video.py          # TARGET DETECTED 시연 영상

uv run python tests/test_core.py | tee logs/test_core.log
uv run python experiments/exp_background.py         # 학습률, 모폴로지, 그림자, 면적, 조명 반응
uv run python experiments/exp_feature_matching.py   # 특징점 매칭 표, sweep, 완화 시도
uv run python experiments/exp_tracking.py           # 추적 성능 표, 매칭 방법·규칙 비교
uv run python experiments/exp_app_demo.py           # 앱 동작(키, 침입 구역, TARGET DETECTED 구간별)
uv run python experiments/exp_architecture.py       # 구조와 동작 원리 그림 (실제 프레임의 중간값)
uv run python experiments/exp_mechanics.py          # 단계 안의 계산 그림 (픽셀 하나, 모폴로지, 할당, 칼만, FAST, RANSAC)
uv run python experiments/exp_mog2_learning_rate.py  # MOG2 학습률과 멈춘 물체가 배경이 되는 시간
uv run python experiments/exp_mog2_mechanics.py      # MOG2를 NumPy로 다시 짜 OpenCV와 대조, 픽셀 하나 따라가기
uv run --with scipy --with filterpy python experiments/exp_framework_compare.py   # 실제 라이브러리와 비교 (임시 설치)
uv run python experiments/exp_lineage.py           # 계보 그림 2장 (데이터 안 씀)
