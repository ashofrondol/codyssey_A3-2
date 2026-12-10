# A3-2 : 영상 속 움직이는 사람·물건을 따라가며 표시해주기

> 분야: AI/SW 심화 · 컴퓨터 비전 · 학습시간: 80시간 · 필수
>
> 과제 명세 원문: [docs/A3-2.pdf](docs/A3-2.pdf) · 한계 분석 보고서: [report.md](report.md) · 공부 순서와 개념 정리: [STUDY.md](STUDY.md)

## 목차

- [프로젝트 개요](#프로젝트-개요)
- [결과 요약](#결과-요약)
- [설치 방법](#설치-방법)
- [실행 방법](#실행-방법)
- [재현 방법](#재현-방법)
- [모듈 구조](#모듈-구조)
- [핵심 동작 설명](#핵심-동작-설명)
- [구조와 동작 원리](#구조와-동작-원리)
- [실제 프레임워크와 비교](#실제-프레임워크와-비교)
- [파라미터 관리](#파라미터-관리)
- [요구 사항별 위치](#요구-사항별-위치)
- [할 일](#할-일)
- [보너스 과제](#보너스-과제)
- [데이터셋](#데이터셋)
- [명세에서 확인할 점](#명세에서-확인할-점)
- [참고 자료](#참고-자료)

## 프로젝트 개요

딥러닝 없이 OpenCV만으로 **영상 속 움직이는 사람을 찾아 고유 ID를 붙여 따라가고**, **미리 등록한 물체가 나타나면 "TARGET DETECTED"를 띄우는** 애플리케이션을 만들었다. 그리고 이 고전적 방법이 어디서 왜 무너지는지 30개 장면에서 숫자로 측정했다.

| 단계 | 방법 | 코드 |
|---|---|---|
| 움직임 찾기 | MOG2 배경 차분 (직접 구현한 absdiff도 있음) → 열림·닫힘 → 윤곽선 → 면적 필터 → 박스·중심점 | [`src/motion.py`](src/motion.py) |
| ID 붙이기 | 이전 트랙과 현재 감지의 거리 행렬 → 가까운 짝끼리 같은 ID, 사라지면 15프레임 뒤 삭제, 새로 나타나면 새 ID | [`src/tracker.py`](src/tracker.py) |
| 물체 다시 찾기 | ORB(또는 SIFT) 특징점 → 비율 검사 → RANSAC 호모그래피 → inlier 15개 이상이면 TARGET DETECTED | [`src/feature_match.py`](src/feature_match.py) |
| 화면과 키 | 박스, ID, 빨간 궤적, FPS, `q`·`s`·`p` 키, 마우스로 침입 구역 지정 | [`src/main.py`](src/main.py), [`src/overlay.py`](src/overlay.py), [`src/zone.py`](src/zone.py) |
| 측정 | CAVIAR 손 표시 정답과 비교해 ID Switch·추적 실패를 명세 정의대로 셈 | [`src/evaluate.py`](src/evaluate.py), [`src/events.py`](src/events.py) |

![앱 화면: TARGET DETECTED와 추적](figures/app_snapshot_2.png)

## 결과 요약

### 명세 기준 통과 여부

| 항목 | 명세 기준 | 결과 | 통과 |
|---|---|---|---|
| 영상 입력 | `cv2.VideoCapture`로 웹캠 또는 파일 | 파일(`--source 경로`)과 웹캠(`--source 0`)을 받는다. 파일 입력은 창을 띄운 실행과 창 없는 실행 모두 확인했다. **웹캠은 이 환경에서 실행해 보지 못했다** | ✅ |
| FPS 화면 표시 | 현재 FPS 계산·표시 | 왼쪽 위 `FPS: ...` (지수 이동 평균). CAVIAR 384×288에서 화면 출력 없이 395.1fps | ✅ |
| 키보드 제어 | `q` 종료, `s` 저장, `p` 일시정지 | `--keys` 재생으로 확인: 일시정지 30회차 동안 프레임이 멈추고, 스냅샷 2장 저장, `q`로 251프레임에서 종료 ([로그](logs/exp_app_demo.log)). 입력이 없으면 영상 끝까지 재생 후 정상 종료 | ✅ |
| 배경 차분 + 모폴로지 | MOG2 또는 absdiff, 열림·닫힘 | 둘 다 구현. 커널 6가지 비교 | ✅ |
| 학습률 실험 | 최소 3가지 값 | MOG2·absdiff 각각 5가지 (0, 0.001, 0.005, 0.05, 0.3) | ✅ |
| 객체 감지 | 윤곽선, 면적 필터, 박스·중심점 | `detect_objects()`. 면적 임계값 4가지 비교 | ✅ |
| `Tracker` 분리 | 별도 파일 `tracker.py` | [`src/tracker.py`](src/tracker.py). 거리 행렬, 최근접 매칭, ID 삭제·부여, 궤적 저장 | ✅ |
| 특징점 매칭 | 이미지 1장 로드, ORB/SIFT, 매 프레임 매칭, TARGET DETECTED | 시연 영상에서 물체 없는 70프레임 오탐 0, 정면·평면 회전·가림(오른쪽부터) 구간 100% 검출 | ✅ |
| 테스트 영상 | 최소 1개, "두 객체 겹침" 20~30초 필수 | CAVIAR 19개. 필수 시나리오 대표 `Meet_WalkSplit` 24.9초 | ✅ |
| 추적 성능 표 | 단일 10, 겹침 10, 정지 5, 조명 5 | 30개 장면 모두 측정 (조명 5개는 밝기 변화를 합성) | ✅ |
| ID Switch·조건별 실패율 | 명세 정의(5프레임, 10프레임, 50% 가림 제외) | 아래 표. 장면별 기록은 명세 템플릿 그대로 [CSV](results/tracking_records.csv) | ✅ |
| 특징점 매칭 성능 표 | 정면, 30·60도 회전, 30·50% 가림 | ORB·SIFT 모두, 회전은 평면·3D 두 가지 (합성 장면) | ✅ |
| 분석 보고서 | 측정 결과, 실패 조건, 한계와 딥러닝 결론 | [report.md](report.md) | ✅ |

### 추적 성능 (기본 설정: 중심점 거리 + Greedy)

| 상황 | 테스트 | ID Switch | 추적 실패 | 실패율 | 평균 유지율 |
|---|---|---|---|---|---|
| 단일 객체 이동 | 10 | 2 | 3 | 40% | 90.3% |
| 두 객체 겹침 | 10 | 16 | 20 | **90%** | 57.7% |
| 객체 일시 정지 | 5 | 4 | 2 | 80% | 54.8% |
| 조명 변화 | 5 | 4 | 6 | **100%** (조명 변화 없이 같은 장면: 60%) | 49.1% |

실패율 = ID Switch나 추적 실패가 1번이라도 난 테스트의 비율. 출처: [logs/exp_tracking.log](logs/exp_tracking.log)

### 특징점 매칭 (ORB, 장면 5개 평균)

| 조건 | 추출 | 매칭(inlier) | 매칭률 | 찾음 |
|---|---|---|---|---|
| 정면 | 865 | 171.6 | 19.8% | 100% |
| 30도 회전 (평면 / 3D) | 865 | 177.6 / 168.8 | 20.5% / 19.5% | 100% / 100% |
| 60도 회전 (평면 / 3D) | 865 | 184.2 / 6.2 | 21.3% / **0.7%** | 100% / **0%** |
| 30% 가림 (네 방향 평균) | 865 | 121.2 | 14.0% | 100% |
| 50% 가림 (네 방향 평균) | 865 | 78.5 | 9.1% | **75%** |

가림은 왼쪽·오른쪽·위·아래에서 각각 가려 평균을 냈습니다. ORB 특징점의 90.6%가 물체 왼쪽 절반에 있어, 왼쪽 50%를 가리면 실패(inlier 7)하고 오른쪽 50%를 가리면 거의 그대로(157)입니다.

SIFT 표와 각도·가림 sweep, 완화 시도는 [report.md 2절](report.md#2-특징점-매칭-성능-측정)과 [5절](report.md#5-hand-crafted-feature의-한계).

### 핵심 결론 ([report.md](report.md))

- **겹침**: 두 사람이 한 덩어리가 되면 위치 정보가 하나로 합쳐진다. 거리 임계값 20/40/80px, 사라짐 허용, 넓이 제한, Hungarian, IoU, 칼만 필터 어떤 것도 겹침 실패율을 90% 아래로 내리지 못했다. 겹침 IDSW는 색 히스토그램(외형)이 16 → 14로 가장 많이 줄였고, 위치 규칙 중에는 사라짐 허용 50프레임만 16 → 15로 1개 줄였다(전체 IDSW도 22로 조명 대응 규칙과 함께 가장 적었다). **위치만으로는 객체를 구분할 수 없다.**
- **학습률**: 0.005에서 걷는 사람 재현율 84.4%로 가장 좋았다. 0.05로 올리면 조명 변화에서 2프레임 만에 회복하지만 걷는 사람까지 배경에 먹혀 40.0%로 떨어진다. 0으로 내리면 조명 변화에서 회복하지 못한다.
- **조명 변화**: 밝기를 절반으로 바꾸면 화면 99.5%가 전경이 되어 21프레임(0.84초) 동안 아무도 감지하지 못한다. "전경이 50%를 넘으면 학습률을 0.3으로" 규칙을 넣자 조명 장면 IDSW가 4 → 0, 유지율이 49.1% → 75.8%로 좋아졌다.
- **특징점**: 평면 회전은 0~180도 모두 찾았지만 3D 회전은 60도에서 ORB·SIFT 모두 실패했다. 비스듬한 모습을 미리 등록하자 SIFT가 70도까지 찾았다. "변형을 보여 주면 나아진다"는 것이 학습된 특징이 필요한 이유다.

## 설치 방법

Python 3.10 이상. 의존성은 OpenCV(`opencv-python`, SIFT 포함), NumPy, Matplotlib(그래프)뿐이다. 딥러닝 모델, `cv2.dnn`, MediaPipe는 쓰지 않는다.

```bash
pip install -r requirements.txt
```

[uv](https://docs.astral.sh/uv/)를 쓰면 가상 환경 생성과 설치를 한 번에 한다.

```bash
uv sync
```

데이터 받기 (CAVIAR 영상 19개와 정답 XML, 약 230MB → `data/caviar/`, git 제외):

```bash
uv run python scripts/download_data.py
```

## 실행 방법

필수 시나리오 영상으로 앱 실행:

```bash
uv run python src/main.py --source data/caviar/Meet_WalkSplit/Meet_WalkSplit.mpg --realtime
```

웹캠으로 실행 (카메라를 고정해야 한다):

```bash
uv run python src/main.py --source 0
```

TARGET DETECTED 시연 (먼저 시연 영상을 만든다. 등록 이미지 `box.png`는 `scripts/download_data.py`가 영상과 함께 받는다):

```bash
uv run python scripts/make_target_video.py
```

```bash
uv run python src/main.py --source data/target/target_demo.mp4 --target data/target/box.png --realtime
```

| 키·마우스 | 동작 |
|---|---|
| `q` (또는 ESC) | 종료 |
| `s` | 현재 화면을 `outputs/snapshots/snapshot_프레임번호.png`로 저장 |
| `p` | 일시정지 / 재개 |
| `m` | 오른쪽 위에 전경 마스크 보기 / 끄기 |
| 마우스 왼쪽 끌기 | 침입 구역 지정 (오른쪽 클릭: 지우기). 중심점이 들어오면 경고, `outputs/intrusion_log.csv`에 기록 |

주요 옵션: `--lr 0.05`(학습률), `--bg absdiff`, `--matcher hungarian`, `--metric iou`, `--kalman`, `--feature sift`, `--zone x,y,w,h`, `--light "200:0.5"`(200프레임부터 밝기 0.5배), `--save-video 경로`, `--no-display --keys "60:s,120:p,150:p,280:q"`(창 없이 키 입력 재생). 전체는 `--help`.

## 재현 방법

모든 로그, 표(CSV), 그림을 처음부터 다시 만든다. 데이터를 받은 뒤 약 11분 걸렸다. 결과는 `logs/`, `results/`, `figures/`에 생긴다.

```bash
./scripts/run_all.sh
```

| 단계 | 명령 | 결과 |
|---|---|---|
| 핵심 로직 검사 44개 | `uv run python tests/test_core.py` | [logs/test_core.log](logs/test_core.log) |
| 배경 차분 실험 | `uv run python experiments/exp_background.py` | [logs/exp_background.log](logs/exp_background.log), `figures/background_*.png` |
| 특징점 매칭 실험 | `uv run python experiments/exp_feature_matching.py` | [logs/exp_feature_matching.log](logs/exp_feature_matching.log), `figures/feature_*.png` |
| 추적 성능 측정 | `uv run python experiments/exp_tracking.py` | [logs/exp_tracking.log](logs/exp_tracking.log), [results/tracking_records.csv](results/tracking_records.csv) |
| 앱 동작 확인 | `uv run python experiments/exp_app_demo.py` | [logs/exp_app_demo.log](logs/exp_app_demo.log), [logs/intrusion_demo.csv](logs/intrusion_demo.csv) |
| 구조와 동작 원리 그림 | `uv run python experiments/exp_architecture.py` | [logs/exp_architecture.log](logs/exp_architecture.log), `figures/arch_*.png` |
| 실제 라이브러리와 비교 | `uv run --with scipy --with filterpy python experiments/exp_framework_compare.py` | [logs/exp_framework_compare.log](logs/exp_framework_compare.log) |

**시드와 결정성**: 학습이나 무작위 초기화가 없어서 같은 영상이면 같은 결과가 나온다. 내 코드에서 무작위가 쓰이는 곳은 합성 장면의 잡음(`src/synth.py`, seed 0~4)과 검사용 무작위 행렬뿐이고 모두 고정했다. 비교용 OpenCV `TrackerMIL`만 실행마다 결과가 달라 5번 평균을 적었다. 배경 차분·특징점 실험은 개발 중 실행과 최종 실행의 숫자가 모두 같았다. **처리 속도(FPS)만은 컴퓨터 부하에 따라 달라진다.** 640×480에서 ORB 매칭까지 포함한 속도는 다른 작업이 많이 돌던 전체 실행에서 7.3fps, 부하가 적을 때 `exp_app_demo.py`만 돌리면 54.9fps, 침입 구역 수정 후 다시 돌렸을 때 81.8fps, 리뷰 반영 후 다시 돌린 현재 로그에서는 96.4fps(SIFT 19.9fps)로 실행마다 달랐다. 검출률·ID·이벤트 수 같은 다른 숫자는 실행마다 같았다.

## 모듈 구조

```
codyssey_A3-2/
├── src/
│   ├── main.py             # 앱: 영상 읽기, 키 처리, 화면 표시, 스냅샷, 영상 저장
│   ├── pipeline.py         # 한 프레임 분석 흐름 (배경 차분 → 감지 → 추적 → 매칭). 앱과 실험이 같이 씀
│   ├── config.py           # 모든 파라미터 (dataclass)
│   ├── motion.py           # BackgroundModel(MOG2/absdiff), clean_mask(열림·닫힘), detect_objects
│   ├── tracker.py          # Tracker 클래스: 거리/IoU 비용 행렬, Greedy/Hungarian, 칼만, ID 관리, 궤적
│   ├── hungarian.py        # NumPy만으로 구현한 Hungarian, 비교용 Greedy
│   ├── feature_match.py    # TargetMatcher: ORB/SIFT, 비율 검사, RANSAC
│   ├── overlay.py          # 화면 그리기
│   ├── zone.py             # 침입 감지 구역 (마우스, 판정, CSV 로그)
│   ├── lighting.py         # 조명 급변 흉내
│   ├── synth.py            # 특징점 실험용 장면 합성 (평면·3D 회전, 네 방향 가림)
│   ├── groundtruth.py      # CAVIAR 정답 XML 읽기
│   ├── events.py           # 정답에서 측정 장면 고르기 (단일, 겹침, 정지)
│   ├── evaluate.py         # 정답과 비교해 ID Switch·추적 실패·유지율 세기
│   └── plotting.py         # 그래프 공통 설정 (AppleGothic, 마이너스 기호)
├── experiments/            # exp_background, exp_feature_matching, exp_tracking, exp_app_demo,
│                           # exp_architecture(동작 원리 그림), exp_framework_compare(라이브러리 비교)
├── scripts/                # download_data.py, make_target_video.py, run_all.sh
├── tests/test_core.py      # Hungarian, Tracker 규칙, 측정 규칙, 침입 구역, 키 처리 검사
├── logs/  results/  figures/   # 실행 결과 (저장소에 포함)
├── data/                   # 영상과 이미지 (git 제외, 스크립트로 받음)
├── outputs/                # 스냅샷, 결과 영상 (git 제외)
├── report.md  STUDY.md  docs/A3-2.pdf  docs/dataset_survey.md
└── pyproject.toml  requirements.txt  uv.lock
```

**나눈 기준**: 처리 단계마다 파일 하나다(움직임 → 추적 → 매칭 → 그리기). 각 파일은 앞 단계의 결과 형식(마스크, Detection, Track)만 알고, 영상이나 화면은 모른다. 그래서 실험 스크립트가 화면 없이 같은 코드를 돌려 숫자를 잴 수 있고, 한 단계만 바꿔 비교할 수 있다.

## 핵심 동작 설명

**메인 루프와 Tracker의 역할 분담**

```
main.py (반복)                         pipeline.VideoAnalyzer.step(frame)
  cap.read() ─────────────────────▶   BackgroundModel.apply   → 전경 마스크
  (조명 흉내)                          clean_mask              → 열림·닫힘
                                       detect_objects          → Detection 목록 (박스, 중심점, 넓이)
                                       Tracker.update(dets)    → ID 붙은 Track 목록   ← tracker.py
                                       TargetMatcher.match     → TARGET DETECTED 여부
  zone.check, overlay.draw ◀──────── FrameResult
  imshow, waitKey → handle_key(q/s/p/m)
```

`Tracker`는 영상, 화면, 키를 모른다. Detection 목록만 받아 "이번 감지가 지난 프레임의 누구인가"만 정한다. 그래서 감지 방법(MOG2 ↔ absdiff)을 바꾸거나 화면 없이 실험할 때도 Tracker 코드는 그대로다.

**거리 행렬 매칭** ([`src/tracker.py`](src/tracker.py)): `distance_matrix()`가 트랙 n개 × 감지 m개 거리 행렬을 한 번에 계산한다 → `cost_matrix()`가 `max_distance`(40px)를 넘는 칸을 막는다 → `assign()`이 Greedy(기본) 또는 Hungarian으로 짝을 정한다 → `update()`가 짝 있는 트랙은 갱신, 짝 없는 트랙은 `disappeared`를 올리고 15프레임을 넘으면 삭제, 짝 없는 감지는 ID 없는 후보 트랙으로 만들고 3번 매칭되면 ID를 준다(후보는 한 프레임 놓쳐도 봐주고, 2프레임 연속 놓치면 지운다).

**사라진 객체 vs 새 객체**: 기존 트랙인데 40px 안에 감지가 없으면 "사라짐 후보"로 15프레임(0.6초) 기억한다. 배경 차분은 한두 프레임씩 사람을 놓치기 때문에 바로 지우면 같은 사람이 새 ID를 받는다(사라짐 허용을 5프레임으로 줄이면 발급 ID가 289 → 386개로 늘었다). 살아 있는 어떤 트랙과도 40px 안에 없는 감지는 새 객체다. 깜빡이는 잡음에 ID를 쓰지 않도록 3번 매칭된 뒤 ID를 준다(중간에 한 프레임 빠진 것은 허용).

## 구조와 동작 원리

이 프로젝트에는 **학습된 모델이 없다.** 사람이 정한 처리 단계가 순서대로 이어진 고정된 파이프라인이고, 조절 값은 `src/config.py`의 29개(학습률, 커널 크기, 거리 임계값 등)가 전부다. 이 값들도 데이터에서 배운 것이 아니라 실험을 보고 사람이 골랐다. 아래 그림과 숫자는 앱과 같은 코드를 실제 영상에 돌려 중간값을 꺼낸 것이다(`uv run python experiments/exp_architecture.py`, 출처 [logs/exp_architecture.log](logs/exp_architecture.log)).

```
프레임 ─▶ ① 배경 차분 ─▶ ② 열림·닫힘 ─▶ ③ 윤곽선·면적 필터 ─▶ 감지 목록 (박스, 중심점)
                                                                   │
           ┌───────────────────────────────────────────────────────┘
           ▼
  ④ 비용 행렬 (트랙 n개 × 감지 m개: 거리 또는 1 − IoU, 칼만이면 예측 위치 기준)
  ⑤ 임계값 넘는 칸 막기 (40px / IoU 0.05)
  ⑥ 할당 (Greedy 또는 Hungarian)
  ⑦ 짝 있는 트랙: 위치 갱신·궤적 추가 / 짝 없는 트랙: 안 보인 프레임 +1 (15 넘으면 삭제)
     짝 없는 감지: 새 후보 (3번 이어지면 새 ID)

등록 이미지 + 프레임 ─▶ ORB 특징점·기술자 ─▶ 1등·2등 후보 ─▶ 비율 검사 ─▶ RANSAC 호모그래피 ─▶ inlier ≥ 15 이면 TARGET DETECTED
```

### 한 프레임에서 일어나는 일 (추적)

`Meet_WalkSplit` 111프레임(384×288 = 110,592픽셀). 이 프레임에는 "ID 유지", "새 후보", "짝 없는 트랙"이 모두 나온다.

![추적 한 바퀴](figures/arch_tracking_steps.png)

| 단계 | 하는 일 | 이 프레임의 실제 값 |
|---|---|---|
| ① 배경 차분 | 픽셀마다 "평소 밝기 분포"를 기억해 두고, 벗어난 픽셀을 흰색으로 | 2.82%의 픽셀이 흰색 |
| ② 열림 3 → 닫힘 7 | 3×3보다 작은 흰 점을 지우고, 7×7보다 작은 검은 틈을 메운다 | 1.86%로 줄어듦 |
| ③ 윤곽선 → 박스·중심점 | 흰 덩어리마다 바깥선을 따라가 박스를 만들고, 덩어리 픽셀 좌표의 평균을 중심점으로 | 넓이 40 이상 덩어리 5개(d0~d4) |
| ④ 거리 행렬 | 직전 트랙 5개 × 감지 5개의 중심점 거리 25칸 | 예: 트랙 T2(ID 1) (101.1, 171.1)과 d3 (101.9, 170.3) → √(0.8² + 0.8²) = 1.1px |
| ⑤ 막기 | 40px보다 먼 칸은 짝이 될 수 없다 | 25칸 중 20칸 막힘. 트랙마다 남는 칸이 1개씩뿐이다 |
| ⑥ Greedy 할당 | 가장 작은 칸부터 고르고, 고른 행과 열은 다시 쓰지 않는다 | 1.0(T5→d2), 1.1(T2→d3), 2.9(T6→d1), 7.4(T11→d0) 순서. 다음으로 작은 11.6(T3→d0)은 d0이 이미 쓰여서 못 고름 |
| ⑦ 결과 | 짝 있는 트랙은 같은 ID 유지, 짝 없는 것은 따로 처리 | ID 1, 3, 4, 5 유지. T3(ID 2)는 짝 없음 → 안 보인 프레임 0 → 1(15까지 기억). d4는 가장 가까운 트랙도 45.3px라 막힘 → 새 후보 T14(3번 이어지면 ID) |

### 칼만 필터: 다음 위치 예측 (`--kalman`)

상태는 [x, y, 속도 x, 속도 y] 4개다. 매 프레임 감지를 보기 **전에** "다음 위치 = 지금 위치 + 속도"로 예측하고, 그 예측 위치로 거리 행렬을 만든다. 감지를 본 뒤에는 예측과 측정을 섞어 위치와 속도를 고친다. 섞는 비율은 "움직임이 얼마나 불규칙한가(Q)"와 "감지 중심점이 얼마나 흔들리나(R)"로 정해진다(`src/tracker.py` `make_kalman()`).

![칼만 예측](figures/arch_kalman.png)

| 다음 위치를 이렇게 정하면 | 실제 중심점과의 평균 거리 (Meet_WalkSplit, 트랙·프레임 1,495개) |
|---|---|
| 마지막으로 본 위치 그대로 (칼만 없음) | **1.90px** |
| 칼만 예측 | 2.07px |

예: 465프레임에서 직전 중심 (83.8, 205.4), 칼만 예측 (79.9, 205.7), 실제 (83.7, 205.7). 이 영상에서는 칼만 예측이 "그대로 두기"보다 오히려 조금 멀었다. CAVIAR 사람은 프레임당 1~2픽셀밖에 안 움직이고, 덩어리 모양이 바뀔 때마다 중심점이 몇 픽셀씩 튀어 속도 추정이 흔들리는 것으로 보인다(추정). 추적 측정에서도 칼만은 겹침 IDSW 16 → 17로 거의 차이가 없었다.

### 특징점 매칭 한 바퀴

등록 이미지 `box.png`(324×223) → 실제 사진 `box_in_scene.png`(512×384), ORB 기본값.

![특징점 매칭 한 바퀴](figures/arch_feature_steps.png)

| 단계 | 하는 일 | 실제 값 |
|---|---|---|
| 특징점 | 모서리처럼 주변과 밝기가 확 다른 점을 찾는다 | 등록 865개, 장면 1,000개(ORB 상한) |
| 기술자 | 점 주변에서 정해진 256쌍의 픽셀 밝기를 비교해 0/1 256개로 요약 | 점마다 256비트 |
| 1등·2등 후보 | 등록 점마다 장면에서 다른 비트 수(해밍 거리)가 가장 적은 점 2개 | 865쌍 |
| 비율 검사 | 1등이 2등보다 확실히 가까울 때만(1등 < 0.75 × 2등) 인정 | 통과 42쌍. 예: 56 < 0.75 × 76 = 57.0 → 통과, 64 ≥ 0.75 × 67 = 50.2 → 헷갈려서 탈락 |
| RANSAC 호모그래피 | 4쌍을 무작위로 골라 평면 변환(3×3)을 만들고, 5px 안에 맞는 쌍이 가장 많은 변환을 고른다 | inlier 40쌍, outlier 2쌍 |
| 판정 | inlier 15개 이상이고 옮긴 사각형이 볼록하면 TARGET DETECTED | 40 ≥ 15 → 검출, 매칭률 40 / 865 = 4.6% |

### 학습된 모델과 구조가 어떻게 다른가

| | 이 프로젝트 | 딥러닝 기반 추적 (예: 검출기 + DeepSORT) |
|---|---|---|
| 사람 찾기 | 배경 차분: "평소와 밝기가 다른 곳". 사람인지는 모른다 | CNN 검출기: 많은 사진에서 배운 "사람 모양"을 찾는다. 배경이 필요 없다 |
| 누구인지 구분 | 위치(중심점 거리, IoU)만 | 위치 + 박스 안 모습을 숫자 벡터로 바꾼 외형 특징 |
| 물체 다시 찾기 | ORB: 사람이 정한 256쌍 밝기 비교 | 수많은 사진으로 학습한 기술자 |
| 조절 값 | `config.py` 29개를 사람이 실험으로 정함 | 작은 모델도 수백만 개의 가중치를 데이터로 학습 |
| 새 환경 | 사람 크기·fps·조명에 맞춰 값을 다시 고른다 | 비슷한 데이터가 학습에 있었으면 그대로, 없으면 다시 학습 |

## 실제 프레임워크와 비교

직접 구현한 부분을 실제 라이브러리와 **같은 입력**으로 비교했다. 비교용 라이브러리(scipy, filterpy)는 프로젝트 의존성에 넣지 않고 실험할 때만 임시로 설치한다.

```bash
uv run --with scipy --with filterpy python experiments/exp_framework_compare.py
```

출처: [logs/exp_framework_compare.log](logs/exp_framework_compare.log) (scipy 1.18.1, filterpy 2.0.0, OpenCV 5.1.0). 시간은 한 번 실행의 중앙값이고, 컴퓨터 부하에 따라 달라진다.

### 측정 결과

**1. Hungarian: `src/hungarian.py` vs `scipy.optimize.linear_sum_assignment`**

| 행렬 크기 | 총비용 일치 | Greedy가 더 큰 합을 낸 행렬 | 내 구현 | scipy | Greedy |
|---|---|---|---|---|---|
| 3×3 (500개) | 500/500 | 176/500 | 66µs | 1.5µs | 4µs |
| 5×5 (500개) | 500/500 | 339/500 | 149µs | 1.7µs | 7µs |
| 5×8 / 8×5 (각 500개) | 500/500, 500/500 | 236, 234 | 121µs, 107µs | 1.6µs, 1.9µs | 6µs, 6µs |
| 10×10 (300개) | 300/300 | 291/300 | 427µs | 2.1µs | 22µs |
| 50×50 (50개) | 50/50 | 50/50 | 5,486µs | 66µs | 644µs |
| 100×100 (20개) | 20/20 | 20/20 | 14,402µs | 220µs | 1,448µs |
| 200×200 (5개) | 5/5 | 5/5 | 42,940µs | 913µs | 7,565µs |

- 무작위 행렬 2,375개 모두에서 총비용이 scipy와 같았다. 실제 Tracker가 Meet_WalkSplit에서 만든 비용 행렬 559개(막힌 칸 1e6 포함, 최대 7×6)에서는 고른 짝까지 모두 같았다.
- 속도는 scipy가 약 45~200배 빠르다(실행마다 다르다. 이번 실행 44~203배). 같은 수학이지만 scipy는 C++로 짠 최단 증가 경로 방식이고, 내 구현은 행마다 Python 반복문을 돈다. 다만 이 과제의 행렬은 7×6 이하라, 5×5에서 0.15ms, 10×10에서도 0.43ms로 25fps 한 프레임 시간(40ms)의 2% 미만이다.
- 막힌 칸 처리가 다르다. scipy에 무한대(inf)를 주면 짝을 다 채울 수 없을 때 `ValueError: cost matrix is infeasible`로 멈춘다. 그렇다고 막힌 칸을 큰 수(1e6)로 두고 풀면 다른 문제가 생긴다. Hungarian은 1e6을 피하려고 **"막히지 않은 짝의 수"를 먼저 최대로** 만든다. 예를 들어 `[[5, 30], [35, 막힘]]`이면 5px짜리 확실한 짝 하나 대신 30px + 35px 두 짝을 고른다. 처음 버전의 Tracker가 이렇게 동작했다.
- 그래서 지금 Tracker는 행렬에 "짝 없음" 칸을 덧붙여 푼다(`src/tracker.py` `hungarian_gated()`). 트랙·감지마다 "짝을 안 맺으면 임계값의 절반만큼 벌점"을 주면, 임계값보다 싼 짝만 맺고 그 안에서 (임계값 − 비용)의 합이 가장 큰 짝을 고른다. 위 예에서는 5px 짝 하나만 맺는다. ByteTrack이 쓰는 `lap.lapjv(..., extend_cost=True, cost_limit=임계값)`(짝 없음 칸을 cost_limit의 절반으로 채움)와 같은 방식이다. SORT는 다 채운 뒤 임계값을 넘는 짝을 버려서 처음 버전과 같은 문제가 있다. scipy를 쓸 때도 이렇게 덧붙인 행렬을 주면 된다.

**2. 칼만 필터: `cv2.KalmanFilter`(앱이 쓰는 것) vs `filterpy.kalman.KalmanFilter`**

같은 행렬(F, H, Q, R, 초기 P)에 CAVIAR 정답 사람 1의 중심점 404개를 차례로 넣었다. 예측값 차이는 최대 1.93 × 10⁻⁵px로 같은 계산이다(차이는 OpenCV가 32비트, filterpy가 64비트 소수를 써서 생긴 반올림). 한 단계(예측 + 보정) 시간은 cv2 7.8µs, filterpy 29.7µs다(실행마다 조금씩 다르다).

**3. 단일 객체 추적: 내 Tracker vs OpenCV 내장 `cv2.TrackerMIL`**

| | 내 Tracker | `cv2.TrackerMIL` |
|---|---|---|
| 시작할 때 받는 것 | 없음 (배경 차분으로 스스로 찾음) | 첫 프레임의 정답 박스 |
| 따라가는 수 | 화면의 모든 움직이는 물체 | 처음 받은 물체 1개 |
| 단일 객체 이동 10개 장면 평균 | 유지율 **90.3%** (실행마다 같음) | 정답을 잡은 프레임 **80.2%** (5번 실행 평균, 실행별 76.2~83.3%) |
| 속도 (영상 읽기 포함, 화면 출력 제외, 참고용) | 395.1fps ([logs/exp_app_demo.log](logs/exp_app_demo.log), Meet_WalkSplit 전체) | 29fps (10개 장면 × 5번 평균) |

**MIL은 실행할 때마다 결과가 달랐다.** 학습 샘플을 무작위로 뽑기 때문이고, `cv2.setRNGSeed`로도 고정되지 않았다. 처음 한 번 돌렸을 때 86.9%였고 다시 돌리니 77.3%였다. 그래서 장면마다 5번 돌려 평균과 범위를 적었다. 같은 Walk2 구간도 0%에서 56.9%까지 갈렸다. 장면별로는 MIL이 앞선 곳(Meet_WalkSplit 81.0% vs 88.1%, Meet_Split_3rdGuy 58.4% vs 68.1%)과 뒤진 곳(Walk2 100% vs 23.5%)이 섞여 있다. MIL은 박스 안 모습으로 분류기를 계속 고쳐 가며 따라가므로 움직임이 없어도 놓치지 않지만, 박스가 조금씩 배경 쪽으로 미끄러지면 다시 돌아오기 어렵다(일반적인 성질이며, 장면별 원인은 확인하지 않았다). 두 숫자는 계산이 조금 다르다(내 쪽은 "가장 많이 붙은 ID로 잡힌 비율", MIL은 ID가 하나뿐이라 "잡힌 비율"). **속도도 같은 조건의 비교가 아니다.** 내 쪽은 영상 1개 전체를 한 번 돌린 값이고 화면의 모든 사람을 한꺼번에 처리한다. MIL은 10개 짧은 구간의 평균이고 물체 1개당 값이라, 사람이 N명이면 대략 N배 느려진다. 측정한 실행도 서로 달라 컴퓨터 부하가 같지 않다(MIL 속도도 실행마다 17~29fps로 달랐다). "MIL이 훨씬 무겁다"는 방향만 참고한다.

### 계산식·기본값·기능 비교

실제 추적기의 기본값은 각 공식 구현 코드(아래 참고 자료의 저장소, 2026-12-04 확인)에 적힌 값이다. SORT, DeepSORT, ByteTrack은 이 저장소에서 실행해 보지 않았다.

| 항목 | 이 프로젝트 | 실제 라이브러리·추적기 | 같은 점 / 다른 점 |
|---|---|---|---|
| 할당 | NumPy Hungarian(퍼텐셜 방식, O(n²m)) 또는 Greedy. 기본은 Greedy | `scipy.optimize.linear_sum_assignment`(C++), SORT·DeepSORT·ByteTrack은 이것이나 `lap` 같은 할당 라이브러리를 쓴다 | 답은 같다(위 측정). 속도와 inf 처리가 다르다 |
| 비용 | 중심점 거리(기본) 또는 1 − IoU | SORT·ByteTrack: 1 − IoU. DeepSORT: 외형 코사인 거리 + 칼만 마할라노비스 거리로 거르기 | 이 프로젝트는 위치만 쓴다. DeepSORT만 외형을 쓴다 |
| IoU 박스 형식 | (x, y, 폭, 높이) | SORT·ByteTrack·`torchvision.ops.box_iou`: (x1, y1, x2, y2) | 식은 같고 입력 형식만 다르다 |
| 짝 기준 | 거리 40px 이하, IoU 0.05 이상 | SORT: IoU 0.3 이상. DeepSORT: 1 − IoU 0.7 이하(IoU 0.3 이상), 외형 코사인 거리 0.2 이하. ByteTrack: 1 − IoU 0.8 이하(IoU 0.2 이상, match_thresh), 두 번째 연결은 0.5 이하 | 이 프로젝트는 감지 박스가 들쭉날쭉해 IoU 기준을 낮게 잡았다 |
| 칼만 상태 | [x, y, 속도 x, 속도 y] 4개, Q·R 고정 | SORT: [중심 x, y, 넓이, 가로세로비, 각 속도 3개] 7개. DeepSORT·ByteTrack: [x, y, 가로세로비, 높이, 각 속도] 8개, 잡음을 박스 높이에 비례 | 이 프로젝트는 크기 변화를 예측하지 않는다 |
| 사라짐 허용 | 15프레임 | SORT max_age 1, DeepSORT max_age 30, ByteTrack track_buffer 30 | SORT는 검출기가 거의 안 놓쳐서 1이면 된다. 배경 차분은 자주 놓쳐서 5로 줄이면 발급 ID가 289 → 386개로 늘었다 |
| ID 부여 | 3번 이어지면 (min_hits 3) | SORT min_hits 3, DeepSORT n_init 3 | 같다 |
| 낮은 점수 감지 | 개념 없음 (면적 40 미만은 버림) | ByteTrack: 점수 0.5 넘는 감지로 먼저 잇고, 남은 트랙을 점수 0.1~0.5 감지로 한 번 더 잇는다 | 가려져 흐릿해진 사람을 살리는 방법. 배경 차분에는 "점수"가 없다 |
| 감지기 | MOG2 배경 차분 (OpenCV 함수 그대로) + 직접 구현 absdiff | 학습된 CNN 검출기 (SORT 논문은 Faster R-CNN, ByteTrack은 YOLOX) | 가장 큰 차이. 추적 규칙보다 감지 품질이 결과를 좌우한다 |
| 단일 물체 추적 | 해당 없음 | OpenCV `TrackerMIL`(학습 파일 없이 동작), `TrackerNano`·`TrackerVit`·`TrackerDaSiamRPN`(딥러닝 모델 파일 필요) | MIL만 측정했다 |
| 특징점 매칭 | OpenCV ORB·SIFT·BFMatcher·findHomography를 그대로 쓰고, 비율 검사·판정 기준·여러 장 등록만 직접 짬 | 학습된 특징점·매칭기 (예: SuperPoint, LightGlue) | 측정하지 않음 |

## 파라미터 관리

영상에 따라 바꿔야 하는 값과 실험에서 비교한 값은 모두 [`src/config.py`](src/config.py)의 dataclass 한 곳에 있다. 알고리즘 코드에 직접 쓴 숫자도 일부 남아 있는데, 실험에서 바꿔 보지 않았고 영상이 바뀌어도 그대로 두는 내부 값이다: 칼만 필터의 잡음 크기(Q, R, P), 색 히스토그램 칸 수(16×8)와 갱신 비율(0.8/0.2), 배경 차분 전 흐림(5×5), MOG2 그림자 값 구분 기준(200), Hungarian 짝 없음 벌점(임계값의 절반), 침입 경고 재무장 25프레임. 목록과 위치는 `config.py` 맨 위 설명에 적었다. 실행할 때는 `main.py` 옵션이, 실험할 때는 실험 스크립트가 이 값을 덮어쓴다. 이렇게 하면 영상이 바뀌어도 고칠 곳이 한 파일이고, 실험에서 "이 값만 바꾼 결과"를 비교할 수 있다.

| 파라미터 | 기본값 | 영상을 바꾸면 | 근거 |
|---|---|---|---|
| `learning_rate` | 0.005 | 조명이 자주 바뀌면 올리고, 사람이 오래 서 있으면 내린다 | [학습률 실험](report.md#3-배경-모델링의-한계) |
| `min_area` | 40 | 화면 속 사람 넓이에 맞춘다. 해상도·카메라 높이에 비례 | 10/40/120/300 비교 |
| `open_kernel` / `close_kernel` | 3 / 7 | 사람이 크게 보이면 키운다 | 커널 6가지 비교 |
| `detect_shadows` | False | 그림자가 진하고 옷이 밝은 곳이면 켠다 | 켬 75.1% vs 끔 84.4% |
| `max_distance` | 40px | 한 프레임 이동 거리의 몇 배. fps가 낮거나 사람이 크면 키운다 | 20/40/80 비교 |
| `max_disappeared` | 15프레임 | fps에 비례 (25fps에서 0.6초) | 5/15/50 비교. 이 데이터에서는 50이 더 좋았다(IDSW 22 vs 26). 15는 새 사람에게 옛 ID가 붙는 위험을 걱정한 보수적 선택이고, 그 위험은 측정하지 않았다 |
| `min_hits` | 3 | 잡음이 많으면 키운다 | |
| `min_inliers`, `ratio` | 15, 0.75 | 물체가 작게 보이면 inlier 기준을 낮춘다 | 특징점 실험 |

**새 영상이나 새 환경에서 고칠 곳**: (1) `--source` 경로, (2) 사람 크기에 맞춰 `min_area`와 커널, (3) 프레임당 이동 거리에 맞춰 `max_distance`, (4) fps에 맞춰 `max_disappeared`, (5) 조명 환경에 맞춰 `learning_rate`(필요하면 `relearn_ratio`). 카메라가 움직이면 배경 차분 자체가 맞지 않는다. 측정까지 하려면 `experiments/exp_tracking.py`의 `VIDEO_ORDER`와 정답 파일 읽기(`src/groundtruth.py`)를 새 데이터에 맞춘다.

## 요구 사항별 위치

과제 명세의 기능 요구 사항마다 구현한 코드와 확인할 결과를 모았다.

| 요구 사항 | 코드 | 결과 |
|---|---|---|
| 영상 입력 (웹캠, 비디오 파일) | `src/main.py` `open_source()`, `run()` | [figures/app_intrusion.png](figures/app_intrusion.png) |
| FPS 계산·표시 | `src/main.py` `run()`, `src/overlay.py` `draw()` | [logs/exp_app_demo.log](logs/exp_app_demo.log) |
| 키보드 `q`·`s`·`p` | `src/main.py` `handle_key()` | [logs/exp_app_demo.log](logs/exp_app_demo.log), [logs/test_core.log](logs/test_core.log) |
| 배경 차분 (MOG2, absdiff), 학습률 비교 | `src/motion.py` `BackgroundModel` | [report.md 3절](report.md#3-배경-모델링의-한계), [figures/background_lr_masks.png](figures/background_lr_masks.png) |
| 모폴로지 열림·닫힘 | `src/motion.py` `clean_mask()` | [report.md 3절](report.md#모폴로지-커널과-기타-설정), [figures/background_morphology.png](figures/background_morphology.png) |
| 윤곽선, 면적 필터, 박스, 중심점 | `src/motion.py` `detect_objects()` | [logs/exp_background.log](logs/exp_background.log) |
| Tracker 분리, 거리 행렬, 매칭, ID 삭제·부여, 궤적 | `src/tracker.py` `distance_matrix()`, `cost_matrix()`, `assign()`, `update()`, `Track.trail` | [핵심 동작 설명](#핵심-동작-설명), [figures/tracking_examples.png](figures/tracking_examples.png) |
| 모듈 구조와 파라미터 관리 | `src/pipeline.py`, `src/config.py` | [모듈 구조](#모듈-구조), [파라미터 관리](#파라미터-관리) |
| 특징점 매칭, TARGET DETECTED | `src/feature_match.py` `TargetMatcher` | [figures/app_snapshot_2.png](figures/app_snapshot_2.png), [logs/exp_app_demo.log](logs/exp_app_demo.log) |
| 정량 측정 (ID Switch, 추적 실패, 조건별 실패율) | `src/evaluate.py`, `src/events.py`, `experiments/exp_tracking.py` | [report.md 0절](report.md#0-실험-조건-영상명-조건-라벨-측정-방법), [1절](report.md#1-추적-성능-측정-결과), [results/tracking_records.csv](results/tracking_records.csv) |
| 특징점 매칭 성능 측정 | `experiments/exp_feature_matching.py` | [report.md 2절](report.md#2-특징점-매칭-성능-측정) |
| 분석 보고서 ③~⑥ | | [report.md 3~6절](report.md#3-배경-모델링의-한계), [7절 CCTV](report.md#7-cctv-보안-환경에-배치한다면), [8절 결론](report.md#8-결론), [STUDY.md 10단계](STUDY.md#10단계-왜-딥러닝이-필요한가) |

## 할 일

명세의 기능 요구 사항이다.

### 1. 영상 입출력 및 제어

- [x] `cv2.VideoCapture`로 웹캠 또는 비디오 파일을 읽는다. (`open_source()`)
- [x] 현재 FPS를 계산하여 화면에 표시한다.
- [x] 키보드 이벤트: `q` 종료, `s` 현재 프레임 저장, `p` 일시정지

### 2. 배경 차분

- [x] `createBackgroundSubtractorMOG2` 사용, `absdiff` 직접 구현도 함께
- [x] 모폴로지 열림·닫힘으로 잡음 제거와 덩어리 만들기
- [x] 학습률 5가지로 효과 관찰

### 3. 객체 감지

- [x] 윤곽선 추출, 면적 필터, 바운딩 박스와 중심점

### 4. 객체 추적 (Tracker)

- [x] `tracker.py`로 분리, 거리 행렬, 최근접 매칭, 오래 안 보이면 ID 삭제, 새 객체에 새 ID, 궤적 저장·표시

### 5. 특징점 매칭

- [x] 등록 이미지 1장 로드, ORB/SIFT, 매 프레임 매칭, "TARGET DETECTED" 표시

### 6. 정량적 성능 측정

- [x] ID Switch 횟수, 추적 실패 횟수, 조건별 실패율
- [x] 조건별 표의 테스트 횟수만큼 장면 관찰 (단일 10, 겹침 10, 정지 5, 조명 5)
- [x] 기록 템플릿 "영상명 - 조건 - 프레임 범위 - ID Switch 수 - 실패 수 - 관찰 메모" ([CSV](results/tracking_records.csv))

### 7. 분석 보고서

- [x] ① 추적 성능 ② 특징점 매칭 ③ 배경 모델링 ④ 거리 기반 추적 ⑤ Hand-crafted Feature ⑥ 딥러닝이 필요한 이유 ([report.md](report.md))
- [x] 영상명, 조건 라벨, 측정 방법 기입 ([report.md 0절](report.md#0-실험-조건-영상명-조건-라벨-측정-방법))

## 보너스 과제

| 보너스 | 구현 | 결과 (같은 30개 장면) |
|---|---|---|
| 1. Hungarian (NumPy만) | [`src/hungarian.py`](src/hungarian.py). 무작위 행렬 2000개에서 전수 탐색과 일치 (Greedy는 그중 352개에서 더 큰 합) | 겹침 IDSW Greedy 16 → Hungarian 17, 유지율 57.7% → 54.8%. 최적 할당이 추적을 낫게 하지 않았다. (처음 버전은 막힌 칸 1e6 처리 때문에 18이었다. 고친 내용은 report.md 4절) |
| 2. 침입 감지 구역 | [`src/zone.py`](src/zone.py). 마우스로 지정, 중심점 진입 시 화면 경고·콘솔 출력·CSV 로그 | Meet_WalkSplit에서 1건 기록 ([로그](logs/intrusion_demo.csv), [화면](figures/app_intrusion.png)). 처음에는 같은 ID 4가 143, 189, 196프레임에 3번 기록됐다. 뒤의 두 번은 중심점이 구역 경계(x=150) 바로 옆(x=151.7, 150.4)에 있을 때라, 경계에서 흔들리거나 감지가 잠깐 끊겨 나갔다 들어온 것으로 처리된 것이다. 그래서 25프레임(1초) 넘게 밖에 있어야 다시 경고하도록 고쳤다 |
| 3. IoU 매칭 | `--metric iou` | 겹침 IDSW 16 → 20, 겹침 유지율 57.7% → 53.9%. 전체 유지율은 66.7% → 67.7%로 비슷 |
| 4. 칼만 필터 | `--kalman` (`cv2.KalmanFilter`, 등속도 모델, 예측 위치로 매칭) | 겹침 IDSW 16 → 17, 전체 IDSW 26 → 24 (겹침 외 장면에서 10 → 7) |

자세한 비교와 해석은 [report.md 4절](report.md#규칙을-추가해서-해결하려-한-시도와-결과).

## 데이터셋

| 데이터 | 출처 | 라이선스 | 받는 방법 |
|---|---|---|---|
| CAVIAR Test Case Scenarios, INRIA 세트 19개 영상(MPEG, 384×288, 25fps)과 정답 XML | [에든버러 대학교](https://homepages.inf.ed.ac.uk/rbf/CAVIARDATA1/). "EC Funded CAVIAR project/IST 2001 37540" | CC BY-SA (데이터셋 페이지 표기) | `uv run python scripts/download_data.py` |
| `box.png`, `box_in_scene.png` | [OpenCV samples/data](https://github.com/opencv/opencv/tree/4.x/samples/data) | Apache 2.0 (OpenCV 저장소) | `scripts/run_all.sh`가 받음 |
| TARGET DETECTED 시연 영상 | 위 두 데이터로 합성 | 위 조건을 따름 | `uv run python scripts/make_target_video.py` |

- 영상과 이미지는 `data/`에 받고 `.gitignore`로 제외했다. 결과 영상과 스냅샷 원본은 `outputs/`(제외)에 생긴다.
- `figures/`의 영상 프레임 그림은 CAVIAR 영상에 박스를 그린 2차 저작물이라 CC BY-SA 조건(출처 표시, 같은 조건)을 따른다.
- 구현 전에 한 데이터셋 후보 조사(MOT, PETS, CDnet 등)는 [docs/dataset_survey.md](docs/dataset_survey.md)로 옮겼다.

## 명세에서 확인할 점

| 명세 내용 | 확인할 점 | 이 저장소의 해석 |
|---|---|---|
| 최종 결과물 3: "Target Found" / 기능 요구 5·결과 예시: "TARGET DETECTED" | 표시 문구가 두 가지다 | 기능 요구 사항의 "TARGET DETECTED"를 표시했다 |
| 보고서 절 제목 "보고서 요구 사항(확인 필요)" | 최종본인지 분명하지 않다 | 적힌 6개 항목을 모두 작성했다 |
| 테스트 영상 가이드: 필수는 "두 객체 겹침" 1개, "조명 급변"·"정지/재등장"은 권장 | 보고서 표는 정지 5회, 조명 5회 측정을 요구한다 | 정지는 CAVIAR 정답의 inactive 구간 5개로, 조명은 CAVIAR 장면에 밝기 변화를 합성해 5개로 측정했다. **조명 변화는 실제 촬영이 아니다** |
| 측정 프로토콜 "각 조건별 20~30초 영상에서" | CAVIAR 영상 길이는 17~76초다 | 필수 겹침 대표 영상은 24.9초(Meet_WalkSplit)다. 테스트 횟수를 채우려고 다른 영상의 장면도 썼고, 장면마다 프레임 범위를 적었다 |
| 정량 측정 "수동으로 측정" | 사람이 세면 장면마다 기준이 흔들릴 수 있다 | CAVIAR의 손 표시 정답과 비교해 명세 정의를 코드로 셌다(`src/evaluate.py`). 대표 장면 하나를 프레임별로 눈으로 보고 코드가 센 값과 같음을 확인했다 |
| ID Switch "겹침 이후 5프레임 이상 다른 ID" | 겹침이 아닌 조건(단일, 정지, 조명)에서는 어떻게 셀지 없다 | 모든 조건에 같은 규칙을 썼다: 5프레임 이상 이어진 ID가 다른 ID로 바뀐 횟수. 놓친 뒤 새 ID로 잡힌 것도 포함 |
| 조건별 "실패율" | 계산식이 없다 | ID Switch나 추적 실패가 1번이라도 난 테스트 수 / 테스트 수. 프레임 단위 미검출 비율도 함께 적었다 |
| 특징점 표의 "매칭률" | 계산식, 기준 이미지, 성공 기준이 없다 | 매칭률 = RANSAC inlier 수 / 등록 이미지 특징점 수. 성공 = inlier 15개 이상 + 사각형 정상 |
| "30도 회전", "60도 회전" | 화면 안 회전인지 물체를 옆으로 돌린 것인지 없다 | 둘 다 측정했다(평면 / 3D). 60도에서 결과가 100% vs 0%로 크게 다르다 |
| 회전·가림 장면 | 직접 촬영할 카메라가 없었다 | `box.png`를 수학적으로 변형해 합성했다. 실제 사진(`box_in_scene.png`) 1장도 함께 측정했다. 반사, 원근 흐림, 손 그림자 같은 실제 효과는 없다 |
| 보너스 3 "추적 유지율" | 정의가 없다 | 가려지지 않은 프레임 중 대표 ID(가장 많이 붙은 ID)로 잡힌 비율 |
| 결과물 파일 이름·보고서 형식 | `tracker.py` 외에는 정하지 않았다 | 앱 `src/main.py`, 보고서 Markdown `report.md` |

## 참고 자료

- 과제 명세: [docs/A3-2.pdf](docs/A3-2.pdf)
- CAVIAR 데이터셋: [Test Case Scenarios 페이지](https://homepages.inf.ed.ac.uk/rbf/CAVIARDATA1/)
- Z. Zivkovic, "Improved adaptive Gaussian mixture model for background subtraction" (ICPR 2004) — OpenCV MOG2
- E. Rublee 외, "ORB: An efficient alternative to SIFT or SURF" (ICCV 2011)
- D. Lowe, "Distinctive Image Features from Scale-Invariant Keypoints" (IJCV 2004) — SIFT, 비율 검사
- H. Kuhn, "The Hungarian Method for the Assignment Problem" (1955)
- N. Wojke 외, "Simple Online and Realtime Tracking with a Deep Association Metric" (DeepSORT, 2017) — 공식 구현 [nwojke/deep_sort](https://github.com/nwojke/deep_sort)
- A. Bewley 외, "Simple Online and Realtime Tracking" (SORT, 2016) — 공식 구현 [abewley/sort](https://github.com/abewley/sort)
- Y. Zhang 외, "ByteTrack: Multi-Object Tracking by Associating Every Detection Box" (ECCV 2022) — 공식 구현 [ifzhang/ByteTrack](https://github.com/ifzhang/ByteTrack)
- [scipy.optimize.linear_sum_assignment](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html), [filterpy](https://filterpy.readthedocs.io/)
