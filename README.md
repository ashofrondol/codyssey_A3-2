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
- [관련 논문](#관련-논문)
- [다중 객체 추적 계보: 이 과제의 방법은 어디쯤인가](#다중-객체-추적-계보-이-과제의-방법은-어디쯤인가)
- [특징점 매칭 계보: 이 과제의 방법은 어디쯤인가](#특징점-매칭-계보-이-과제의-방법은-어디쯤인가)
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
| 계보 그림 (데이터 안 씀) | `uv run python experiments/exp_lineage.py` | [logs/exp_lineage.log](logs/exp_lineage.log), `figures/mot_lineage.png`, `figures/feature_lineage.png` |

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
│                           # exp_architecture(동작 원리 그림), exp_framework_compare(라이브러리 비교),
│                           # exp_lineage(계보 그림)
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

## 관련 논문

이 저장소가 실제로 쓰는 방법의 원 논문이다. 원문 PDF(또는 공개 페이지)를 내려받아 텍스트를 뽑은 뒤, 아래 인용문이 원문에 있는지 하나씩 확인했다. 줄바꿈 하이픈과 띄어쓰기만 정리했고, 텍스트 추출에서 빠진 빼기 기호(−)는 원문 식대로 채웠다. 쪽수는 확인한 사본의 쪽이다(학술지 쪽 번호가 인쇄된 사본은 그 번호). 원문을 구하지 못한 논문은 인용 없이 서지 정보와 요약만 적었다. 개념을 처음부터 숫자로 설명한 내용은 [STUDY.md](STUDY.md)에 있다.

| 방법 | 코드 위치 | 원 논문 | 원문 확인 |
|---|---|---|---|
| 혼합 가우시안 배경 모델 (MOG2의 바탕) | `src/motion.py` `BackgroundModel` | Stauffer & Grimson 1999 | 확인 |
| MOG2 배경 차분 | `cv2.createBackgroundSubtractorMOG2` (`src/motion.py`) | Zivkovic 2004, Zivkovic & van der Heijden 2006 | 확인 |
| 윤곽선 따라가기 | `cv2.findContours(..., RETR_EXTERNAL, ...)` (`src/motion.py` `detect_objects()`) | Suzuki & Abe 1985 | 못 함 |
| Hungarian 할당 (보너스 1) | `src/hungarian.py`, `--matcher hungarian` | Kuhn 1955 | 확인 |
| 칼만 필터 (보너스 4) | `cv2.KalmanFilter` (`src/tracker.py` `make_kalman()`), `--kalman` | Kalman 1960 | 확인 (옮겨 친 사본) |
| 예측 + IoU + Hungarian 추적 구성 | `--kalman`, `--metric iou`, `--matcher hungarian` (각각 옵션), `TrackerConfig.min_hits` | Bewley 외 2016 (SORT) | 확인 |
| SIFT, 비율 검사 | `cv2.SIFT_create`, `FeatureConfig.ratio` (`src/feature_match.py`) | Lowe 2004 | 확인 |
| ORB, 해밍 거리 | `cv2.ORB_create`, `cv2.NORM_HAMMING` (`src/feature_match.py`) | Rublee 외 2011 | 확인 |
| ORB 안의 부품: 점 찾기, 점 순위, 기술자 | `cv2.ORB_create` 기본값 (FAST 점 → Harris 점수로 순위(`ORB_HARRIS_SCORE`) → 방향을 맞춘 BRIEF) | Rosten & Drummond 2006 (FAST), Harris & Stephens 1988, Calonder 외 2010 (BRIEF) | 확인 |
| RANSAC 호모그래피 | `cv2.findHomography(..., cv2.RANSAC, 5.0)` (`src/feature_match.py`) | Fischler & Bolles 1981 | 확인 |
| ID Switch 세기 | `src/evaluate.py` `count_id_switches()` | Bernardin & Stiefelhagen 2008 (CLEAR MOT) | 확인 |
| 단일 물체 추적 (비교용) | `cv2.TrackerMIL_create` (`experiments/exp_framework_compare.py`) | Babenko 외 2009 (MIL) | 확인 |
| 데이터셋 | `scripts/download_data.py`, `src/evaluate.py`(정답 XML) | CAVIAR Test Case Scenarios 페이지 | 페이지 확인 |

#### 원 논문에서: Stauffer & Grimson (1999), 혼합 가우시안 배경 모델

**C. Stauffer, W. E. L. Grimson, "Adaptive background mixture models for real-time tracking," Proc. IEEE CVPR, vol. 2, pp. 246–252, 1999.** (확인한 사본: [뉴욕 주립대 버펄로 강의 자료](https://www.cse.buffalo.edu/courses/cse725/peter/Stauffer_1999.pdf), 7쪽짜리 PDF)

> "If only lighting changed over time, a single, adaptive Gaussian per pixel would be sufficient. In practice, multiple surfaces often appear in the view frustum of a particular pixel and the lighting conditions change." (2쪽, 2절)

→ 한 픽셀에 "바닥", "지나가는 사람 옷", "햇빛 든 바닥"처럼 여러 모습이 번갈아 나오므로 종 모양(가우시안) 하나로는 모자라고 여러 개를 섞어야 한다는 것이 출발점이다. 직접 구현한 absdiff는 배경을 숫자 하나로 기억하는 방식이라, 조명 변화 실험에서 MOG2가 21프레임 만에 회복할 때 absdiff는 326프레임이 걸렸다([STUDY 2단계](STUDY.md#2단계-학습률--배경이-얼마나-빨리-바뀌나)).

> "A match is defined as a pixel value within 2.5 standard deviations of a distribution" (4쪽, 2.1절)

→ "이 분포와 같은 것으로 볼 범위"를 표준편차의 배수로 정한다. 이 저장소의 MOG2 설정 `var_threshold=16`은 거리의 **제곱** 기준이라 √16 = 4, 즉 4 표준편차 안이면 배경으로 본다. 원 논문의 2.5보다 너그럽다.

> "The tracking system has the most difficulty with scenes containing high occurrences of objects that visually overlap." (6쪽, 4절)

> "it was much more desirable to track an object and its shadow and avoid cropping or missing dark objects than it was to attempt to remove shadows." (6쪽, 4절)

→ 25년 전 원 논문도 겹침을 가장 어려운 경우로 꼽았다. 이 저장소에서 겹침 실패율이 90%로 가장 높았던 것과 같다. 그림자를 지우려다 어두운 물체까지 깎는 문제도 같다. 이 저장소는 MOG2의 그림자 판정을 켰을 때 어두운 옷이 지워져 걷는 사람 재현율이 84.4% → 75.1%로 떨어져서 끄고 썼다([logs/exp_background.log](logs/exp_background.log)).

> "the tracker was relatively robust to all but relatively fast lighting changes" (6쪽, 4절)

→ 느린 변화는 학습률로 따라가지만 갑작스러운 변화에는 약하다. 밝기를 갑자기 절반으로 바꾸면 화면 99.5%가 전경이 되었다([report.md 3절](report.md#3-배경-모델링의-한계)).

#### 원 논문에서: Zivkovic (2004), Zivkovic & van der Heijden (2006), MOG2

**Z. Zivkovic, "Improved adaptive Gaussian mixture model for background subtraction," Proc. ICPR, vol. 2, pp. 28–31, 2004.** (확인한 사본: 저자 홈페이지에 있던 PDF의 [인터넷 아카이브 사본](https://web.archive.org/web/2014/http://www.zoranz.net/Publications/zivkovic2004ICPR.pdf), 4쪽)

**Z. Zivkovic, F. van der Heijden, "Efficient adaptive density estimation per image pixel for the task of background subtraction," Pattern Recognition Letters, vol. 27, no. 7, pp. 773–780, 2006.** (확인한 사본: 저자 홈페이지에 있던 게재 전 원고의 [인터넷 아카이브 사본](https://web.archive.org/web/2014/http://www.zoranz.net/Publications/zivkovicPRL2006.pdf))

OpenCV 소스의 `BackgroundSubtractorMOG2` 설명은 이 두 논문을 구현했다고 적는다(`modules/video/include/opencv2/video/background_segm.hpp`, 4.x 브랜치).

> "Not only the parameters but also the number of components of the mixture is constantly adapted for each pixel." (2004, 1쪽, 1절)

→ Stauffer & Grimson은 픽셀마다 가우시안 수를 고정했지만(예: 4개), MOG2는 픽셀마다 필요한 만큼만 쓴다. 늘 같은 바닥은 1개, 깜빡이는 모니터나 흔들리는 나무는 여러 개. 2006년 논문의 결론도 같은 내용이다: "The new GMM algorithm can automatically select the needed number of components per pixel." (2006, 6절)

> "We define that a sample is 'close' to a component if the Mahalanobis distance from the component is for example less than three standard deviations." (2004, 2쪽, 3절)

→ 원 논문의 예는 3 표준편차, OpenCV 기본값과 이 저장소의 `var_threshold=16`은 4 표준편차다. 값을 키우면 배경으로 보는 범위가 넓어져 잡음은 줄지만, 바닥과 밝기가 비슷한 옷은 놓친다.

> "the object should be static for approximately log(1 − cf)/log(1 − α) frames. For example for cf = 0.1 and α = 0.001 we get 105 frames." (2004, 2쪽, 3절)

→ 멈춘 물체가 배경으로 바뀌는 데 걸리는 프레임 수다. [STUDY 2단계](STUDY.md#2단계-학습률--배경이-얼마나-빨리-바뀌나)의 "α = 0.001 → 105프레임, α = 0.005 → 21프레임" 계산이 바로 이 식이다(cf = 0.1은 OpenCV의 배경 비율 0.9와 같은 뜻). 실제로 밝기를 바꾼 뒤 회복에 α = 0.001은 113프레임, α = 0.005는 21프레임이 걸려 식과 거의 같았다([logs/exp_background.log](logs/exp_background.log)). 서 있는 사람도 같은 식으로 배경에 먹힌다. α = 0.005면 약 21프레임(0.84초)이라, 1초 넘게 멈춘 사람이 조금씩 사라지는 이유다.

#### 원 논문에서: Kuhn (1955), Hungarian 방법

**H. W. Kuhn, "The Hungarian method for the assignment problem," Naval Research Logistics Quarterly, vol. 2, no. 1–2, pp. 83–97, 1955.** (확인한 사본: [미시간 대학교 강의 자료](https://web.eecs.umich.edu/~pettie/matching/Kuhn-hungarian-assignment.pdf), 스캔본)

> "the "assignment problem" is the quest for an assignment of persons to jobs so that the sum of the n scores so obtained is as large as possible." (p.83, 초록)

→ 원래 문제는 "사람 n명을 일 n개에 하나씩 맡겨 점수 합을 가장 크게"다. 이 저장소에서는 사람 = 트랙, 일 = 감지, 점수 = (임계값 − 거리)로 바꿔, 임계값 안에서 점수 합이 가장 큰 짝을 고른다(`src/tracker.py` `hungarian_gated()`). 합을 최대로 하는 것과 거리 합을 최소로 하는 것은 같은 문제다.

> "Since it is impossible to improve this assignment by placing an unassigned individual in an unassigned job for which he qualifies, this assignment is said to be complete." (p.84, 2절)

→ "더 이상 빈 사람을 빈 일에 넣을 수 없다"는 것과 "가장 좋은 짝"은 다르다. 원 논문은 이런 완성된 배정에서 출발해 사람을 다른 일로 옮기는(transfer) 방법으로 더 나은 배정을 찾는다. Greedy가 바로 "완성"에서 멈추는 방법이다. 무작위 5×5 행렬 500개 중 339개에서 Greedy의 합이 최적보다 컸다([실제 프레임워크와 비교](#실제-프레임워크와-비교)). 하지만 실제 추적에서는 Hungarian이 Greedy보다 낫지 않았다(겹침 IDSW 16 → 17). 겹칠 때는 감지가 1개뿐이라 고를 것이 없기 때문이다.

#### 원 논문에서: Kalman (1960), 칼만 필터

**R. E. Kalman, "A New Approach to Linear Filtering and Prediction Problems," Transactions of the ASME, Journal of Basic Engineering, vol. 82, series D, pp. 35–45, 1960.** (확인한 사본: [예일 대학교에 올라온 PDF](https://www.cs.yale.edu/homes/yry/readings/general/Kalman1960.pdf). 원문을 다시 타자해 만든 사본이라 쪽 배치가 원문과 다르다)

> "We shall emphasize the concepts of state and state transition; in other words, linear systems will be specified by systems of first-order difference (or differential) equations." (서론)

→ "상태"와 "상태가 다음 순간 어떻게 바뀌나"로 문제를 적는다. 이 저장소의 상태는 [x, y, 속도 x, 속도 y]이고 상태 전이는 "다음 위치 = 지금 위치 + 속도"(`make_kalman()`의 `transitionMatrix`)다.

> "It is seen that all statistical calculations and results are based on first and second order averages; no other statistical data are needed." (서론)

→ 필요한 것은 평균과 분산(퍼짐)뿐이다. 그래서 코드도 "움직임이 얼마나 불규칙한가(Q)"와 "감지 중심점이 얼마나 흔들리나(R = 4, 즉 ±2px)" 두 분산만 정한다. 이 설정에서 위치 보정 비율 K는 첫 보정 때 0.90에서 약 20프레임 뒤 0.38로 내려간다([STUDY 7단계](STUDY.md#7단계-iou와-칼만-필터)에서 계산).

#### 원 논문에서: Bewley 외 (2016), SORT

**A. Bewley, Z. Ge, L. Ott, F. Ramos, B. Upcroft, "Simple Online and Realtime Tracking," Proc. IEEE ICIP, 2016.** (확인한 사본: [arXiv:1602.00763](https://arxiv.org/abs/1602.00763) v2, 5쪽)

> "only the bounding box position and size are used for both motion estimation and data association." (1쪽, 1절)

→ SORT도 이 저장소처럼 외형 없이 위치와 크기만 쓴다. 차이는 감지기다. SORT는 학습된 검출기(Faster R-CNN)를 쓰고, 논문 초록은 검출기를 바꾸는 것만으로 추적 성능이 최대 18.9% 좋아졌다고 적는다.

> "The assignment cost matrix is then computed as the intersection-over-union (IOU) distance between each detection and all predicted bounding boxes from the existing targets. The assignment is solved optimally using the Hungarian algorithm." (3쪽, 3.3절)

→ 칼만 예측 박스 + IoU 비용 + Hungarian. 이 저장소의 보너스 1(Hungarian), 3(IoU), 4(칼만)가 SORT의 세 부품이다. 배경 차분 감지 위에서는 IoU + Hungarian(겹침 IDSW 20), 칼만 + Hungarian(17) 모두 기본 거리 + Greedy(16)보다 낫지 않았다. 셋을 한꺼번에 켠 조합은 재지 않았다([report.md 4절](report.md#규칙을-추가해서-해결하려-한-시도와-결과)).

> "the new tracker then undergoes a probationary period where the target needs to be associated with detections to accumulate enough evidence in order to prevent tracking of false positives." (3쪽, 3.4절)

→ 이 저장소의 `min_hits = 3`(3번 이어져야 ID를 줌)과 같은 생각이다.

> "the constant velocity model is a poor predictor of the true dynamics" (3쪽, 3.4절)

→ SORT 저자도 등속도 예측을 믿지 않아 놓친 트랙을 1프레임 만에 지웠다(T_Lost = 1). 이 저장소에서도 칼만 예측(평균 2.07px)이 "마지막 위치 그대로"(1.90px)보다 실제 위치에서 조금 멀었다([칼만 필터: 다음 위치 예측](#칼만-필터-다음-위치-예측---kalman)).

#### 원 논문에서: Lowe (2004), SIFT와 비율 검사

**D. G. Lowe, "Distinctive Image Features from Scale-Invariant Keypoints," International Journal of Computer Vision, vol. 60, no. 2, pp. 91–110, 2004.** (확인한 사본: [저자 홈페이지 PDF](https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf), 28쪽짜리 원고)

> "By assigning a consistent orientation to each keypoint based on local image properties, the keypoint descriptor can be represented relative to this orientation and therefore achieve invariance to image rotation." (13쪽, 5절)

→ 점마다 "주된 방향"을 재고 그 방향을 기준으로 무늬를 읽으므로, 사진을 화면 안에서 돌려도 같은 기술자가 나온다. 평면 회전 0~180도를 모두 찾은 이유다.

> "we reject all matches in which the distance ratio is greater than 0.8, which eliminates 90% of the false matches while discarding less than 5% of the correct matches." (20쪽, 7.1절)

→ 비율 검사의 출처다. 원 논문은 0.8, 이 저장소는 조금 더 엄격한 0.75를 쓴다. 0.85로 느슨하게 하면 3D 60도에서 ORB가 0% → 80% 찾았지만 엉터리 짝도 함께 늘 수 있다([report.md 5절](report.md#5-hand-crafted-feature의-한계)).

> "textured planar surfaces can be identified reliably over a rotation in depth of up to 50 degrees in any direction" (25쪽, 8절)

→ 원 논문이 밝힌 한계가 이 저장소의 측정과 그대로 맞았다. 3D 회전에서 SIFT는 50도까지 찾고(inlier 97개) 60도에서 실패했다(12개, 0%). ORB도 50도 36개 → 60도 6개였다([logs/exp_feature_matching.log](logs/exp_feature_matching.log)). 같은 절에서 Lowe는 3D 물체는 여러 방향에서 본 특징을 합쳐 인식하는 것이 낫다고 적었는데, 이 저장소의 "여러 각도 등록"이 SIFT를 70도까지 찾게 한 것과 같은 방향이다.

#### 원 논문에서: Rublee 외 (2011), ORB

**E. Rublee, V. Rabaud, K. Konolige, G. Bradski, "ORB: an efficient alternative to SIFT or SURF," Proc. IEEE ICCV, pp. 2564–2571, 2011.** (확인한 사본: Willow Garage 홈페이지에 있던 저자 사본의 [인터넷 아카이브 사본](https://web.archive.org/web/2015/http://www.willowgarage.com/sites/default/files/orb_final.pdf), 8쪽)

> "we propose a very fast binary descriptor based on BRIEF, called ORB, which is rotation invariant and resistant to noise." (1쪽, 초록)

→ ORB 기술자는 0/1 비트 묶음이라 "다른 비트 수"(해밍 거리)로 비교한다. 코드가 ORB에는 `cv2.NORM_HAMMING`, SIFT에는 `cv2.NORM_L2`를 쓰는 이유다([STUDY 9단계](STUDY.md#9단계-특징점-매칭--orb와-sift)).

> "Our approach uses a simple but effective measure of corner orientation, the intensity centroid" (2쪽, 3.2절)

→ 점 주변 밝기의 무게중심 방향을 그 점의 방향으로 삼는다. 계산식이 m10 / m00, m01 / m00으로, 이 저장소가 덩어리 중심점을 구할 때 쓰는 모멘트([STUDY 4단계](STUDY.md#4단계-윤곽선-면적-바운딩-박스-중심점))와 같다. 차이는 픽셀마다 1 대신 밝기를 곱한다는 것뿐이다.

> "Matching performance of BRIEF falls off sharply for in-plane rotation of more than a few degrees" (3쪽, 4절)

→ 방향을 재지 않은 BRIEF는 몇 도만 돌아도 무너진다. ORB는 방향을 맞춘 뒤 256쌍의 밝기 비교(논문에서 n = 256)를 하므로 평면 회전에 강하다. 하지만 3D로 기울어 무늬가 찌그러지는 것은 보정하지 못한다.

#### 원 논문에서: ORB의 부품, Harris & Stephens (1988), Rosten & Drummond (2006), Calonder 외 (2010)

`cv2.ORB_create(nfeatures=1000)`는 세 부품을 이어 붙인 것이다. ① FAST로 점 후보를 넉넉히 뽑고, ② Harris 점수로 순위를 매겨 1000개를 남기고(설치한 OpenCV 5.1.0에서 `cv2.ORB_create().getScoreType()`이 `ORB_HARRIS_SCORE`), ③ 점마다 방향을 잰 뒤 BRIEF 기술자를 만든다. ORB 논문은 이 순서를 이렇게 적는다.

> "FAST does not produce a measure of cornerness, and we have found that it has large responses along edges. We employ a Harris corner measure [11] to order the FAST keypoints." (Rublee 외, 2쪽, 3.1절. 사본은 위 ORB 항목과 같음)

**C. Harris, M. Stephens, "A Combined Corner and Edge Detector," Proc. Alvey Vision Conference, 1988, [doi:10.5244/C.2.23](https://dx.doi.org/10.5244/C.2.23).** (확인한 사본: [영국 머신비전 협회 아카이브](https://bmva-archive.org.uk/bmvc/1988/avc-88-023.pdf), 6쪽)

> "A corner can thus be detected by finding when the minimum change produced by any of the shifts is large." (3쪽, "MORAVEC REVISITED")

→ 작은 창을 위·아래·옆으로 조금씩 밀어 본다. 평평한 바닥은 어느 쪽으로 밀어도 밝기가 거의 안 바뀌고, 선(엣지) 위에서는 선을 따라 밀면 안 바뀐다. **어느 쪽으로 밀어도 크게 바뀌는 곳**이 모서리다. 이런 점은 다른 사진에서도 같은 자리를 다시 찾기 쉬워서 특징점으로 쓴다. 이 생각은 Moravec(1980, CMU 기술 보고서. 원문은 읽지 않았고 Harris 논문의 참고 문헌 6번으로만 확인)에서 출발했다고 논문이 밝힌다.

**E. Rosten, T. Drummond, "Machine learning for high-speed corner detection," Proc. ECCV, 2006.** (확인한 사본: [저자 홈페이지 PDF](https://www.edwardrosten.com/work/rosten_2006_machine.pdf), 14쪽. 학회 이름과 연도는 ORB 논문의 참고 문헌 23번에서 확인)

> "The segment test criterion operates by considering a circle of sixteen pixels around the corner candidate p." (4쪽, 2.1절)

> "machine learning can be used to derive a feature detector which can fully process live PAL video using less than 7% of the available processing time." (1쪽, 초록)

→ 점 p를 둘러싼 원 위의 16픽셀 중 이어진 여러 개가 모두 p보다 확 밝거나 확 어두우면 모서리로 본다. 덧셈·뺄셈 비교뿐이라 빠르다. 같은 초록은 Harris가 PAL 영상을 실시간으로 처리하려면 처리 시간의 120%가 든다고 적었다. CAVIAR도 PAL 규격의 절반 크기(384×288, 25fps) 영상이다. ORB가 빠른 이유의 절반이 FAST다.

**M. Calonder, V. Lepetit, C. Strecha, P. Fua, "BRIEF: Binary Robust Independent Elementary Features," Proc. ECCV, 2010.** (확인한 사본: [UBC 강의 자료](https://www.cs.ubc.ca/~lowe/525/papers/calonder_eccv10.pdf), 14쪽. 학회 연도는 ORB 논문의 참고 문헌 6번에서 확인)

> "the descriptor similarity can be evaluated using the Hamming distance, which is very efficient to compute, instead of the L2 norm as is usually done." (1쪽, 초록)

> "BRIEF is not designed to be rotationally invariant." (10쪽, 4절)

→ BRIEF는 점 주변에서 정해 둔 픽셀 쌍의 밝기를 비교해 0/1로 적은 비트 묶음이다. 그래서 다른 비트 수(해밍 거리)로 비교한다. 하지만 사진이 돌면 비교하는 쌍의 위치도 같이 돌아 다른 비트가 나온다. ORB는 이 약점을 "점의 방향을 먼저 재고 그 방향으로 쌍을 돌려서" 고쳤다. 이 저장소에서 평면 회전 0~180도를 ORB가 모두 찾은 것이 그 결과다([logs/exp_feature_matching.log](logs/exp_feature_matching.log)). 반대로 점이 몰린 곳은 FAST·Harris가 정한다. `box.png`에서 ORB 점 865개 중 90.6%가 왼쪽 절반(글자와 그림이 많은 쪽)에 있었고, 그래서 왼쪽 50%를 가리면 실패했다.

#### 원 논문에서: Fischler & Bolles (1981), RANSAC

**M. A. Fischler, R. C. Bolles, "Random Sample Consensus: A Paradigm for Model Fitting with Applications to Image Analysis and Automated Cartography," Communications of the ACM, vol. 24, no. 6, pp. 381–395, 1981.** (확인한 사본: [AIT 강의 자료](http://www.cs.ait.ac.th/~mdailey/cvreadings/Fischler-RANSAC.pdf), 스캔본)

> "Classification errors, however, are gross errors, having a significantly larger effect than measurement errors, and do not average out." (p.383, I절)

→ 특징점 짝에는 두 종류의 오류가 있다. 위치가 1~2픽셀 어긋난 것(측정 오류)은 평균을 내면 사라지지만, 아예 엉뚱한 점과 짝지어진 것(분류 오류)은 평균을 망친다. 비율 검사를 통과한 짝도 일부는 엉뚱한 짝이다.

> "RANSAC uses as small an initial data set as feasible and enlarges this set with consistent data when possible." (p.383, II절)

→ 호모그래피는 짝 4개면 정해지므로, 4쌍만 무작위로 골라 변환을 만들고 5px 안에 맞는 짝(inlier)을 센다. 이것을 여러 번 해서 가장 많이 맞는 변환을 고른다. `box_in_scene.png`에서 비율 검사를 통과한 42쌍 중 40쌍이 inlier였다([특징점 매칭 한 바퀴](#특징점-매칭-한-바퀴)).

#### 원 논문에서: Bernardin & Stiefelhagen (2008), CLEAR MOT의 ID Switch

**K. Bernardin, R. Stiefelhagen, "Evaluating Multiple Object Tracking Performance: The CLEAR MOT Metrics," EURASIP Journal on Image and Video Processing, vol. 2008, Article ID 246309, 2008.** (확인한 사본: [KIT 기관 저장소](https://publikationen.bibliothek.kit.edu/1000026323/2020897), 10쪽)

> "A mismatch can occur when objects come close to each other and the tracker wrongfully swaps their identities. It can also occur when a track was lost and reinitialized with a different identity." (3쪽, 2.1.2절)

→ 추적 평가에서 ID Switch(논문 용어로 mismatch)가 생기는 두 경우다. 이 저장소도 두 경우를 모두 센다. 겹친 뒤 ID가 뒤바뀐 것과, 놓쳤다가 새 ID로 다시 잡힌 것.

> "only count mismatch errors once at the time frames where a change in object-hypothesis mappings is made" (3쪽, 2.1.2절)

→ CLEAR MOT는 ID가 바뀐 순간마다 1번씩 센다. 과제 명세는 여기에 "5프레임 이상 다른 ID로 유지"라는 조건을 더했다. 그래서 같은 기록이라도 세는 법에 따라 숫자가 다르다. ID 순서가 1×10프레임, 2×4프레임, 1×10프레임이면 CLEAR MOT는 1 → 2, 2 → 1로 2번, 이 저장소(명세)는 2가 4프레임뿐이라 0번이다([STUDY 8단계](STUDY.md#8단계-id-switch와-추적-실패-세기)). 이 논문은 서론에서 공통 데이터로 추적기를 평가하려는 사례 중 하나로 CAVIAR 프로젝트를 든다(1쪽, 1절).

#### 원 논문에서: Babenko 외 (2009), MIL 단일 물체 추적 (비교용)

**B. Babenko, M.-H. Yang, S. Belongie, "Visual Tracking with Online Multiple Instance Learning," Proc. IEEE CVPR, pp. 983–990, 2009.** (확인한 사본: [UCSD 연구실 PDF](https://vision.ucsd.edu/sites/default/files/publications/pdfs/Visual%20Tracking%20with%20Online%20Multiple%20Instance%20Learning.pdf), 8쪽)

> "Slight inaccuracies in the tracker can therefore lead to incorrectly labeled training examples, which degrades the classifier and can cause further drift." (1쪽, 초록)

→ [실제 프레임워크와 비교](#실제-프레임워크와-비교)에서 쓴 `cv2.TrackerMIL`의 원 논문이다. 이 방식은 "지금 박스 안 = 물체, 바깥 = 배경"으로 분류기를 계속 새로 배운다. 박스가 조금 어긋나면 배경 조각을 물체로 배우고, 그러면 더 어긋난다(drift). MIL은 박스 근처 여러 조각을 한 "꾸러미"로 묶어 "이 중 하나는 물체"라고만 가르쳐 이 문제를 줄이려 했다. 그래도 이 저장소의 측정에서는 단일 객체 10개 장면 평균 80.2%(5번 실행, 76.2~83.3%)로 내 Tracker(90.3%)보다 낮았고, 같은 Walk2 구간도 실행마다 0~56.9%로 갈렸다([logs/exp_framework_compare.log](logs/exp_framework_compare.log)). 장면마다 drift 때문인지는 확인하지 않았다. 이 MIL은 "물체 하나를 첫 박스부터 따라가는" 단일 물체 추적이라, 아래 [다중 객체 추적 계보](#다중-객체-추적-계보-이-과제의-방법은-어디쯤인가)와는 다른 갈래다.

#### 데이터셋 출처: CAVIAR

**EC Funded CAVIAR project/IST 2001 37540, CAVIAR Test Case Scenarios.** (확인한 페이지: [에든버러 대학교 데이터셋 페이지](https://homepages.inf.ed.ac.uk/rbf/CAVIARDATA1/), 2026-12-10 확인)

> "The ground truth for these sequences was found by hand-labeling the images" (데이터셋 페이지)

→ 이 저장소가 "정답"으로 쓰는 XML은 사람이 손으로 그린 박스다. 배경 차분이 만든 박스와 경계가 딱 맞지 않으므로, 이 저장소는 IoU 0.2 이상이거나 정답 중심이 내 박스 안에 있으면 같은 사람으로 본다([STUDY 8단계](STUDY.md#8단계-id-switch와-추적-실패-세기)).

> "There are several people in the video sequence that are not boxed because they do not move over the course of the sequence." (데이터셋 페이지)

→ 처음부터 끝까지 서 있는 사람은 정답에 없다. 배경 차분도 이런 사람은 배경으로 배우므로 대부분 문제가 되지 않지만, 처음에 서 있다가 떠나면 정답에 없는 "유령" 감지가 생길 수 있다([STUDY 2단계](STUDY.md#2단계-학습률--배경이-얼마나-빨리-바뀌나)).

페이지는 영상 형식을 "half-resolution PAL standard (384 x 288 pixels, 25 frames per second)"로 적고, 데이터를 쓴 결과를 발표할 때 위 프로젝트 이름으로 출처를 밝혀 달라고 요청한다. 라이선스 표기는 [데이터셋](#데이터셋) 절에 있다.

**원문을 확인하지 못한 논문** (인용 없음, 요약만)

- S. Suzuki, K. Abe, "Topological structural analysis of digitized binary images by border following," Computer Vision, Graphics, and Image Processing, vol. 30, no. 1, pp. 32–46, 1985. — `cv2.findContours`의 알고리즘이다. 설치한 OpenCV 5.1.0의 함수 설명은 "`RETR_LIST`이면서 계층 정보를 요청하지 않을 때만 다른 병렬 알고리즘을 쓰고, 나머지는 모두 Suzuki85"라고 적는다. 이 저장소는 `RETR_EXTERNAL`이므로 Suzuki85를 쓴다. 흰 덩어리의 경계를 한 바퀴 따라가 점 목록을 만들고, `RETR_EXTERNAL`은 그중 가장 바깥 경계만 돌려준다(사람 몸 안의 구멍 경계는 버린다). 무료 원문을 찾지 못했다.

## 다중 객체 추적 계보: 이 과제의 방법은 어디쯤인가

> **이 절에서 알 수 있는 것**: "영상에서 여러 사람을 찾아 ID를 이어 붙이는 문제"를 연구자들이 어떤 순서로 풀어 왔는지, 이 과제의 방법(배경 차분 + 중심점 거리 + Greedy, 보너스로 Hungarian·IoU·칼만)이 그 흐름의 어디에 있는지, 그리고 공인 벤치마크 숫자가 무엇을 말하는지.

![다중 객체 추적 계보](figures/mot_lineage.png)

*그림: 가로축은 연도(옛날은 좁게, 2000년·2012년부터 넓게 그림). 빨간 테두리 + 굵은 글씨가 이 과제가 쓰는 기술이다. SORT는 이 과제가 통째로 쓰지는 않지만 보너스 1(Hungarian)·3(IoU)·4(칼만)가 SORT의 세 부품이라 함께 표시했다. 실선은 앞 방법을 직접 고친 관계, 점선은 부품이나 문제의식을 물려받은 관계이며, 대표적인 연결만 그렸다. 연도는 아래 원문(또는 원문의 참고 문헌 목록)에서 확인한 것이고, arXiv에 먼저 올라온 논문은 arXiv 연도다. 학회·학술지 게재처는 따로 확인하지 않았다. 그림은 `uv run python experiments/exp_lineage.py`로 다시 만든다.*

**이 과제는 2000년대 초반 감시 카메라 방식에 서 있다.** 감지는 Stauffer & Grimson(1999)과 MOG2(2004·2006)의 배경 차분, 연결은 1950~60년대의 할당(Kuhn)과 예측(Kalman)을 쓴다. 2016년 SORT부터는 감지를 **학습된 검출기**에 맡기고, 연결 규칙은 오히려 단순하게 둔다. 그 뒤 연구는 "위치만으로 모자란 정보"를 외형(DeepSORT, FairMOT), 낮은 점수 상자(ByteTrack), 가림 뒤 보정(OC-SORT), 트랜스포머(MOTR)로 채워 왔다. 각 방법의 원 논문 인용은 바로 아래 2절에 있다(이 과제가 쓰는 방법은 [관련 논문](#관련-논문)).

### 1. 갈래마다 무엇이 바뀌었나

**(1) 감지: "평소와 다른 픽셀" → "사람 모양"**

1. **배경 차분 (Stauffer & Grimson 1999, MOG2 2004·2006)**: 픽셀마다 "평소 밝기"를 기억하고 다른 곳을 전경으로 본다. 카메라가 고정되어 있어야 하고, 사람인지 아닌지는 모른다. 두 사람이 붙으면 덩어리 하나가 된다. 이 과제의 감지 단계다.
2. **학습된 검출기 (SORT가 쓴 Faster R-CNN 2015, ByteTrack이 쓴 YOLOX 2021)**: 사진 수만 장으로 "사람 모양"을 배운다. 배경이 필요 없어서 카메라가 움직여도 되고, 붙어 있는 두 사람도 각각 박스를 낸다. 박스마다 "얼마나 확실한가" 점수도 준다.

**(2) 연결: 위치 → 위치 + 예측 → 외형 → 낮은 점수 상자 → 학습된 연결**

1. **할당과 예측 (Kuhn 1955, Kalman 1960)**: "누구와 누구를 짝지을까"는 할당 문제, "다음에 어디 있을까"는 예측 문제다. 이 과제의 Greedy·Hungarian과 칼만이 여기다.
2. **SORT (2016)**: 칼만 예측 박스 + IoU 비용 + Hungarian. 외형을 전혀 안 쓴다. 대신 좋은 검출기를 쓴다. 이 논문의 핵심 숫자는 **추적기는 그대로 두고 검출기만 바꾼 실험**이다(아래 2절).
3. **DeepSORT (2017)**: SORT에 외형 특징(Re-ID, 사람 박스를 128개 숫자로 바꾼 것)을 더했다. 가렸다 다시 나온 사람을 "옷과 체형이 비슷한 쪽"과 다시 잇는다.
4. **Tracktor (2019)**: 따로 연결 단계를 두지 않고, 검출기가 "이전 박스 근처에서 박스를 다시 맞추는" 기능으로 다음 위치를 찾는다.
5. **FairMOT (2020)**: 검출과 외형 특징을 신경망 하나가 동시에 낸다. 따로 돌리던 두 신경망을 합쳐 빠르게 했다.
6. **ByteTrack (2021)**: 점수가 낮은 박스(가려져 흐릿한 사람)도 버리지 않고 두 번째로 잇는다. 외형 없이 칼만 + IoU만 쓰는데도 MOT17에서 당시 가장 높은 점수를 냈다.
7. **OC-SORT (2022)**: 가려진 동안 칼만이 "가던 방향"으로 계속 예측해 쌓인 오차를, 다시 보였을 때 실제 관측으로 고친다.
8. **MOTR (2021)**: 트랜스포머가 "이 사람의 질의(track query)"를 프레임마다 넘겨주며 박스를 직접 낸다. 거리 행렬도, 할당도 없다.

**(3) 평가: "몇 번 틀렸나" → "얼마나 오래 맞혔나" → "감지와 연결을 고르게"**

- **MOTA (CLEAR MOT 2008, MOT16 벤치마크가 순위 기준으로 씀)**: MOTA = 1 − (놓친 수 + 헛것 수 + ID Switch 수) / 정답 박스 수. 예를 들어 정답 박스 100개 중 10개를 놓치고, 헛것 5개, ID Switch 2번이면 1 − 17/100 = **83%**. 놓침·헛것이 ID Switch보다 훨씬 흔하므로 **사실상 감지 점수**에 가깝다.
- **IDF1 (2016)**: 각 정답 사람에게 추적기 ID 하나를 짝지어 두고, 그 짝이 맞은 박스의 비율을 정밀도·재현율로 재서 평균(조화 평균)을 낸다. **ID를 오래 지킬수록** 높다.
- **HOTA (2020)**: 감지 정확도(DetA)와 연결 정확도(AssA)를 따로 재서 곱한 뒤 제곱근(기하 평균)을 낸다. 둘 중 하나만 좋아서는 높게 안 나온다.

### 2. 원문에서 확인한 핵심 문장

arXiv PDF를 내려받아 텍스트를 뽑고 아래 문장이 그대로 있는지 확인했다(줄바꿈 하이픈과 띄어쓰기만 정리). 쪽은 PDF 쪽이다.

**A. Bewley 외, SORT, 2016** (서지와 사본은 [관련 논문](#관련-논문))

> "we found that the detection quality has a significant impact on tracking performance when comparing the FrRCNN detections to ACF detections." (3쪽, 3.1절)

→ 같은 SORT 추적기에 검출기만 바꾼 표 1(3쪽, MOT 검증 영상): 옛 방식 검출기(ACF)로는 MOTA **15.1**, 학습된 검출기 Faster R-CNN(VGG16)으로는 **34.0**. 연결 규칙은 하나도 안 바꿨는데 두 배가 넘었다. 이 과제가 [report.md 4절](report.md#4-거리-기반-추적의-본질적-한계)에서 연결 규칙을 12가지로 바꿔도 겹침 실패율이 90%에서 안 움직인 것과 같은 이야기다. 병목은 연결이 아니라 감지였다.

**N. Wojke, A. Bewley, D. Paulus, "Simple Online and Realtime Tracking with a Deep Association Metric," 2017** ([arXiv:1703.07402](https://arxiv.org/abs/1703.07402))

> "Experimental evaluation shows that our extensions reduce the number of identity switches by 45%, achieving overall competitive performance at high frame rates." (1쪽, 초록)

→ 같은 검출 결과(MOT16)에서 ID Switch가 SORT 1,423번 → DeepSORT 781번(표 2, 4쪽). 외형 정보 하나로 ID Switch가 절반 가까이 줄었다. 이 과제에서 색 히스토그램(아주 단순한 외형)을 넣었을 때 겹침 IDSW가 16 → 14로 줄어든 것이 같은 방향의 작은 증거다([logs/exp_tracking.log](logs/exp_tracking.log)).

**P. Bergmann, T. Meinhardt, L. Leal-Taixé, "Tracking without bells and whistles," 2019** ([arXiv:1903.05625](https://arxiv.org/abs/1903.05625))

> "we exploit the bounding box regression of an object detector to predict the position of an object in the next frame, thereby converting a detector into a Tracktor." (1쪽, 초록)

**Y. Zhang 외, "FairMOT: On the Fairness of Detection and Re-Identification in Multiple Object Tracking," 2020** ([arXiv:2004.01888](https://arxiv.org/abs/2004.01888), 확인한 판은 v6)

> "previous works usually treat re-ID as a secondary task whose accuracy is heavily affected by the primary detection task." (1쪽, 초록)

**Y. Zhang 외, "ByteTrack: Multi-Object Tracking by Associating Every Detection Box," 2021** ([arXiv:2110.06864](https://arxiv.org/abs/2110.06864), 확인한 판은 v3)

> "The objects with low detection scores, e.g. occluded objects, are simply thrown away, which brings non-negligible true object missing and fragmented trajectories." (1쪽, 초록)

> "in severe occlusion cases, Re-ID features are vulnerable and may lead to identity switches, instead, motion model behaves more reliably." (5쪽, 4.2절)

→ 가려진 사람은 검출 점수가 낮아져 버려지고, 그래서 트랙이 끊긴다. 이 과제에도 같은 현상이 있다. 겹친 동안 덩어리 하나만 남고 다른 사람은 "감지 없음"이 된다(박스 하나가 정답 2명 이상을 품은 비율 6.4%, [logs/exp_background.log](logs/exp_background.log)). 다만 배경 차분에는 "낮은 점수 상자"라는 개념이 없어서 ByteTrack의 방법을 그대로 가져올 수 없다. 두 번째 문장은 "심하게 가리면 외형도 믿기 어렵다"는 뜻으로, 외형만 더하면 겹침이 다 풀린다는 기대를 누른다.

**J. Cao 외, "Observation-Centric SORT: Rethinking SORT for Robust Multi-Object Tracking," 2022** ([arXiv:2203.14360](https://arxiv.org/abs/2203.14360), 확인한 판은 v3)

> "While this assumption is acceptable for very short periods of occlusion, linear estimates of motion for prolonged time can be highly inaccurate." (1쪽, 초록)

→ "가던 방향으로 계속 간다"는 칼만의 가정은 짧은 가림에만 맞는다. 이 과제에서 칼만을 켜도 겹침 IDSW가 16 → 17로 나아지지 않은 이유와 같다. CAVIAR 사람들은 겹친 채 같이 걷다 방향을 바꾼다.

**F. Zeng 외, "MOTR: End-to-End Multiple-Object Tracking with Transformer," 2021** ([arXiv:2105.03247](https://arxiv.org/abs/2105.03247), 확인한 판은 v4)

> "The post-processing nature of association prevents end-to-end exploitation of temporal variations in video sequence." (1쪽, 초록)

→ 이 과제처럼 "감지 다음에 짝짓기 규칙"을 따로 붙이는 구조 자체를 문제로 본다. 사람이 짠 짝짓기 규칙 대신 시간에 따른 변화를 신경망이 데이터에서 배우게 한다.

**평가 지표 원문**

- A. Milan 외, "MOT16: A Benchmark for Multi-Object Tracking," 2016 ([arXiv:1603.00831](https://arxiv.org/abs/1603.00831)): "MOTA can also be negative in cases where the number of errors made by the tracker exceeds the number of all objects in the scene." (9쪽, 4.1.4절) → 틀린 수가 정답 수보다 많으면 MOTA가 0 아래로 내려간다. 위 식 그대로다.
- E. Ristani 외, "Performance Measures and a Data Set for Multi-Target, Multi-Camera Tracking," 2016 ([arXiv:1609.01775](https://arxiv.org/abs/1609.01775)): "IDF1 is the ratio of correctly identified detections over the average number of ground-truth and computed detections." (9쪽, 식 11 아래)
- J. Luiten 외, "HOTA: A Higher Order Metric for Evaluating Multi-Object Tracking," 2020 ([arXiv:2009.07736](https://arxiv.org/abs/2009.07736)): "currently used metrics MOTA and IDF1 overemphasize detection and association respectively." (1쪽, 1절)

### 3. 숫자로 본 흐름: MOT17 점수

**MOT17이 무엇인가**: 사람이 많은 보행자 영상 모음으로, 시험 세트의 정답은 공개하지 않고 MOTChallenge 서버에 결과를 제출해 점수를 받는다. ByteTrack 논문은 "half of the sequences are captured with camera motion"(표 4 설명, 8쪽)이라고 적었다. 카메라가 움직이면 배경 차분을 쓸 수 없어서 [docs/dataset_survey.md](docs/dataset_survey.md)에서 이 과제 데이터로 고르지 않았다. 아래는 **각자 고른 검출기를 쓰는 조건(private detection)** 의 시험 세트 점수다. 세 지표 모두 0~100, 높을수록 좋다.

**값을 고른 방법**: 모든 숫자를 해당 논문의 표에서 직접 확인했다(쪽은 PDF 쪽). 같은 방법도 논문(판)마다 값이 다를 수 있어 "자기 논문 값"과 "다른 논문 표의 값"을 나눴다.

| 방법 | 연도 | 무엇을 더했나 | MOTA / IDF1 / HOTA (자기 논문) | 다른 논문 표의 값 |
|---|---|---|---|---|
| Tracktor++ | 2019 | 검출기로 다음 위치 | (자기 논문 값은 확인 안 함) | 53.5 / 52.3 / 44.8 (MOTR 표 3, 11쪽) |
| FairMOT | 2020 | 검출 + 외형 한 신경망 | 73.7 / 72.3 / – (표, 14쪽) | HOTA 59.3 (ByteTrack 표 4, 8쪽; OC-SORT 표 1, 7쪽) |
| MOTR | 2021 | 트랜스포머, 짝짓기 없음 | 73.4 / 68.6 / 57.8 (표 3, 11쪽, v4) | 65.1 / 66.4 / – (ByteTrack 표 4), 71.9 / 68.4 / 57.2 (OC-SORT 표 1) |
| ByteTrack | 2021 | 낮은 점수 상자 | **80.3 / 77.3 / 63.1** (표 4, 8쪽) | 같은 값 (MOTR 표 3; OC-SORT 표 1) |
| OC-SORT | 2022 | 가림 뒤 칼만 보정 | 78.0 / 77.5 / **63.2** (표 1, 7쪽. ByteTrack과 같은 검출 결과) | |

SORT와 DeepSORT는 MOT17 시험 세트의 자기 논문 값이 없다(SORT는 MOT15에서 MOTA 33.4, 표 2, 4쪽. DeepSORT는 MOT16에서 MOTA 61.4, 표 2, 4쪽). 대신 ByteTrack 논문이 **같은 YOLOX 검출 결과**로 MOT17 검증 세트에서 연결 방법만 바꿔 잰 표가 있다(표 2, 6쪽).

| 연결 방법 (검출은 모두 같음) | 외형 | MOTA | IDF1 | ID Switch |
|---|---|---|---|---|
| SORT | 안 씀 | 74.6 | 76.9 | 291 |
| DeepSORT | 씀 | 75.4 | 77.2 | 239 |
| BYTE (ByteTrack의 연결) | 안 씀 | 76.6 | 79.3 | 159 |

**표에서 읽을 것**

- **검출기가 같으면 연결 방법의 차이는 몇 점이다**(MOTA 74.6 → 76.6). 반면 SORT 논문에서 검출기만 바꾸면 15.1 → 34.0이었다. 연결보다 감지가 점수를 크게 좌우한다는 것이 두 표의 공통점이다.
- 외형(DeepSORT)이 ID Switch를 줄이지만(291 → 239), 낮은 점수 상자를 살리는 쪽(159)이 이 조건에서는 더 많이 줄였다. "외형이 정답"이라고 단정할 수 없다.
- **이 과제의 숫자와 바로 비교하면 안 된다.** 이 과제는 MOTA·IDF1·HOTA를 계산하지 않았고, 영상(CAVIAR, 고정 카메라, 384×288)과 ID Switch 세는 법(명세의 "5프레임 이상 유지" 조건)도 다르다. 표는 "연구가 어디로 갔나"를 보여 줄 뿐이다.

### 4. 이 과제의 한계와 후속 방법의 연결

| 이 과제에서 잰 것 | 이 과제가 가정한 것 | 그 문제를 다룬 방법 | 정직한 한계 (원문 또는 측정에서) |
|---|---|---|---|
| 겹침 실패율 **90%**(9/10), 연결 규칙을 바꾼 12가지 중 가장 나은 것이 IDSW 16 → 14 ([report.md 4절](report.md#4-거리-기반-추적의-본질적-한계)) | 위치(중심점, IoU, 예측)만으로 누구인지 구분할 수 있다 | DeepSORT(외형), FairMOT(검출 + 외형) | ByteTrack 원문: 심한 가림에서는 외형도 ID Switch를 낸다 |
| 박스 하나가 2명 이상을 품은 비율 **6.4%** | 움직이는 덩어리 하나 = 사람 한 명 | 학습된 검출기(SORT 이후 모두) | 많이 겹치면 검출기도 놓친다. ByteTrack은 그래서 낮은 점수 상자를 살렸다 |
| 칼만을 켜도 겹침 IDSW 16 → 17 | 사람은 가던 방향으로 계속 간다 | OC-SORT(가림 뒤 관측으로 보정), MOTR(움직임을 학습) | OC-SORT 원문: 선형 예측은 긴 가림에서 크게 틀린다 |
| 정지 실패율 **80%**, 조명 변화 실패율 **100%**(변화 없이 60%) | 사람 = 평소와 밝기가 다른 픽셀 | 학습된 검출기는 배경을 안 쓴다 | 이 저장소에서 돌려 보지 않았다. 아주 어둡거나 역광이면 검출기도 정보가 부족하다 |
| 한 프레임 처리 395.1fps (CPU, [logs/exp_app_demo.log](logs/exp_app_demo.log)) | (계산이 가벼움) | ByteTrack 30fps (V100 GPU, 원문 초록) | 학습 방법은 GPU와 학습 데이터가 필요하다. MOT17은 CC BY-NC-SA라 비영리 조건도 붙는다 |

**이 저장소에서 하지 않은 것**: 위 학습 기반 추적기는 구현하지도, CAVIAR에 돌려 보지도 않았다. 명세가 OpenCV 중심이기 때문이다. 이 절은 조사다.

## 특징점 매칭 계보: 이 과제의 방법은 어디쯤인가

> **이 절에서 알 수 있는 것**: 등록한 물체를 다른 사진에서 다시 찾는 "특징점 매칭"이 손으로 설계한 점·기술자에서 학습된 점·매칭기로 어떻게 바뀌었는지, 이 과제의 ORB·SIFT + 비율 검사 + RANSAC이 어디에 있는지.

![특징점 매칭 계보](figures/feature_lineage.png)

*그림: 읽는 법은 위 그림과 같다. 연도는 아래 원문 또는 원문의 참고 문헌 목록에서 확인했다(Moravec 1980은 Harris 논문의 참고 문헌으로만 확인). 그림은 `uv run python experiments/exp_lineage.py`로 다시 만든다.*

**이 과제는 2004~2011년 방법을 그대로 쓴다.** 점 찾기(FAST + Harris 점수), 기술자(SIFT, ORB = 방향 맞춘 BRIEF), 짝 고르기(Lowe의 비율 검사), 검증(RANSAC 호모그래피)이 모두 사람이 정한 규칙이다. 2016년 이후 연구는 이 네 단계를 하나씩 학습으로 바꿨다. 원 논문 인용은 [관련 논문](#관련-논문)(SIFT, ORB와 그 부품, RANSAC)과 아래 2절에 있다.

### 1. 갈래마다 무엇이 바뀌었나

1. **점 찾기**: Moravec(1980)의 "창을 밀어 밝기 변화 보기" → Harris(1988)가 이를 식 하나(모서리 점수 R)로 정리 → FAST(2006)가 원 위 16픽셀 비교로 훨씬 빠르게 → SuperPoint(2017)는 신경망이 점과 기술자를 함께 낸다.
2. **점 설명(기술자)**: SIFT(2004)는 점 주변 기울기 방향을 4×4칸 × 8방향 = 128개 숫자로 요약 → BRIEF(2010)는 밝기 비교 0/1 비트로 빠르게 → ORB(2011)는 BRIEF에 방향을 더해 회전에 강하게 → LIFT(2016)·SuperPoint(2017)는 사진 많이로 학습.
3. **짝짓기와 검증**: RANSAC(1981)은 엉뚱한 짝을 걸러 내고, Lowe(2004)의 비율 검사는 "1등 짝이 2등보다 확실히 가까울 때만" 받는다. SuperGlue(2019)는 이 손 규칙 자리에 신경망을 넣어 두 사진의 점 전체를 보고 짝을 정하고, LoFTR(2021)은 점 찾기 단계 없이 픽셀 단위로 짝을 낸다. LightGlue(2023)는 SuperGlue를 더 빠르게 했다.

### 2. 원문에서 확인한 핵심 문장

**D. DeTone, T. Malisiewicz, A. Rabinovich, "SuperPoint: Self-Supervised Interest Point Detection and Description," 2017** ([arXiv:1712.07629](https://arxiv.org/abs/1712.07629), 확인한 판은 v4)

> "For SIFT and ORB we use the default OpenCV implementations." (7쪽, 7.3절)

> "We use an OpenCV implementation (findHomography() with RANSAC) with all the matches to compute the final homography estimate." (7쪽, 7.3절)

→ 이 저장소와 같은 도구(OpenCV ORB·SIFT, `findHomography` + RANSAC, 점 최대 1000개)로 비교했다. 그래서 아래 표의 ORB·SIFT 행은 이 과제의 방법과 가장 가까운 공인 비교다.

**P.-E. Sarlin 외, "SuperGlue: Learning Feature Matching with Graph Neural Networks," 2019** ([arXiv:1911.11763](https://arxiv.org/abs/1911.11763))

> "Compared to traditional, hand-designed heuristics, our technique learns priors over geometric transformations and regularities of the 3D world through end-to-end training from image pairs." (1쪽, 초록)

→ "손으로 짠 규칙"(이 과제의 비율 검사 0.75, inlier 15개 기준)을 사진 쌍에서 배운 것으로 바꾼다. 이 과제에서 3D 60도를 찾게 한 유일한 방법이 "비스듬한 모습을 미리 등록"(SIFT 0% → 100%)이었는데, 이것을 사람 손 대신 데이터로 하는 셈이다.

**J. Sun 외, "LoFTR: Detector-Free Local Feature Matching with Transformers," 2021** ([arXiv:2104.00680](https://arxiv.org/abs/2104.00680))

> "The global receptive field provided by Transformer enables our method to produce dense matches in low-texture areas, where feature detectors usually struggle to produce repeatable interest points." (1쪽, 초록)

→ 무늬가 적은 곳에서는 점 찾기가 점을 못 낸다. 이 과제의 `box.png`가 그 예다. ORB 점 90.6%가 왼쪽 절반에 몰려, 왼쪽을 가리면 남은 오른쪽(무늬 적음)에 점이 거의 없어 실패했다. LoFTR은 점 찾기를 건너뛰어 이런 곳에서도 짝을 내려 한다.

**P. Lindenberger, P.-E. Sarlin, M. Pollefeys, "LightGlue: Local Feature Matching at Light Speed," 2023** ([arXiv:2306.13643](https://arxiv.org/abs/2306.13643))

> "the inference is much faster on image pairs that are intuitively easy to match, for example because of a larger visual overlap or limited appearance change." (1쪽, 초록)

### 3. 숫자로 본 흐름: HPatches 호모그래피 추정

**HPatches가 무엇인가**: 평평한 장면(LightGlue 논문은 "planar scenes", 6쪽)을 조명을 바꾸거나 시점을 바꿔 찍은 사진 묶음으로, 사진 쌍마다 정답 호모그래피가 있다. 찾은 호모그래피로 사진 네 귀퉁이를 옮겼을 때 정답 위치에서 몇 픽셀 어긋나는지로 채점한다. 이 과제의 "등록 이미지를 장면에서 찾아 사각형 그리기"와 같은 일이다.

**표 1. SuperPoint 논문 표 4 (7쪽)**: 귀퉁이 오차가 ε픽셀 이하인 사진 쌍의 비율(0~1, 높을수록 좋음). 장면 116개(조명 57, 시점 59), 480×640, 점 최대 1000개.

| 방법 | 종류 | ε = 1 | ε = 3 | ε = 5 |
|---|---|---|---|---|
| **ORB** (이 과제 기본) | 손 설계, 이진 | .150 | .395 | .538 |
| **SIFT** (이 과제 `--feature sift`) | 손 설계 | **.424** | .676 | .759 |
| LIFT | 학습 | .284 | .598 | .717 |
| SuperPoint | 학습 | .310 | **.684** | **.829** |

**표 2. LoFTR 논문 표 1 (6쪽)**: 귀퉁이 오차 곡선 아래 넓이(AUC, %). 표 1과 **계산법과 장면 수(조명 52, 시점 56)가 달라** 숫자를 섞어 비교하면 안 된다.

| 방법 | 종류 | @3px | @5px | @10px |
|---|---|---|---|---|
| SuperPoint + SuperGlue | 학습된 점 + 학습된 매칭기 | 53.9 | 68.3 | 81.7 |
| LoFTR | 점 찾기 없이 트랜스포머 | **65.9** | **75.6** | **84.6** |

**표에서 읽을 것**

- **ORB가 가장 낮다**(ε = 3에서 .395). 빠른 대신 정확도를 내준 방법이다. 이 과제에서도 3D 회전 50도에서 ORB inlier 36개, SIFT 97개로 SIFT가 더 버텼다([logs/exp_feature_matching.log](logs/exp_feature_matching.log)).
- **학습이 늘 이기지는 않는다.** 가장 엄격한 ε = 1에서는 SIFT(.424)가 SuperPoint(.310)보다 높다. SuperPoint 저자도 SIFT와 "비슷하다(comparably)"고 적었다(7쪽). 학습 방법의 이점은 느슨한 기준(ε = 5)과 매칭기까지 학습한 뒤(표 2)에 크게 보인다.

### 4. 이 과제의 한계와 후속 방법의 연결

| 이 과제에서 잰 것 | 이 과제가 가정한 것 | 그 문제를 다룬 방법 | 정직한 한계 |
|---|---|---|---|
| 3D 60도에서 ORB inlier 6.2개, SIFT 12.2개로 둘 다 0% ([report.md 5절](report.md#5-hand-crafted-feature의-한계)) | 회전·크기만 보정하면 같은 기술자가 나온다 | 원근·조명을 섞은 사진으로 학습한 기술자(SuperPoint), 사진 쌍으로 학습한 매칭기(SuperGlue, LightGlue) | 표 1에서 보듯 학습된 점도 가장 엄격한 기준에서는 SIFT보다 낮을 수 있다. 이 저장소에서 돌려 보지 않았다 |
| 왼쪽 50% 가림에서 ORB 실패(점 90.6%가 왼쪽) | 무늬 있는 곳에 점이 고르게 있다 | LoFTR(점 찾기 없이 짝짓기) | 무늬가 정말 없는 곳은 학습 방법도 근거가 없다. LoFTR은 RTX 2080Ti에서 640×480 한 쌍에 116ms(원문 3절) |
| 여러 각도 등록으로 SIFT 3D 70도 100% (단, 같은 합성 함수라 실제보다 좋게 나온 값) | 볼 모습을 사람이 미리 등록한다 | SuperGlue류: 수많은 사진 쌍에서 변형을 배움 | 학습 데이터에 없던 변화(투명, 구겨짐)에는 다시 약해질 수 있다([report.md 6절](report.md#6-딥러닝이-필요한-이유)) |
| 640×480에서 ORB 매칭 포함 96.4fps (CPU, 현재 로그) | (계산이 가벼움) | LightGlue: 쉬운 쌍은 일찍 끝내 빠르게 | 그래도 GPU 기준 속도다 |

**원문을 확인하지 못한 것**: Moravec(1980) 기술 보고서, Faster R-CNN(2015)과 YOLOX(2021) 원문은 읽지 않았다(연도와 이름은 SORT·ByteTrack 논문의 참고 문헌 목록에서 확인). Tracktor++의 자기 논문 MOT17 값은 확인하지 않았고 MOTR 논문 표의 값만 옮겼다. 각 논문의 최종 게재 학회·학술지는 확인하지 않았다(arXiv 판만 확인).

## 참고 자료

- 과제 명세: [docs/A3-2.pdf](docs/A3-2.pdf)
- CAVIAR 데이터셋: [Test Case Scenarios 페이지](https://homepages.inf.ed.ac.uk/rbf/CAVIARDATA1/)

**원 논문** (인용과 풀이는 [관련 논문](#관련-논문))

- C. Stauffer, W. E. L. Grimson, "Adaptive background mixture models for real-time tracking" (CVPR 1999) — 혼합 가우시안 배경 모델
- Z. Zivkovic, "Improved adaptive Gaussian mixture model for background subtraction" (ICPR 2004) — OpenCV MOG2
- Z. Zivkovic, F. van der Heijden, "Efficient adaptive density estimation per image pixel for the task of background subtraction" (Pattern Recognition Letters 2006) — OpenCV MOG2
- S. Suzuki, K. Abe, "Topological structural analysis of digitized binary images by border following" (CVGIP 1985) — `cv2.findContours` (원문 확인 못 함)
- H. W. Kuhn, "The Hungarian Method for the Assignment Problem" (Naval Research Logistics Quarterly 1955)
- R. E. Kalman, "A New Approach to Linear Filtering and Prediction Problems" (Journal of Basic Engineering 1960)
- A. Bewley 외, "Simple Online and Realtime Tracking" (SORT, ICIP 2016, [arXiv:1602.00763](https://arxiv.org/abs/1602.00763)) — 공식 구현 [abewley/sort](https://github.com/abewley/sort)
- D. G. Lowe, "Distinctive Image Features from Scale-Invariant Keypoints" (IJCV 2004) — SIFT, 비율 검사
- E. Rublee 외, "ORB: An efficient alternative to SIFT or SURF" (ICCV 2011)
- M. A. Fischler, R. C. Bolles, "Random Sample Consensus" (Communications of the ACM 1981) — RANSAC
- K. Bernardin, R. Stiefelhagen, "Evaluating Multiple Object Tracking Performance: The CLEAR MOT Metrics" (EURASIP JIVP 2008) — ID Switch(mismatch) 정의
- C. Harris, M. Stephens, "A Combined Corner and Edge Detector" (Alvey Vision Conference 1988, [PDF](https://bmva-archive.org.uk/bmvc/1988/avc-88-023.pdf)) — ORB의 점 순위
- E. Rosten, T. Drummond, "Machine learning for high-speed corner detection" (ECCV 2006) — FAST, ORB의 점 찾기
- M. Calonder 외, "BRIEF: Binary Robust Independent Elementary Features" (ECCV 2010) — ORB 기술자의 바탕
- B. Babenko, M.-H. Yang, S. Belongie, "Visual Tracking with Online Multiple Instance Learning" (CVPR 2009) — 비교에 쓴 `cv2.TrackerMIL`

**비교에 쓴 추적기** (계보 절에서도 인용)

- N. Wojke 외, "Simple Online and Realtime Tracking with a Deep Association Metric" (DeepSORT, 2017, [arXiv:1703.07402](https://arxiv.org/abs/1703.07402)) — 공식 구현 [nwojke/deep_sort](https://github.com/nwojke/deep_sort)
- Y. Zhang 외, "ByteTrack: Multi-Object Tracking by Associating Every Detection Box" (ECCV 2022, [arXiv:2110.06864](https://arxiv.org/abs/2110.06864)) — 공식 구현 [ifzhang/ByteTrack](https://github.com/ifzhang/ByteTrack)

**계보 절에서 인용한 논문** (인용과 풀이는 [다중 객체 추적 계보](#다중-객체-추적-계보-이-과제의-방법은-어디쯤인가), [특징점 매칭 계보](#특징점-매칭-계보-이-과제의-방법은-어디쯤인가))

- P. Bergmann, T. Meinhardt, L. Leal-Taixé, "Tracking without bells and whistles" (Tracktor, [arXiv:1903.05625](https://arxiv.org/abs/1903.05625))
- Y. Zhang 외, "FairMOT: On the Fairness of Detection and Re-Identification in Multiple Object Tracking" ([arXiv:2004.01888](https://arxiv.org/abs/2004.01888))
- J. Cao 외, "Observation-Centric SORT: Rethinking SORT for Robust Multi-Object Tracking" (OC-SORT, [arXiv:2203.14360](https://arxiv.org/abs/2203.14360))
- F. Zeng 외, "MOTR: End-to-End Multiple-Object Tracking with Transformer" ([arXiv:2105.03247](https://arxiv.org/abs/2105.03247))
- A. Milan 외, "MOT16: A Benchmark for Multi-Object Tracking" ([arXiv:1603.00831](https://arxiv.org/abs/1603.00831)) — MOTA
- E. Ristani 외, "Performance Measures and a Data Set for Multi-Target, Multi-Camera Tracking" ([arXiv:1609.01775](https://arxiv.org/abs/1609.01775)) — IDF1
- J. Luiten 외, "HOTA: A Higher Order Metric for Evaluating Multi-Object Tracking" ([arXiv:2009.07736](https://arxiv.org/abs/2009.07736))
- D. DeTone, T. Malisiewicz, A. Rabinovich, "SuperPoint: Self-Supervised Interest Point Detection and Description" ([arXiv:1712.07629](https://arxiv.org/abs/1712.07629))
- P.-E. Sarlin 외, "SuperGlue: Learning Feature Matching with Graph Neural Networks" ([arXiv:1911.11763](https://arxiv.org/abs/1911.11763))
- J. Sun 외, "LoFTR: Detector-Free Local Feature Matching with Transformers" ([arXiv:2104.00680](https://arxiv.org/abs/2104.00680))
- P. Lindenberger, P.-E. Sarlin, M. Pollefeys, "LightGlue: Local Feature Matching at Light Speed" ([arXiv:2306.13643](https://arxiv.org/abs/2306.13643))

**비교에 쓴 라이브러리**

- [scipy.optimize.linear_sum_assignment](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html), [filterpy](https://filterpy.readthedocs.io/)
