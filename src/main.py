"""실시간 영상 분석 애플리케이션.

사용 예
  uv run python src/main.py --source data/caviar/Meet_WalkSplit/Meet_WalkSplit.mpg
  uv run python src/main.py --source 0                         # 웹캠
  uv run python src/main.py --source data/target/target_demo.mp4 --target data/target/box.png

키:  q 종료 / s 현재 화면 저장 / p 일시정지·재개 / m 전경 마스크 보기 / 마우스 끌기: 침입 구역 지정
화면 없이(--no-display) 돌릴 때는 --keys "루프회차:키,..."로 같은 키 처리 코드를 시험할 수 있다.
(루프 회차는 일시정지 중에도 늘어나므로 프레임 번호와 다를 수 있다.)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import AppConfig  # noqa: E402
from lighting import apply_lighting, gain_at, parse_schedule  # noqa: E402
from overlay import draw  # noqa: E402
from pipeline import VideoAnalyzer  # noqa: E402
from zone import IntrusionZone  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
WINDOW = "A3-2 tracker"


def zone_arg(text: str) -> tuple[int, int, int, int]:
    """--zone "x,y,w,h": 정수 4개, 폭과 높이는 0보다 커야 한다. 틀리면 argparse가 사용법과 함께 알려 준다."""
    try:
        vals = tuple(int(v) for v in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"정수 4개 x,y,w,h 형식이어야 합니다: {text!r}")
    if len(vals) != 4 or vals[2] <= 0 or vals[3] <= 0 or vals[0] < 0 or vals[1] < 0:
        raise argparse.ArgumentTypeError(f"x,y,w,h 4개(x,y >= 0, w,h > 0)여야 합니다: {text!r}")
    return vals


def keys_arg(text: str) -> dict[int, int]:
    """--keys "30:s,60:p": 루프 회차(0 이상 정수)와 글자 1개의 쌍."""
    out = {}
    for part in text.split(","):
        tick, sep, k = part.partition(":")
        if not sep or not tick.strip().isdigit() or len(k) != 1:
            raise argparse.ArgumentTypeError(f"'회차:글자1개' 쌍을 쉼표로 이어야 합니다 (예: 30:s,60:p): {part!r}")
        out[int(tick)] = ord(k)
    return out


def light_arg(text: str) -> list[tuple[int, float]]:
    """--light "200:0.6,400:1.0": 프레임(0 이상 정수)과 밝기 배수(0 이상)의 쌍."""
    try:
        sched = parse_schedule(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'프레임:밝기배수' 쌍을 쉼표로 이어야 합니다 (예: 200:0.6): {text!r}")
    if any(f < 0 or g < 0 for f, g in sched):
        raise argparse.ArgumentTypeError(f"프레임과 밝기 배수는 0 이상이어야 합니다: {text!r}")
    return sched


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="배경 차분 + 거리 기반 Tracker + 특징점 매칭")
    p.add_argument("--source", default="0", help="비디오 파일 경로 또는 웹캠 번호(0)")
    p.add_argument("--target", nargs="*", default=None, help="재인식할 물체 이미지 (1장, 여러 장이면 여러 각도 등록)")
    p.add_argument("--feature", choices=["orb", "sift"], default=None)
    p.add_argument("--bg", choices=["mog2", "absdiff"], default=None, help="배경 차분 방법")
    p.add_argument("--lr", type=float, default=None, help="배경 학습률")
    p.add_argument("--min-area", type=int, default=None)
    p.add_argument("--open", type=int, default=None, help="열림 커널 크기")
    p.add_argument("--close", type=int, default=None, help="닫힘 커널 크기")
    p.add_argument("--metric", choices=["distance", "iou"], default=None)
    p.add_argument("--matcher", choices=["greedy", "hungarian"], default=None)
    p.add_argument("--max-distance", type=float, default=None)
    p.add_argument("--max-disappeared", type=int, default=None)
    p.add_argument("--kalman", action="store_true", help="칼만 필터 예측 사용")
    p.add_argument("--zone", type=zone_arg, default=None, help="침입 구역 x,y,w,h (마우스로도 지정 가능)")
    p.add_argument("--zone-log", default=str(ROOT / "outputs" / "intrusion_log.csv"))
    p.add_argument("--light", type=light_arg, default=None, help='조명 급변 흉내: "프레임:밝기배수,..." 예) "200:0.6,400:1.0"')
    p.add_argument("--snapshot-dir", default=str(ROOT / "outputs" / "snapshots"))
    p.add_argument("--save-video", default=None, help="화면 그대로 mp4로 저장")
    p.add_argument("--max-frames", type=int, default=None, help="이 프레임 수만큼 읽고 끝낸다 (0이면 읽지 않음)")
    p.add_argument("--no-display", action="store_true", help="창 없이 실행 (자동 실험·검증용)")
    p.add_argument("--keys", type=keys_arg, default=None, help='화면 없이 키 입력 흉내: "30:s,60:p,90:p,120:q" (루프 회차:키)')
    p.add_argument("--realtime", action="store_true", help="파일을 원래 fps 속도로 재생")
    return p.parse_args(argv)


def build_config(a) -> AppConfig:
    cfg = AppConfig()
    for name, section, attr in [("bg", "motion", "method"), ("lr", "motion", "learning_rate"),
                                ("min_area", "motion", "min_area"), ("open", "motion", "open_kernel"),
                                ("close", "motion", "close_kernel"), ("metric", "tracker", "metric"),
                                ("matcher", "tracker", "matcher"), ("max_distance", "tracker", "max_distance"),
                                ("max_disappeared", "tracker", "max_disappeared"), ("feature", "feature", "method")]:
        v = getattr(a, name)
        if v is not None:
            setattr(getattr(cfg, section), attr, v)
    if a.kalman:
        cfg.tracker.use_kalman = True
    return cfg


def handle_key(key: int, state: dict) -> None:
    """키 하나를 처리한다. 화면 있는 실행과 --keys 실행이 같은 함수를 쓴다."""
    if key < 0:
        return
    ch = chr(key & 0xFF).lower()
    if ch == "q" or key == 27:
        state["quit"] = True
    elif ch == "p":
        state["paused"] = not state["paused"]
        print("일시정지" if state["paused"] else "재개")
    elif ch == "s":
        state["snapshot"] = True
    elif ch == "m":
        state["show_mask"] = not state["show_mask"]


def open_source(src: str) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(int(src)) if src.isdigit() else cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"영상을 열 수 없습니다: {src}")
    return cap


def run(argv=None) -> dict:
    a = parse_args(argv)
    cfg = build_config(a)
    cap = open_source(a.source)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    targets = None
    if a.target:
        targets = [cv2.imread(t) for t in a.target]
        if any(t is None for t in targets):
            raise SystemExit(f"타깃 이미지를 읽을 수 없습니다: {a.target}")
    analyzer = VideoAnalyzer(cfg, targets)
    zone = IntrusionZone(a.zone_log, a.zone)
    schedule = a.light or []
    scripted = a.keys or {}

    if not a.no_display:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(WINDOW, zone.on_mouse)

    state = {"quit": False, "paused": False, "snapshot": False, "show_mask": False}
    writer = None
    fps = 0.0
    frame_index = -1
    tick = -1
    frame = annotated = result = None
    snapshots, paused_ticks, detected_frames = [], 0, 0
    t_prev = time.perf_counter()

    while not state["quit"]:
        if a.max_frames is not None and frame_index + 1 >= a.max_frames:
            break
        tick += 1
        if not state["paused"] or frame is None:
            ok, frame = cap.read()
            if not ok:
                break
            frame_index += 1
            frame = apply_lighting(frame, gain_at(schedule, frame_index))
            result = analyzer.step(frame)
            zone.check(result.tracks, frame_index)
            if result.match is not None and result.match.detected:
                detected_frames += 1
            now = time.perf_counter()
            inst = 1.0 / max(now - t_prev, 1e-6)
            fps = inst if fps == 0 else 0.9 * fps + 0.1 * inst     # 지수 이동 평균으로 흔들림 줄이기
            t_prev = now
        else:
            paused_ticks += 1
            t_prev = time.perf_counter()

        annotated = draw(frame, result, fps, zone, state["paused"], frame_index, state["show_mask"])

        if a.save_video and writer is None:
            Path(a.save_video).parent.mkdir(parents=True, exist_ok=True)
            h, w = annotated.shape[:2]
            writer = cv2.VideoWriter(a.save_video, cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (w, h))
        if writer is not None and not state["paused"]:
            writer.write(annotated)

        if a.no_display:
            key = scripted.get(tick, -1)
        else:
            cv2.imshow(WINDOW, annotated)
            delay = max(1, int(1000 / src_fps)) if a.realtime else 1
            key = cv2.waitKey(30 if state["paused"] else delay)
            if key < 0 and tick in scripted:
                key = scripted[tick]
        handle_key(key, state)

        if state["snapshot"]:
            state["snapshot"] = False
            out = Path(a.snapshot_dir) / f"snapshot_{frame_index:05d}.png"
            n = 1
            while out.exists() and str(out) in snapshots:     # 일시정지 중 같은 프레임을 또 저장하면 _1, _2를 붙인다
                out = Path(a.snapshot_dir) / f"snapshot_{frame_index:05d}_{n}.png"
                n += 1
            out.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out), annotated)
            snapshots.append(str(out))
            print(f"스냅샷 저장: {out}")

    cap.release()
    if writer is not None:
        writer.release()
    if not a.no_display:
        cv2.destroyAllWindows()

    summary = {
        "frames": frame_index + 1, "ticks": tick + 1, "paused_ticks": paused_ticks,
        "quit_by_key": state["quit"], "snapshots": snapshots, "ids_issued": analyzer.tracker.next_id - 1,
        "intrusions": len(zone.events), "target_detected_frames": detected_frames, "final_fps": round(fps, 1),
    }
    print("요약:", summary)
    return summary


if __name__ == "__main__":
    run()
