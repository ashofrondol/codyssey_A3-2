"""애플리케이션 동작 확인: TARGET DETECTED 구간별 검출률, 키 입력(q/s/p), 침입 감지 구역, FPS.

1. 시연 영상(scripts/make_target_video.py)에서 프레임마다 타깃을 찾았는지 세어 조건 구간별 검출률을 낸다.
2. main.py를 화면 없이(--no-display) 돌리고 --keys로 s(저장), p(일시정지), p(재개), q(종료)를 넣어
   화면 있는 실행과 같은 키 처리 코드가 기대대로 동작하는지 확인한다.
3. Meet_WalkSplit에 침입 구역을 지정해 경고와 로그가 남는지 확인한다.

실행: uv run python experiments/exp_app_demo.py   (결과: logs/exp_app_demo.log, logs/intrusion_demo.csv, figures/app_*.png)
"""
from __future__ import annotations

import csv
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import main as app  # noqa: E402
from config import AppConfig, FeatureConfig  # noqa: E402
from pipeline import VideoAnalyzer  # noqa: E402

DEMO = ROOT / "data" / "target" / "target_demo.mp4"
LABELS = ROOT / "data" / "target" / "target_demo_labels.csv"
TARGET = ROOT / "data" / "target" / "box.png"
WALK = ROOT / "data" / "caviar" / "Meet_WalkSplit" / "Meet_WalkSplit.mpg"
ZONE = "150,100,80,60"


def main() -> None:
    if not DEMO.exists():
        raise SystemExit("먼저 uv run python scripts/make_target_video.py 를 실행하세요.")
    log: list[str] = []

    def p(line: str = "") -> None:
        print(line, flush=True)
        log.append(line)

    labels = {int(r["frame"]): r["condition"] for r in csv.DictReader(open(LABELS))}
    target = cv2.imread(str(TARGET))

    # ------------------------------------------------------------ 1. 구간별 TARGET DETECTED 비율
    p("== 시연 영상 구간별 TARGET DETECTED 비율 ==")
    for method in ("orb", "sift"):
        cfg = AppConfig(feature=FeatureConfig(method=method))
        an = VideoAnalyzer(cfg, [target])
        cap = cv2.VideoCapture(str(DEMO))
        hit, n, ids = defaultdict(int), defaultdict(int), defaultdict(set)
        t0 = time.perf_counter()
        i = -1
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            i += 1
            r = an.step(frame)
            cond = labels[i]
            n[cond] += 1
            hit[cond] += r.match.detected
            for t in r.tracks:
                ids[cond].add(t.tid)
        sec = time.perf_counter() - t0
        p(f"\n[{method.upper()}] 처리 속도 {(i + 1) / sec:.1f} 프레임/초 (640x480, 배경 차분+추적+매칭, 화면 출력 제외)")
        p("구간 | 프레임 | TARGET DETECTED | 비율 | 그 구간에 보인 추적 ID")
        seen = []
        for cond in labels.values():
            if cond in seen:
                continue
            seen.append(cond)
            p(f"{cond} | {n[cond]} | {hit[cond]} | {hit[cond] / n[cond] * 100:.0f}% | {sorted(ids[cond]) or '-'}")

    # ------------------------------------------------------------ 2. 키 입력 (main.py 그대로)
    p("\n== 키 입력 확인: main.py --no-display --keys \"60:s,120:p,150:p,200:s,280:q\" ==")
    snap_dir = ROOT / "outputs" / "snapshots_demo"
    shutil.rmtree(snap_dir, ignore_errors=True)
    s = app.run(["--source", str(DEMO), "--target", str(TARGET), "--no-display",
                 "--keys", "60:s,120:p,150:p,200:s,280:q", "--snapshot-dir", str(snap_dir),
                 "--save-video", str(ROOT / "outputs" / "target_demo_annotated.mp4")])
    p(f"읽은 프레임 {s['frames']} / 루프 회차 {s['ticks']} / 일시정지 동안 멈춘 회차 {s['paused_ticks']} / "
      f"q로 종료 {s['quit_by_key']} / 스냅샷 {len(s['snapshots'])}장 / TARGET DETECTED 프레임 {s['target_detected_frames']}")
    p("기대: 일시정지 120~149회차(30회) 동안 프레임이 늘지 않으므로 280회차에 q를 누르면 읽은 프레임은 280 - 30 + 1 = 251")
    for i, path in enumerate(s["snapshots"]):
        shutil.copy(path, ROOT / "figures" / f"app_snapshot_{i + 1}.png")

    # ------------------------------------------------------------ 3. 침입 감지 구역
    p(f"\n== 침입 감지 구역: Meet_WalkSplit, 구역 x,y,w,h = {ZONE} ==")
    zone_log = ROOT / "logs" / "intrusion_demo.csv"
    zone_log.unlink(missing_ok=True)
    s = app.run(["--source", str(WALK), "--no-display", "--zone", ZONE, "--zone-log", str(zone_log)])
    rows = list(csv.DictReader(open(zone_log))) if zone_log.exists() else []
    p(f"침입 이벤트 {len(rows)}건 (로그: logs/intrusion_demo.csv)")
    for r in rows:
        p(f"  frame {r['frame']}: ID {r['id']} 중심 ({r['cx']}, {r['cy']})")
    if rows:   # 첫 침입 2프레임 뒤 화면을 저장
        tick = int(rows[0]["frame"]) + 2
        snap_dir = ROOT / "outputs" / "snapshots_zone"
        shutil.rmtree(snap_dir, ignore_errors=True)
        tmp_log = ROOT / "outputs" / "zone_tmp.csv"
        tmp_log.unlink(missing_ok=True)          # 실행할 때마다 줄이 쌓이지 않게 지우고 시작
        s2 = app.run(["--source", str(WALK), "--no-display", "--zone", ZONE, "--zone-log", str(tmp_log),
                      "--keys", f"{tick}:s,{tick + 1}:q", "--snapshot-dir", str(snap_dir)])
        shutil.copy(s2["snapshots"][0], ROOT / "figures" / "app_intrusion.png")
    p(f"\nCAVIAR 384x288 화면 없이 돌린 FPS(지수 이동 평균, 마지막 값): {s['final_fps']}")

    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "logs" / "exp_app_demo.log").write_text("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
