"""CAVIAR 공개 데이터셋(INRIA 로비 세트)의 테스트 영상·정답 XML과, 특징점 매칭용 OpenCV 예제 이미지를 받는다.

사용법:  uv run python scripts/download_data.py            (전부)
         uv run python scripts/download_data.py Walk1      (영상 일부만 + 예제 이미지)
결과:    data/caviar/<영상명>/<영상명>.mpg, <정답>.xml
         data/target/box.png, box_in_scene.png  (OpenCV samples/data, Apache 2.0)

출처: EC Funded CAVIAR project/IST 2001 37540, https://homepages.inf.ed.ac.uk/rbf/CAVIARDATA1/
라이선스: CC BY-SA (데이터셋 페이지 표기)
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

BASE = "https://homepages.inf.ed.ac.uk/rbf/CAVIARDATA1"
ROOT = Path(__file__).resolve().parent.parent / "data" / "caviar"

# (영상 폴더 이름, 정답 XML 파일 이름)
VIDEOS = [
    ("Walk1", "wk1gt.xml"),
    ("Walk2", "wk2gt.xml"),
    ("Walk3", "wk3gt.xml"),
    ("Browse1", "br1gt.xml"),
    ("Browse2", "br2gt.xml"),
    ("Browse3", "br3gt.xml"),
    ("Browse4", "br4gt.xml"),
    ("Browse_WhileWaiting1", "bww1gt.xml"),
    ("Browse_WhileWaiting2", "bww2gt.xml"),
    ("Meet_WalkTogether1", "mwt1gt.xml"),
    ("Meet_WalkTogether2", "mwt2gt.xml"),
    ("Meet_WalkSplit", "mws1gt.xml"),
    ("Meet_Split_3rdGuy", "ms3ggt.xml"),
    ("Meet_Crowd", "mc1gt.xml"),
    ("Fight_Chase", "fcgt.xml"),
    ("Fight_RunAway1", "fra1gt.xml"),
    ("Fight_RunAway2", "fra2gt.xml"),
    ("LeftBag", "lb1gt.xml"),
    ("LeftBox", "lbgt.xml"),
]


TARGET_DIR = ROOT.parent / "target"
OPENCV_SAMPLES = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data"
TARGET_IMAGES = ["box.png", "box_in_scene.png"]


def fetch(url: str, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 0:
        print(f"  있음  {dst.relative_to(ROOT.parent.parent)}")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 16):
            f.write(chunk)
    tmp.rename(dst)
    print(f"  받음  {dst.relative_to(ROOT.parent.parent)} ({dst.stat().st_size / 1e6:.1f} MB)")


def main() -> int:
    names = sys.argv[1:] or [v for v, _ in VIDEOS]
    for name, gt in VIDEOS:
        if name not in names:
            continue
        print(name)
        fetch(f"{BASE}/{name}/{name}.mpg", ROOT / name / f"{name}.mpg")
        fetch(f"{BASE}/{name}/{gt}", ROOT / name / gt)
    print("target (OpenCV 예제 이미지)")
    for img in TARGET_IMAGES:
        fetch(f"{OPENCV_SAMPLES}/{img}", TARGET_DIR / img)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
