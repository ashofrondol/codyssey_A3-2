"""계보 그림 두 장: 이 과제가 쓰는 기술이 연구 흐름의 어디쯤에 있는지 보여 준다.

    uv run python experiments/exp_lineage.py     # 몇 초. figures/mot_lineage.png, figures/feature_lineage.png,
                                                 # logs/exp_lineage.log

1. 다중 객체 추적 계보 (감지 → 연결 → 평가)
2. 특징점 매칭 계보 (점 찾기 → 점 설명 → 짝짓기와 검증)

영상이나 앱 코드는 쓰지 않는다. 아래 NODES(방법, 연도, 갈래)와 EDGES(무엇이 무엇을 이었나)를 그림으로 옮길 뿐이다.
연도는 README "계보" 절에 적은 원문(또는 원문의 참고 문헌 목록)에서 확인한 것만 넣었다. arXiv에 먼저 나온 논문은 arXiv 연도다.
가로축은 연도인데, 옛날은 방법이 드물어 좁게, 최근은 촘촘해서 넓게 그린다(1년 너비: 2000년 전 0.45칸, 2000~2012년 1.3칸, 그 뒤 3칸).
글상자가 겹치지 않도록 일부 상자는 가로 위치를 실제 연도에서 조금 옮겼다. 정확한 연도는 상자 글자에 있다.
이 과제가 쓰는 기술(used=True)은 굵은 글씨 + 강조 색으로 표시한다.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from plotting import pick_fonts, save, setup_korean  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Patch  # noqa: E402

ACCENT = "#C8442B"      # 이 과제가 쓰는 기술
ACCENT_BG = "#FBE3DC"
LANE_BG = ["#EEF3FA", "#EEF7EE", "#F7F2E8"]
BOX_BG = "#FFFFFF"
BOX_EDGE = "#8A8A8A"
TEXT = "#222222"
ARROW = "#6B6B6B"

LOG: list[str] = []


def p(line: str = "") -> None:
    print(line)
    LOG.append(line)


# --------------------------------------------------------------------------- 그림 1: 다중 객체 추적
MOT = dict(
    name="mot_lineage",
    title="다중 객체 추적 계보: 이 과제(굵은 글씨, 빨간 테두리)는 '배경 차분 감지 + 위치만으로 잇기' 단계에 있다",
    lanes=["(1) 감지: 무엇을 물체로 보나", "(2) 연결: 프레임 사이 같은 물체 잇기", "(3) 평가: 무엇을 세나"],
    rows=[2, 3, 2],
    lane_h=[2.6, 3.9, 2.6],
    year0=1947, year1=2024.5, ticks=[1950, 1960, 1980, 2000, 2005, 2010, 2015, 2020],
    # (키, 글자, 그릴 가로 위치(연도), 갈래, 줄, 이 과제가 쓰나)
    nodes=[
        ("sg", "Stauffer & Grimson\n1999\n혼합 가우시안 배경", 1998, 0, 0, True),
        ("mog2", "MOG2 (Zivkovic)\n2004·2006\n성분 수 자동", 2004.5, 0, 1, True),
        ("frcnn", "Faster R-CNN\n2015\n학습된 검출기 (SORT가 씀)", 2015, 0, 0, False),
        ("yolox", "YOLOX\n2021\n학습된 검출기 (ByteTrack이 씀)", 2021.5, 0, 1, False),
        ("kuhn", "Kuhn\n1955\nHungarian 할당", 1955, 1, 0, True),
        ("kalman", "Kalman\n1960\n예측 + 보정", 1960, 1, 2, True),
        ("mil", "MIL (Babenko 외)\n2009\n단일 물체 추적 (비교에만 씀)", 2009, 1, 2, False),
        ("sort", "SORT\n2016\n칼만 + IoU + Hungarian\n(보너스 1·3·4의 원형)", 2016, 1, 1, True),
        ("deepsort", "DeepSORT\n2017\n+ 외형(Re-ID) 특징", 2017, 1, 0, False),
        ("tracktor", "Tracktor\n2019\n검출기 회귀로 다음 위치", 2019, 1, 2, False),
        ("fairmot", "FairMOT\n2020\n검출 + 외형 한 신경망", 2020, 1, 0, False),
        ("bytetrack", "ByteTrack\n2021\n낮은 점수 상자도 잇기", 2021.5, 1, 1, False),
        ("motr", "MOTR\n2021\n트랜스포머, 짝짓기 없이", 2021.8, 1, 2, False),
        ("ocsort", "OC-SORT\n2022\n가림 뒤 칼만 오차 보정", 2023.2, 1, 0, False),
        ("clear", "CLEAR MOT\n2008\nID Switch, MOTA", 2008, 2, 0, True),
        ("mot16", "MOT16 벤치마크\n2016\nMOTA로 순위", 2015, 2, 1, False),
        ("idf1", "IDF1 (Ristani 외)\n2016\nID를 얼마나 오래 맞혔나", 2017, 2, 0, False),
        ("hota", "HOTA (Luiten 외)\n2020\n감지와 연결을 고르게", 2020.5, 2, 1, False),
    ],
    # (앞, 뒤, 짧은 설명, 실선=직접 이어짐 / 점선=생각이 이어짐)
    edges=[
        ("sg", "mog2", "", True),
        ("mog2", "frcnn", "배경 빼기 → 사람 모양 학습", False),
        ("frcnn", "yolox", "", True),
        ("kuhn", "sort", "", False),
        ("kalman", "sort", "", False),
        ("frcnn", "sort", "", False),
        ("sort", "deepsort", "", True),
        ("deepsort", "fairmot", "", False),
        ("sort", "bytetrack", "", True),
        ("yolox", "bytetrack", "", False),
        ("sort", "ocsort", "", True),
        ("clear", "mot16", "", True),
        ("mot16", "hota", "", True),
        ("idf1", "hota", "", True),
    ],
)

# --------------------------------------------------------------------------- 그림 2: 특징점 매칭
FEAT = dict(
    name="feature_lineage",
    title="특징점 매칭 계보: 이 과제(굵은 글씨, 빨간 테두리)는 '사람이 설계한 점 + 기술자 + RANSAC' 단계에 있다",
    lanes=["(1) 점 찾기 (검출기)", "(2) 점 설명 (기술자)", "(3) 짝짓기와 검증"],
    rows=[2, 2, 2],
    lane_h=[2.6, 2.6, 2.6],
    year0=1976, year1=2024.5, ticks=[1980, 1990, 2000, 2005, 2010, 2015, 2020],
    nodes=[
        ("moravec", "Moravec\n1980\n창을 밀어 밝기 변화", 1981, 0, 0, False),
        ("harris", "Harris & Stephens\n1988\n모서리 점수 R\n(ORB가 점 순위에 씀)", 1989, 0, 1, True),
        ("fast", "FAST (Rosten & Drummond)\n2006\n원 16픽셀 밝기 비교\n(ORB의 점 찾기)", 2005.5, 0, 0, True),
        ("superpoint", "SuperPoint\n2017\n점 + 기술자를 한 신경망이", 2017.8, 0, 1, False),
        ("sift", "SIFT (Lowe)\n2004\n기울기 방향 히스토그램", 2004, 1, 0, True),
        ("brief", "BRIEF\n2010\n0/1 밝기 비교, 해밍 거리", 2009.5, 1, 1, False),
        ("orb", "ORB (Rublee 외)\n2011\nFAST + 방향 + BRIEF", 2011.5, 1, 0, True),
        ("lift", "LIFT\n2016\n학습된 기술자", 2015.5, 1, 1, False),
        ("ransac", "RANSAC (Fischler & Bolles)\n1981\n맞는 짝만 남기기", 1984, 2, 0, True),
        ("ratio", "비율 검사 (Lowe)\n2004\n1등 / 2등 거리", 2004, 2, 1, True),
        ("superglue", "SuperGlue\n2019\n그래프 신경망 짝짓기", 2019, 2, 0, False),
        ("loftr", "LoFTR\n2021\n점 찾기 없이 트랜스포머", 2021, 2, 1, False),
        ("lightglue", "LightGlue\n2023\n더 빠른 SuperGlue", 2023, 2, 0, False),
    ],
    edges=[
        ("moravec", "harris", "", True),
        ("harris", "fast", "", False),
        ("fast", "orb", "", True),
        ("harris", "orb", "", True),
        ("brief", "orb", "", True),
        ("sift", "orb", "", False),
        ("sift", "ratio", "", True),
        ("lift", "superpoint", "", False),
        ("superpoint", "superglue", "", True),
        ("ratio", "superglue", "손 규칙 → 학습", False),
        ("superglue", "lightglue", "", True),
        ("superglue", "loftr", "", False),
    ],
)


def make_xpos(spec):
    """1년의 너비: 2000년 전 0.45칸, 2000~2012년 1.3칸, 2012년 후 3칸."""
    def xpos(year: float) -> float:
        a = 0.45 * (min(year, 2000) - spec["year0"])
        b = 1.3 * (min(max(year, 2000), 2012) - 2000)
        c = 3.0 * (max(year, 2012) - 2012)
        return a + b + c
    return xpos


def edge_point(ax, text, p_from, p_to):
    """p_from(글상자 가운데)에서 p_to 쪽으로 그은 직선이 글상자 테두리와 만나는 점(데이터 좌표)."""
    inv = ax.transData.inverted()
    (bx0, by0), (bx1, by1) = inv.transform(text.get_bbox_patch().get_window_extent())
    hw, hh = (bx1 - bx0) / 2, (by1 - by0) / 2
    dx, dy = p_to[0] - p_from[0], p_to[1] - p_from[1]
    t = min(hw / abs(dx) if dx else float("inf"), hh / abs(dy) if dy else float("inf"))
    return p_from[0] + dx * t, p_from[1] + dy * t


def draw(spec) -> None:
    xpos = make_xpos(spec)
    lane_top, top = [], 0.0
    for h in spec["lane_h"]:
        lane_top.append(top)
        top -= h + 0.25

    def ypos(lane: int, row: int) -> float:
        return lane_top[lane] - spec["lane_h"][lane] * (row + 0.55) / spec["rows"][lane] - 0.1

    fig, ax = plt.subplots(figsize=(21, 10.5))
    x0, x1 = xpos(spec["year0"]), xpos(spec["year1"])
    for i, name in enumerate(spec["lanes"]):
        t, h = lane_top[i], spec["lane_h"][i]
        ax.add_patch(plt.Rectangle((x0, t - h), x1 - x0, h, color=LANE_BG[i], zorder=0, lw=0))
        ax.text(x0 + 0.3, t - 0.12, name, fontsize=13, fontweight="bold", va="top", ha="left", color=TEXT)

    for tk in spec["ticks"]:
        ax.axvline(xpos(tk), color="#CFCFCF", lw=0.8, zorder=0.5, ls=(0, (2, 3)))
    ax.set_xticks([xpos(tk) for tk in spec["ticks"]], [str(tk) for tk in spec["ticks"]], fontsize=11)
    bottom = lane_top[-1] - spec["lane_h"][-1]
    ax.text(xpos(2000) + 0.2, bottom - 0.1, "← 2000년부터 1년 너비 약 3배", fontsize=9.5, color="#666666", va="top")
    ax.text(xpos(2012) + 0.2, bottom - 0.1, "← 2012년부터 약 7배", fontsize=9.5, color="#666666", va="top")

    texts = {}
    p(f"\n== {spec['name']} ==")
    for key, label, year, lane, row, used in spec["nodes"]:
        tx = ax.text(xpos(year), ypos(lane, row), label, ha="center", va="center", fontsize=10 if used else 9.5,
                     fontweight=800 if used else "normal", color=ACCENT if used else TEXT, zorder=3,
                     linespacing=1.2,
                     bbox=dict(boxstyle="round,pad=0.35", fc=ACCENT_BG if used else BOX_BG,
                               ec=ACCENT if used else BOX_EDGE, lw=2.2 if used else 0.9))
        texts[key] = tx
        first = label.splitlines()[0]
        p(f"  갈래{lane + 1}  {'[이 과제]' if used else '         '}  {first} ({label.splitlines()[1]})")

    ax.set_xlim(x0, x1)
    ax.set_ylim(bottom - 0.45, 0.15)
    ax.set_yticks([])
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.set_title(spec["title"], fontsize=15, pad=12)

    fig.tight_layout()
    fig.canvas.draw()  # 글상자 크기를 먼저 정해야 화살표가 상자 가장자리에서 멈춘다
    p("  계보 화살표")
    for a, b, note, solid in spec["edges"]:
        ta, tb = texts[a], texts[b]
        pa, pb = ta.get_position(), tb.get_position()
        bend = 0.1 if abs(pb[0] - pa[0]) < 25 else 0.0   # 먼 연결은 곧게 그어 가운데 상자를 피한다
        rad = 0.0 if abs(pa[1] - pb[1]) < 0.01 else (bend if pb[1] > pa[1] else -bend)
        sa, sb = edge_point(ax, ta, pa, pb), edge_point(ax, tb, pb, pa)
        ax.add_patch(FancyArrowPatch(sa, sb, shrinkA=2, shrinkB=2, arrowstyle="-|>", mutation_scale=15,
                                     color=ARROW, lw=1.2, ls="-" if solid else (0, (4, 3)),
                                     connectionstyle=f"arc3,rad={rad}", zorder=2))
        if note:
            mx, my = (sa[0] + sb[0]) / 2, (sa[1] + sb[1]) / 2
            ax.text(mx, my, note, fontsize=9, color="#444444", ha="center", va="center", zorder=2.5,
                    bbox=dict(boxstyle="round,pad=0.15", fc="#FFFFFF", ec="none", alpha=0.9))
        p(f"    {a} -> {b}  {'실선' if solid else '점선'}  {note}")

    handles = [
        Patch(fc=ACCENT_BG, ec=ACCENT, lw=2.2, label="이 과제가 쓰는 기술 (굵은 글씨)"),
        Patch(fc=BOX_BG, ec=BOX_EDGE, lw=0.9, label="이 과제가 쓰지 않는 방법"),
        Line2D([], [], color=ARROW, lw=1.2, label="직접 이어짐 (앞 방법을 고치거나 넓힘)"),
        Line2D([], [], color=ARROW, lw=1.2, ls=(0, (4, 3)), label="생각이 이어짐 (부품·문제의식을 물려받음)"),
    ]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, -0.05), ncol=4, fontsize=10.5,
              frameon=False)
    save(fig, ROOT / "figures" / f"{spec['name']}.png")


def main() -> None:
    setup_korean()
    # AppleGothic에는 굵은 글꼴이 없어 Apple SD Gothic Neo를 먼저 쓴다
    plt.rcParams["font.family"] = pick_fonts("Apple SD Gothic Neo", "AppleGothic", "NanumGothic")
    p("계보 그림 (연도와 이름은 README '계보' 절의 원문 확인 결과를 옮긴 것)")
    draw(MOT)
    draw(FEAT)
    (ROOT / "logs" / "exp_lineage.log").write_text("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
