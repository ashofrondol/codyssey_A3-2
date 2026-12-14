"""추적 성능 측정 (보고서 ①, ④)과 보너스 1·3·4 비교.

1. CAVIAR 정답에서 명세 표의 장면을 규칙으로 고른다 (src/events.py):
   단일 객체 이동 10, 두 객체 겹침 10, 객체 일시 정지 5, 조명 변화 5
2. 기본 설정(중심점 거리 + Greedy, config.py 기본값)으로 영상을 처음부터 돌려 트랙을 얻는다.
3. 장면마다 명세 기준으로 ID Switch와 추적 실패를 센다 (src/evaluate.py).
4. 같은 장면에서 매칭 방법(Greedy/Hungarian, 거리/IoU, 칼만)과 "규칙 추가"·재식별(re-ID) 시도를 비교한다.

실행: uv run python experiments/exp_tracking.py   (결과: logs/exp_tracking.log, results/*.csv, figures/*.png)
"""
from __future__ import annotations

import copy
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from config import AppConfig  # noqa: E402
from evaluate import (count_failures, count_id_switches, keep_rate, load_gt, match_frame,  # noqa: E402
                      run_tracking, timeline, video_paths)
from events import Event, overlap_events, pause_events, pick, single_events  # noqa: E402

# 영상 순서: 장면을 번갈아 뽑을 때 이 순서를 따른다. 필수 시나리오(두 객체 겹침) 영상을 앞에 둔다.
VIDEO_ORDER = ["Meet_WalkSplit", "Meet_Split_3rdGuy", "Meet_WalkTogether2", "Fight_RunAway1", "Fight_RunAway2",
               "Walk1", "Walk2", "Walk3", "Browse1", "Browse2", "Browse3", "Browse4", "Browse_WhileWaiting1",
               "Browse_WhileWaiting2", "Fight_Chase", "LeftBag", "LeftBox", "Meet_Crowd", "Meet_WalkTogether1"]
LIGHT_GAINS = [0.5, 1.6, 0.5, 1.6, 0.5]     # 조명 변화 5회: 어둡게(소등) / 밝게(점등)를 번갈아
LIGHT_AT = 25                                # 측정 구간 시작 25프레임 뒤에 밝기를 바꾼다
CONDITION_KO = {"single": "단일 객체 이동", "overlap": "두 객체 겹침", "pause": "객체 일시 정지", "lighting": "조명 변화"}

_GT_CACHE: dict = {}


def gt_of(video: str):
    if video not in _GT_CACHE:
        _GT_CACHE[video] = load_gt(video_paths(video)[1])
    return _GT_CACHE[video]


def build_events() -> list[Event]:
    singles, overlaps, pauses = {}, {}, {}
    for v in VIDEO_ORDER:
        gt = gt_of(v)
        singles[v] = single_events(v, gt)
        overlaps[v] = overlap_events(v, gt)
        pauses[v] = pause_events(v, gt)
    ev_single = pick(singles, 10)
    ev_overlap = pick(overlaps, 10)
    ev_pause = pick(pauses, 5)
    # 조명 변화: 단일 이동 규칙을 만족하고 길이가 100프레임 이상인 장면을 영상마다 번갈아 5개 골라,
    # 그 장면 중간에 밝기 변화를 넣는다. 같은 장면을 조명 변화 없이 돌린 결과와 바로 비교할 수 있다.
    long_by_video = {v: sorted((e for e in singles[v] if e.f1 - e.f0 + 1 >= 100), key=lambda e: e not in ev_single)
                     for v in VIDEO_ORDER}
    ev_light = []
    for base, gain in zip(pick(long_by_video, 5), LIGHT_GAINS):
        at = base.f0 + LIGHT_AT
        ev_light.append(Event(base.video, "lighting", base.f0, base.f1, base.persons,
                              note=f"{at}프레임부터 밝기 x{gain}", light=[(at, gain)]))
    return ev_single + ev_overlap + ev_pause + ev_light


def _job(args):
    video, light, cfg = args
    return (video, tuple(light)), run_tracking(video_paths(video)[0], cfg, light=list(light) or None)


def run_all(events: list[Event], cfg: AppConfig) -> dict:
    """장면에 필요한 (영상, 조명 일정) 조합을 병렬로 한 번씩만 돌린다."""
    jobs = {(e.video, tuple(e.light)) for e in events}
    jobs |= {(e.video, ()) for e in events if e.light}       # 조명 장면은 "변화 없음" 비교용으로도 돌린다
    jobs = sorted(jobs)
    with ProcessPoolExecutor() as ex:
        return dict(ex.map(_job, [(v, light, cfg) for v, light in jobs]))


def score_event(e: Event, out) -> dict:
    gt = gt_of(e.video)
    sw_total, fail_total, occ_total, occ_missed, memo, keeps, missed, frames = 0, 0, 0, 0, [], [], 0, 0
    seqs = []                                 # 사람마다 ID가 바뀐 순서
    for gid in e.persons:
        tl = timeline(gt, out, gid, e.f0, e.f1)
        n_sw, sw = count_id_switches(tl.ids)
        n_fail, occ, occ_m = count_failures(tl)
        sw_total += n_sw
        fail_total += n_fail
        occ_total += occ
        occ_missed += occ_m
        keeps.append(keep_rate(tl))
        missed += sum(v is None for v, o in zip(tl.ids, tl.occluded) if not o)
        frames += sum(not o for o in tl.occluded)
        ids = [v for v in tl.ids if v is not None]
        first = ids[0] if ids else None
        seqs.append([first] + [b for _, b in sw] if first is not None else [])
        desc = f"사람{gid}: ID {first}" if first is not None else f"사람{gid}: ID 없음"
        if sw:
            desc += " → " + " → ".join(str(b) for _, b in sw)
        memo.append(desc)
    if occ_total:
        memo.append(f"50% 이상 가림 {occ_total}프레임은 실패에서 제외(그중 미검출 {occ_missed})")
    if e.note:
        memo.append(e.note)
    # 서로 바뀜(swap): 한 사람의 처음 ID가 나중에 다른 사람에게 붙었다
    swapped = any(a and b and a[0] in b[1:] for a in seqs for b in seqs if a is not b)
    if swapped:
        memo.insert(0, "한 사람의 ID가 다른 사람에게 넘어감")
    return {"video": e.video, "condition": e.condition, "frames": f"{e.f0}-{e.f1}", "persons": e.persons,
            "swapped": swapped,
            "id_switch": sw_total, "failures": fail_total, "keep_rate": float(np.nanmean(keeps)),
            "miss_ratio": missed / frames if frames else float("nan"), "memo": "; ".join(memo)}


def summarize(rows: list[dict]) -> dict:
    out = {}
    for cond in CONDITION_KO:
        rs = [r for r in rows if r["condition"] == cond]
        if not rs:
            continue
        out[cond] = {
            "tests": len(rs),
            "id_switch": sum(r["id_switch"] for r in rs),
            "failures": sum(r["failures"] for r in rs),
            "failed_tests": sum(r["id_switch"] > 0 or r["failures"] > 0 for r in rs),
            "swapped_tests": sum(r["swapped"] for r in rs),
            "keep_rate": float(np.mean([r["keep_rate"] for r in rs])),
            "miss_ratio": float(np.mean([r["miss_ratio"] for r in rs])),
        }
    return out


def variant(base: AppConfig, motion: dict | None = None, **kw) -> AppConfig:
    c = copy.deepcopy(base)
    for k, v in kw.items():
        setattr(c.tracker, k, v)
    for k, v in (motion or {}).items():
        setattr(c.motion, k, v)
    return c


def main() -> None:
    log: list[str] = []

    def p(line: str = "") -> None:
        print(line, flush=True)
        log.append(line)

    base = AppConfig()
    events = build_events()
    p("== 측정 설정 ==")
    p(f"배경 차분: {base.motion}")
    p(f"Tracker:   {base.tracker}")
    p(f"장면 수: " + ", ".join(f"{CONDITION_KO[c]} {sum(e.condition == c for e in events)}" for c in CONDITION_KO))

    # ------------------------------------------------------------ 1. 기본 설정 측정 (명세 표)
    outs = run_all(events, base)
    rows = [score_event(e, outs[(e.video, tuple(e.light))]) for e in events]
    p("\n== 기록 (영상명 - 조건 - 프레임 범위 - ID Switch 수 - 실패 수 - 관찰 메모) ==")
    for r in rows:
        p(f"{r['video']} | {CONDITION_KO[r['condition']]} | {r['frames']} | {r['id_switch']} | {r['failures']} | "
          f"유지율 {r['keep_rate'] * 100:.0f}% | {r['memo']}")
    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results" / "tracking_records.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["영상명", "조건", "프레임 범위", "ID Switch 수", "실패 수", "추적 유지율", "관찰 메모"])
        for r in rows:
            w.writerow([r["video"], CONDITION_KO[r["condition"]], r["frames"], r["id_switch"], r["failures"],
                        f"{r['keep_rate'] * 100:.1f}%", r["memo"]])

    summ = summarize(rows)
    p("\n== 조건별 요약 (기본 설정: 중심점 거리 + Greedy) ==")
    p("상황 | 테스트 | ID Switch | 추적 실패 | 실패한 테스트 | 실패율 | ID가 남에게 넘어간 테스트 | 평균 유지율 | 미검출 프레임 비율")
    for cond, s in summ.items():
        p(f"{CONDITION_KO[cond]} | {s['tests']} | {s['id_switch']} | {s['failures']} | {s['failed_tests']} | "
          f"{s['failed_tests'] / s['tests'] * 100:.0f}% | {s['swapped_tests']} | {s['keep_rate'] * 100:.1f}% | "
          f"{s['miss_ratio'] * 100:.1f}%")

    # 같은 장면, 조명 변화 없음 vs 있음
    light_rows = [r for r in rows if r["condition"] == "lighting"]
    plain = [score_event(Event(e.video, "single", e.f0, e.f1, e.persons), outs[(e.video, ())])
             for e in events if e.condition == "lighting"]
    if plain:
        p("\n== 조명 변화 전후 비교 (같은 장면) ==")
        for e, a, b in zip([e for e in events if e.condition == "lighting"], plain, light_rows):
            p(f"{e.video} {e.f0}-{e.f1} {e.note}: 변화 없음 IDSW {a['id_switch']} 실패 {a['failures']} 유지율 "
              f"{a['keep_rate'] * 100:.0f}%  →  변화 있음 IDSW {b['id_switch']} 실패 {b['failures']} 유지율 {b['keep_rate'] * 100:.0f}%")

    # ------------------------------------------------------------ 2. 매칭 방법 비교 (보너스 1, 3, 4)
    variants = [
        ("거리 + Greedy (기본)", base),
        ("거리 + Hungarian", variant(base, matcher="hungarian")),
        ("IoU + Greedy", variant(base, metric="iou")),
        ("IoU + Hungarian", variant(base, metric="iou", matcher="hungarian")),
        ("거리 + Greedy + 칼만", variant(base, use_kalman=True)),
        ("거리 + Hungarian + 칼만", variant(base, matcher="hungarian", use_kalman=True)),
        # 규칙 추가 시도 (보고서 ④)
        ("규칙: 거리 임계값 20px", variant(base, max_distance=20)),
        ("규칙: 거리 임계값 80px", variant(base, max_distance=80)),
        ("규칙: 사라짐 허용 5프레임", variant(base, max_disappeared=5)),
        ("규칙: 사라짐 허용 50프레임", variant(base, max_disappeared=50)),
        ("규칙: 넓이 변화 2배 제한", variant(base, size_gate=2.0)),
        ("규칙: 색 히스토그램 비용", variant(base, color_weight=30.0)),
        ("규칙 모두 (Hungarian+칼만+넓이+색)", variant(base, matcher="hungarian", use_kalman=True, size_gate=2.0,
                                               color_weight=30.0)),
        # 재식별(re-ID): 딥러닝 없이 색 히스토그램으로 지워진 ID를 되살린다
        ("re-ID: 실종자 명단 100프레임", variant(base, reid_frames=100)),
        ("re-ID + 겹칠 때 색 갱신 멈춤 + 색 비용", variant(base, reid_frames=100, freeze_on_overlap=True, color_weight=30.0)),
        ("re-ID + 갱신 멈춤 + 색 비용 + 칼만", variant(base, reid_frames=100, freeze_on_overlap=True, color_weight=30.0,
                                                 use_kalman=True)),
        # 조명 급변 대응 시도 (보고서 7절: CCTV 배치)
        ("조명 대응: 전경 50% 넘으면 학습률 0.3", variant(base, motion={"relearn_ratio": 0.5, "relearn_rate": 0.3})),
    ]
    p("\n== 매칭 방법·규칙 비교 (같은 30개 장면) ==")
    p("방법 | 겹침 IDSW | 겹침 실패율 | 겹침 유지율 | 조명 IDSW | 조명 실패 | 조명 유지율 | 전체 IDSW | 전체 추적 실패 | 전체 유지율 | 발급 ID 수")
    comp = []
    for name, cfg in variants:
        o = outs if cfg is base else run_all(events, cfg)
        rs = [score_event(e, o[(e.video, tuple(e.light))]) for e in events]
        s = summarize(rs)
        ov = s["overlap"]
        tot_sw = sum(r["id_switch"] for r in rs)
        tot_fail = sum(r["failures"] for r in rs)
        keep = float(np.mean([r["keep_rate"] for r in rs]))
        ids = sum(v.ids_issued for v in o.values())
        comp.append({"method": name, "overlap_idsw": ov["id_switch"], "overlap_fail_rate": ov["failed_tests"] / ov["tests"],
                     "overlap_keep": ov["keep_rate"], "lighting_keep": s["lighting"]["keep_rate"], "total_idsw": tot_sw, "total_fail": tot_fail,
                     "total_keep": keep, "ids_issued": ids,
                     **{f"{c}_idsw": s[c]["id_switch"] for c in s}, **{f"{c}_fail": s[c]["failures"] for c in s}})
        li = s["lighting"]
        p(f"{name} | {ov['id_switch']} | {ov['failed_tests'] / ov['tests'] * 100:.0f}% | {ov['keep_rate'] * 100:.1f}% | "
          f"{li['id_switch']} | {li['failures']} | {li['keep_rate'] * 100:.1f}% | "
          f"{tot_sw} | {tot_fail} | {keep * 100:.1f}% | {ids}")
    with open(ROOT / "results" / "tracking_methods.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(comp[0].keys()))
        w.writeheader()
        for row in comp:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})

    # ------------------------------------------------------------ 3. 그림: 성공 장면과 ID Switch 장면
    draw_examples(events, rows, base)

    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "logs" / "exp_tracking.log").write_text("\n".join(log) + "\n")


def draw_examples(events, rows, cfg) -> None:
    """성공한 단일 이동 장면 1개와 ID Switch가 난 겹침 장면 1개를 3장씩 보여 준다."""
    from overlay import draw
    from pipeline import VideoAnalyzer
    from plotting import save, setup_korean
    import matplotlib.pyplot as plt

    setup_korean()
    ok_single = next((e for e, r in zip(events, rows) if e.condition == "single" and r["id_switch"] == 0
                      and r["failures"] == 0), None)
    bad_overlap = next((e for e, r in zip(events, rows) if e.condition == "overlap" and r["swapped"]),
                       next((e for e, r in zip(events, rows) if e.condition == "overlap" and r["id_switch"] > 0), None))
    picks = [(e, t) for e, t in ((ok_single, "추적 성공: 단일 객체 이동"), (bad_overlap, "추적 실패: 두 객체 겹침 후 ID Switch"))
             if e is not None]
    fig, axes = plt.subplots(len(picks), 3, figsize=(15, 5.4 * len(picks)))
    axes = np.atleast_2d(axes)
    for row_axes, (e, title) in zip(axes, picks):
        if e.condition == "overlap":
            s, t = (int(x) for x in e.note.split()[1].split("-"))
            want = [max(e.f0, s - 10), (s + t) // 2, min(e.f1, t + 15)]
        else:
            want = [e.f0, (e.f0 + e.f1) // 2, e.f1]
        cap = cv2.VideoCapture(str(video_paths(e.video)[0]))
        an = VideoAnalyzer(copy.deepcopy(cfg))
        gt = gt_of(e.video)
        shots, gt_ids = {}, {}
        for i in range(max(want) + 1):
            ok, frame = cap.read()
            if not ok:
                break
            r = an.step(frame)
            if i in want:
                img = draw(frame, r, None, frame_index=i, show_help=False)
                m = match_frame(gt.get(i, []), [(t.tid, t.bbox) for t in r.tracks])
                for g in gt.get(i, []):
                    if g.gid in e.persons:
                        cv2.rectangle(img, (g.x, g.y), (g.x + g.w, g.y + g.h), (255, 200, 0), 1)
                # 정답 사람에게 붙은 ID는 그림 위가 아니라 제목에 적는다 (좁은 곳에서 글자가 포개지지 않게)
                gt_ids[i] = ", ".join(f"P{g.gid}→{'ID ' + str(m[g.gid]) if m[g.gid] else '없음'}"
                                      for g in gt.get(i, []) if g.gid in e.persons)
                shots[i] = img[:, :, ::-1]
        cap.release()
        # 대상 사람 주변만 확대해서 보여 준다
        boxes = [(g.x, g.y, g.x + g.w, g.y + g.h) for i in want for g in gt.get(i, []) if g.gid in e.persons]
        x0 = max(0, min(b[0] for b in boxes) - 40)
        y0 = max(0, min(b[1] for b in boxes) - 40)
        x1 = min(shots[want[0]].shape[1], max(b[2] for b in boxes) + 40)
        y1 = min(shots[want[0]].shape[0], max(b[3] for b in boxes) + 40)
        shots = {i: im[y0:y1, x0:x1] for i, im in shots.items()}
        labs = ("처음", "가운데", "끝") if e.condition != "overlap" else ("겹치기 전", "겹친 중", "겹친 후")
        for k, (ax, i, lab) in enumerate(zip(row_axes, want, labs)):
            ax.imshow(shots[i])
            ax.set_title((f"[{title}]\n" if k == 0 else "\n") + f"{e.video} {i}프레임 ({lab})\n정답: {gt_ids[i]}",
                         fontsize=10)
            ax.axis("off")
    fig.suptitle("초록 박스·ID: 내 Tracker / 하늘색 얇은 박스: CAVIAR 정답 사람 (제목의 P번호→ID) / 빨간 선: 궤적",
                 y=1.01)
    save(fig, ROOT / "figures" / "tracking_examples.png")


if __name__ == "__main__":
    main()
