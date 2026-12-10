"""배경 차분 실험 (할 일 2, 보고서 ③): 학습률, 모폴로지 커널, 그림자 판정, 면적 임계값.

측정 지표 (CAVIAR 정답과 비교, 배경 학습 40프레임 이후)
- 감지 재현율: 걷는 사람(정답 walking/running) 중 감지 박스와 짝지어진 비율
- 정지한 사람 재현율: 정답이 inactive(서 있음)인 사람 중 감지된 비율 → 배경에 흡수되는지 본다
- 오탐/프레임: 어떤 정답 박스와도 겹치지 않는 감지 수의 프레임당 평균 (잡음, 유령)
- 조각 수: 감지된 사람 한 명의 박스 안에 중심이 들어온 감지 개수 평균 (1이 이상적, 크면 몸이 쪼개짐)
- 합쳐짐: 감지 하나가 정답 2명 이상의 중심을 품은 비율 (겹침에서 ID Switch의 원인)

실행: uv run python experiments/exp_background.py   (결과: logs/exp_background.log, results/, figures/)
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
from evaluate import load_gt, match_frame, run_tracking, video_paths  # noqa: E402
from plotting import plain_log_axis, save, setup_korean  # noqa: E402

VIDEOS = ["Meet_WalkSplit", "Walk3", "Browse2", "Meet_Split_3rdGuy", "Browse4", "Fight_Chase"]
LEARNING_RATES = [0.0, 0.001, 0.005, 0.05, 0.3]
LIGHT_VIDEO, LIGHT_AT, LIGHT_GAIN = "Walk3", 300, 0.5
START = 40


def detection_metrics(video: str, out) -> dict:
    gt = load_gt(video_paths(video)[1])
    moving_hit = moving_n = still_hit = still_n = false_dets = n_frames = 0
    frag, merged, n_dets = [], 0, 0
    for f, gts in gt.items():
        if f < START or f not in out.detections:
            continue
        n_frames += 1
        dets = out.detections[f]
        n_dets += len(dets)
        m = match_frame(gts, [(j, b) for j, b in enumerate(dets)])
        for g in gts:
            if g.movement in ("walking", "running"):
                moving_n += 1
                moving_hit += m[g.gid] is not None
            elif g.movement == "inactive":
                still_n += 1
                still_hit += m[g.gid] is not None
        for b in dets:
            hits = [g for g in gts if min(g.x + g.w, b[0] + b[2]) > max(g.x, b[0]) and min(g.y + g.h, b[1] + b[3]) > max(g.y, b[1])]
            if not hits:
                false_dets += 1
            centers = [g for g in gts if b[0] <= g.center[0] <= b[0] + b[2] and b[1] <= g.center[1] <= b[1] + b[3]]
            merged += len(centers) >= 2
        for g in gts:
            if g.movement in ("walking", "running"):
                k = sum(g.x <= b[0] + b[2] / 2 <= g.x + g.w and g.y <= b[1] + b[3] / 2 <= g.y + g.h for b in dets)
                if k:
                    frag.append(k)
    return {"moving_hit": moving_hit, "moving_n": moving_n, "still_hit": still_hit, "still_n": still_n,
            "false": false_dets, "frames": n_frames, "frag": frag, "merged": merged, "dets": n_dets}


def _job(args):
    name, cfg, video, light = args
    out = run_tracking(video_paths(video)[0], cfg, light=light)
    return name, video, detection_metrics(video, out), out.fg_ratio, out.seconds, len(out.fg_ratio)


def aggregate(parts: list[dict]) -> dict:
    mh = sum(p["moving_hit"] for p in parts)
    mn = sum(p["moving_n"] for p in parts)
    sh = sum(p["still_hit"] for p in parts)
    sn = sum(p["still_n"] for p in parts)
    fr = sum(p["frames"] for p in parts)
    frag = [k for p in parts for k in p["frag"]]
    dets = sum(p["dets"] for p in parts)
    return {"recall": mh / mn, "still_recall": sh / sn if sn else float("nan"),
            "false_per_frame": sum(p["false"] for p in parts) / fr, "fragments": float(np.mean(frag)) if frag else 0.0,
            "merged_ratio": sum(p["merged"] for p in parts) / max(1, dets)}


def make_cfg(**kw) -> AppConfig:
    c = AppConfig()
    for k, v in kw.items():
        setattr(c.motion, k, v)
    return c


def main() -> None:
    setup_korean()
    log: list[str] = []

    def p(line: str = "") -> None:
        print(line, flush=True)
        log.append(line)

    base = AppConfig().motion
    p(f"기본 설정: {base}")
    p(f"영상: {', '.join(VIDEOS)} (각 영상 {START}프레임부터)")

    configs = []
    for lr in LEARNING_RATES:
        configs.append((f"lr={lr:g}", "lr", make_cfg(learning_rate=lr)))
        configs.append((f"absdiff lr={lr:g}", "absdiff", make_cfg(method="absdiff", learning_rate=lr)))
    for o, c in [(0, 0), (3, 0), (0, 7), (3, 7), (5, 11), (7, 15)]:
        configs.append((f"open={o} close={c}", "morph", make_cfg(open_kernel=o, close_kernel=c)))
    configs.append(("shadow 판정 켬", "shadow", make_cfg(detect_shadows=True)))
    configs.append(("shadow 판정 끔", "shadow", make_cfg(detect_shadows=False)))
    for a in (10, 40, 120, 300):
        configs.append((f"min_area={a}", "area", make_cfg(min_area=a)))

    jobs = [(name, cfg, v, None) for name, _, cfg in configs for v in VIDEOS]
    for lr in LEARNING_RATES:   # 조명 변화 반응
        jobs.append((f"light lr={lr:g}", make_cfg(learning_rate=lr), LIGHT_VIDEO, [(LIGHT_AT, LIGHT_GAIN)]))
        jobs.append((f"light absdiff lr={lr:g}", make_cfg(method="absdiff", learning_rate=lr), LIGHT_VIDEO,
                     [(LIGHT_AT, LIGHT_GAIN)]))
    with ProcessPoolExecutor() as ex:
        results = list(ex.map(_job, jobs))

    by_name: dict[str, list] = {}
    fg: dict[str, dict] = {}
    speed = []
    for name, video, met, fg_ratio, sec, n in results:
        by_name.setdefault(name, []).append(met)
        if name.startswith("light"):
            fg[name] = fg_ratio
        else:
            speed.append(n / sec)
    p(f"\n처리 속도(화면 그리기 제외, 병렬 실행 중): 평균 {np.mean(speed):.0f} 프레임/초")

    rows = []
    for group, title in [("lr", "학습률 (MOG2)"), ("absdiff", "학습률 (absdiff 직접 구현, 이동 평균 배경)"),
                         ("morph", "모폴로지 커널 (열림/닫힘, 0은 끔)"), ("shadow", "그림자 판정"), ("area", "면적 임계값")]:
        p(f"\n== {title} ==")
        p("설정 | 걷는 사람 재현율 | 서 있는 사람 재현율 | 오탐/프레임 | 조각 수 | 합쳐짐 비율")
        for name, g, _ in configs:
            if g != group:
                continue
            a = aggregate(by_name[name])
            rows.append({"group": group, "setting": name, **a})
            p(f"{name} | {a['recall'] * 100:.1f}% | {a['still_recall'] * 100:.1f}% | {a['false_per_frame']:.2f} | "
              f"{a['fragments']:.2f} | {a['merged_ratio'] * 100:.1f}%")
    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results" / "background.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})

    # ---------------------------------------------------------------- 조명 변화 반응
    p(f"\n== 조명 급변 반응: {LIGHT_VIDEO} {LIGHT_AT}프레임부터 밝기 x{LIGHT_GAIN} ==")
    p("설정 | 변화 전 전경 비율 | 변화 직후 최대 | 회복까지 프레임 (전경 비율 < 변화 전 x2 + 1%)")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2), sharey=True)
    for ax, prefix, title in ((axes[0], "light lr=", "MOG2"), (axes[1], "light absdiff lr=", "absdiff (직접 구현)")):
        for lr in LEARNING_RATES:
            name = f"{prefix}{lr:g}"
            r = fg[name]
            xs = np.array(sorted(r))
            ys = np.array([r[i] for i in xs])
            pre = ys[(xs >= LIGHT_AT - 50) & (xs < LIGHT_AT)].mean()
            post = ys[xs >= LIGHT_AT]
            thr = 2 * pre + 0.01
            rec = np.argmax(post < thr) if np.any(post < thr) else None
            p(f"{title} lr={lr:g} | {pre * 100:.2f}% | {post[:30].max() * 100:.1f}% | "
              f"{rec if rec is not None else '회복 못 함'}{'' if rec is None else '프레임'}")
            sel = (xs >= LIGHT_AT - 50) & (xs <= LIGHT_AT + 400)
            ax.plot(xs[sel], np.maximum(ys[sel], 1e-4) * 100, label=f"lr={lr:g}")
        ax.axvline(LIGHT_AT, color="k", ls="--", lw=1)
        ax.set_yscale("log")
        plain_log_axis(ax)
        ax.set_title(f"{title}: {LIGHT_AT}프레임에 밝기 x{LIGHT_GAIN}")
        ax.set_xlabel("프레임")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("전경(흰색) 픽셀 비율 (%)")
    h_, l_ = axes[0].get_legend_handles_labels()   # 범례가 곡선을 가리지 않게 그림 아래에 한 줄로
    fig.legend(h_, l_, loc="lower center", ncol=len(l_), bbox_to_anchor=(0.5, -0.12), title="학습률 (두 그림 공통)")
    save(fig, ROOT / "figures" / "background_lighting.png")

    # ---------------------------------------------------------------- 그림: 학습률별 마스크
    draw_lr_masks()
    draw_morph_masks()
    draw_lr_chart(rows)
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "logs" / "exp_background.log").write_text("\n".join(log) + "\n")


def draw_lr_chart(rows) -> None:
    import matplotlib.pyplot as plt
    lr_rows = [r for r in rows if r["group"] == "lr"]
    xs = [max(float(r["setting"].split("=")[1]), 1e-4) for r in lr_rows]
    labels = [r["setting"].split("=")[1] for r in lr_rows]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(xs, [r["recall"] * 100 for r in lr_rows], "o-", label="걷는 사람 재현율")
    ax.plot(xs, [r["still_recall"] * 100 for r in lr_rows], "s-", label="서 있는 사람 재현율")
    ax2 = ax.twinx()
    ax2.plot(xs, [r["false_per_frame"] for r in lr_rows], "^--", color="gray", label="오탐/프레임 (오른쪽 축)")
    ax.set_xscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_xlabel("MOG2 학습률 (0은 배경 고정, 그림에서는 0.0001 위치)")
    ax.set_ylabel("재현율 (%)")
    ax2.set_ylabel("오탐 / 프레임")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center left")
    ax.grid(alpha=0.3)
    ax.set_title("학습률이 크면 서 있는 사람이 배경으로 사라진다")
    save(fig, ROOT / "figures" / "background_lr_metrics.png")


def _masks(video: str, cfg: AppConfig, frames: set[int], light=None):
    _, masks = run_tracking(video_paths(video)[0], cfg, light=light, max_frames=max(frames) + 1, keep_masks_at=frames)
    return masks


def draw_lr_masks() -> None:
    """학습률 3개 x (걷는 장면, 정지 장면, 조명 변화 직후) 마스크."""
    import matplotlib.pyplot as plt
    cols = [("Meet_WalkSplit", 160, None, "걷는 사람들"), ("Browse4", 345, None, "50프레임째 서 있는 사람"),
            ("Walk3", LIGHT_AT + 10, [(LIGHT_AT, LIGHT_GAIN)], "조명 x0.5 직후 10프레임")]
    lrs = [0.001, 0.005, 0.05, 0.3]
    fig, axes = plt.subplots(len(lrs) + 1, len(cols), figsize=(12, 2.6 * (len(lrs) + 1)))
    for j, (video, f, light, title) in enumerate(cols):
        for i, lr in enumerate(lrs):
            frame, raw, mask = _masks(video, make_cfg(learning_rate=lr), {f}, light)[f]
            if i == 0:
                axes[0, j].imshow(frame[:, :, ::-1])
                axes[0, j].set_title(f"{video} {f}프레임\n({title})")
            axes[i + 1, j].imshow(mask, cmap="gray")
            axes[i + 1, j].set_title(f"lr={lr:g}  전경 {(mask > 0).mean() * 100:.1f}%")
    for ax in axes.ravel():
        ax.axis("off")
    save(fig, ROOT / "figures" / "background_lr_masks.png")


def draw_morph_masks() -> None:
    import matplotlib.pyplot as plt
    video, f = "Meet_WalkSplit", 160
    settings = [(0, 0), (3, 0), (3, 7), (7, 15)]
    fig, axes = plt.subplots(1, len(settings) + 1, figsize=(18, 3.2))
    frame = None
    for ax, (o, c) in zip(axes[1:], settings):
        cfg = make_cfg(open_kernel=o, close_kernel=c)
        frame, raw, mask = _masks(video, cfg, {f})[f]
        n = len(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0])
        ax.imshow(mask, cmap="gray")
        ax.set_title(f"열림 {o} / 닫힘 {c}\n덩어리 {n}개")
        ax.axis("off")
    axes[0].imshow(frame[:, :, ::-1])
    axes[0].set_title(f"{video} {f}프레임")
    axes[0].axis("off")
    save(fig, ROOT / "figures" / "background_morphology.png")


if __name__ == "__main__":
    main()
