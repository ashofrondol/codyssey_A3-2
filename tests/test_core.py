"""핵심 로직 검사 (pytest 없이 실행): Hungarian 정답, Tracker 규칙, IoU, 측정 규칙, 침입 구역, 키 처리, 명령줄 옵션.

실행: uv run python tests/test_core.py
"""
from __future__ import annotations

import argparse
import itertools
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from config import TrackerConfig  # noqa: E402
from evaluate import PersonTimeline, count_failures, count_id_switches  # noqa: E402
from hungarian import greedy, hungarian  # noqa: E402
from main import handle_key, keys_arg, light_arg, zone_arg  # noqa: E402
from motion import Detection  # noqa: E402
from tracker import BLOCKED, Tracker, hungarian_gated, iou  # noqa: E402
from zone import IntrusionZone  # noqa: E402

PASSED = []


def check(name: str, cond: bool) -> None:
    if not cond:
        raise AssertionError(name)
    PASSED.append(name)
    print(f"  통과  {name}")


def det(cx, cy, w=20, h=40) -> Detection:
    return Detection(int(cx - w / 2), int(cy - h / 2), w, h, cx, cy, w * h)


def test_hungarian() -> None:
    rng = np.random.default_rng(0)
    worse = 0
    trials = 2000
    for _ in range(trials):
        n, m = (int(v) for v in rng.integers(1, 6, 2))
        c = rng.random((n, m)) * rng.choice([1, 100])
        if n <= m:
            best = min(sum(c[i, p[i]] for i in range(n)) for p in itertools.permutations(range(m), n))
        else:
            best = min(sum(c[p[j], j] for j in range(m)) for p in itertools.permutations(range(n), m))
        h = hungarian(c)
        assert len(h) == min(n, m) and len({r for r, _ in h}) == len(h) and len({k for _, k in h}) == len(h)
        assert abs(sum(c[r, k] for r, k in h) - best) < 1e-9
        worse += sum(c[r, k] for r, k in greedy(c)) > best + 1e-9
    check(f"Hungarian이 무작위 비용 행렬 {trials}개에서 전수 탐색 최솟값과 일치", True)
    print(f"        (같은 행렬에서 Greedy는 {worse}개({worse / trials * 100:.1f}%)에서 최솟값보다 컸다)")
    check("Hungarian 예시 [[1,2],[2,100]] -> 합 4", hungarian([[1, 2], [2, 100]]) == [(0, 1), (1, 0)])
    check("Greedy 예시 [[1,2],[2,100]] -> 합 101", greedy([[1, 2], [2, 100]]) == [(0, 0), (1, 1)])


def test_iou() -> None:
    check("IoU 같은 박스 = 1", abs(iou((0, 0, 10, 10), (0, 0, 10, 10)) - 1) < 1e-9)
    check("IoU 절반 겹침 = 50/150", abs(iou((0, 0, 10, 10), (5, 0, 10, 10)) - 50 / 150) < 1e-9)
    check("IoU 안 겹침 = 0", iou((0, 0, 10, 10), (20, 0, 10, 10)) == 0)


def test_tracker() -> None:
    cfg = TrackerConfig(max_distance=30, max_disappeared=3, min_hits=3)
    t = Tracker(cfg)
    for i in range(5):                               # 한 물체가 오른쪽으로 3픽셀씩 이동
        vis = t.update([det(100 + 3 * i, 100)])
    check("이동해도 같은 ID 유지 (ID 1)", [v.tid for v in vis] == [1])
    check("궤적에 5개 점 저장", len(t.tracks[0].trail) == 5)
    for _ in range(3):                               # 3프레임 안 보임: 아직 기억
        t.update([])
    check("max_disappeared(3) 이하로 안 보이면 트랙 유지", len(t.tracks) == 1)
    vis = t.update([det(115, 100)])
    check("다시 나타나면 같은 ID로 이어 붙임", [v.tid for v in vis] == [1])
    for _ in range(4):
        t.update([])
    check("max_disappeared(3)를 넘으면 ID 삭제", len(t.tracks) == 0)
    for _ in range(3):
        vis = t.update([det(300, 100)])
    check("새 물체는 min_hits(3) 뒤 새 ID 2", [v.tid for v in vis] == [2])
    t3 = Tracker(cfg)
    for dets in ([det(50, 50)], [], [det(51, 50)], [det(52, 50)]):
        vis = t3.update(dets)
    check("ID 후보는 한 프레임 놓쳐도 유지: 보임-안 보임-보임-보임 -> ID", [v.tid for v in vis] == [1])
    t4 = Tracker(cfg)
    for dets in ([det(50, 50)], [], [], [det(51, 50)], [det(52, 50)]):
        vis = t4.update(dets)
    check("ID 후보는 두 프레임 연속 놓치면 삭제: 다시 3번 이어져야 ID", vis == [])
    t2 = Tracker(cfg)
    for _ in range(3):
        t2.update([det(100, 100)])
    vis = t2.update([det(200, 100)])                 # 100픽셀 점프: 거리 임계값 밖
    check("거리 임계값보다 멀리 뛴 감지는 같은 ID로 잇지 않음", vis == [] and len(t2.tracks) == 2)


def test_hungarian_gate() -> None:
    c = np.array([[5.0, 30.0], [35.0, BLOCKED]])
    check("막힌 칸이 있으면 Greedy는 5짜리 짝", [p for p in greedy(c) if c[p] < BLOCKED] == [(0, 0)])
    check("Hungarian(1e6 막기만): 짝 수를 늘리려 30 + 35를 고름", hungarian(c) == [(0, 1), (1, 0)])
    check("Hungarian(짝 없음 벌점 gate/2): 5짜리 짝 하나만", hungarian_gated(c, 40.0) == [(0, 0)])
    check("Tracker(hungarian)도 같은 결과", Tracker(TrackerConfig(matcher="hungarian")).assign(c) == [(0, 0)])
    rng = np.random.default_rng(1)
    ok = True
    for _ in range(300):                       # 막힌 칸 없는 작은 행렬: 전수 탐색으로 sum(gate - 비용) 최대와 비교
        n, m = rng.integers(1, 4), rng.integers(1, 4)
        c = rng.random((n, m)) * 60
        gate = 40.0
        best = 0.0
        for k in range(min(n, m) + 1):
            for rows in itertools.permutations(range(n), k):
                for cols in itertools.permutations(range(m), k):
                    best = max(best, sum(gate - c[r, q] for r, q in zip(rows, cols)))
        got = sum(gate - c[r, q] for r, q in hungarian_gated(c, gate))
        ok &= abs(got - best) < 1e-9
    check("gated Hungarian = 전수 탐색의 sum(gate - 비용) 최대 (300개)", bool(ok))


def test_cli_args() -> None:
    check("--zone 10,20,30,40 -> (10, 20, 30, 40)", zone_arg("10,20,30,40") == (10, 20, 30, 40))
    check("--keys 30:s,60:p -> {30: 's', 60: 'p'}", keys_arg("30:s,60:p") == {30: ord("s"), 60: ord("p")})
    check("--light 200:0.5 -> [(200, 0.5)]", light_arg("200:0.5") == [(200, 0.5)])
    bad = [(zone_arg, "abc"), (zone_arg, "1,2,3"), (zone_arg, "1,2,0,5"), (keys_arg, "10q"), (keys_arg, "5:qq"),
           (light_arg, "10"), (light_arg, "5:x")]
    errs = 0
    for fn, text in bad:
        try:
            fn(text)
        except argparse.ArgumentTypeError:
            errs += 1
    check(f"잘못된 옵션 {len(bad)}개 모두 사용법 오류로 거절 (예외 추적 없음)", errs == len(bad))


def test_kalman_and_iou_tracker() -> None:
    for kw in ({"use_kalman": True}, {"metric": "iou"}, {"matcher": "hungarian", "use_kalman": True}):
        t = Tracker(TrackerConfig(max_distance=30, min_hits=2, **kw))
        for i in range(20):
            vis = t.update([det(50 + 4 * i, 100), det(300 - 4 * i, 200)])
        check(f"{kw}: 두 물체가 떨어져 움직이면 ID 2개 유지", sorted(v.tid for v in vis) == [1, 2])



def test_reid() -> None:
    """실종자 명단: 지워진 사람이 다시 나타나면 색이 같을 때만 예전 ID를 돌려받는다."""
    def scene(people):                       # people: [(cx, cy, (B, G, R))]
        f = np.zeros((240, 320, 3), np.uint8)
        for cx, cy, col in people:
            f[cy - 20:cy + 20, cx - 10:cx + 10] = col
        return f, [det(cx, cy) for cx, cy, _ in people]

    red, blue = (0, 0, 255), (255, 0, 0)
    for reid, comer, want_same in ((0, red, False), (100, red, True), (100, blue, False)):
        t = Tracker(TrackerConfig(min_hits=2, max_disappeared=15, reid_frames=reid))
        for i in range(10):
            t.update(*reversed(scene([(100 + i, 120, red)])))
        first = t.visible_tracks()[0].tid
        for _ in range(30):                  # 30프레임 사라짐 -> 15프레임 뒤 트랙 삭제
            t.update([], np.zeros((240, 320, 3), np.uint8))
        for i in range(5):                   # 40픽셀 떨어진 곳에 다시 나타남
            f, d = scene([(150 + i, 120, comer)])
            vis = t.update(d, f)
        same = vis[0].tid == first
        name = {(0, red): "re-ID 끔: 돌아온 사람이 새 ID", (100, red): "re-ID 켬: 같은 색이 돌아오면 예전 ID",
                (100, blue): "re-ID 켬: 다른 색이면 새 ID"}[(reid, comer)]
        check(name, same == want_same)

    t = Tracker(TrackerConfig(min_hits=2, color_weight=30.0, freeze_on_overlap=True))
    for i in range(5):                       # 떨어져 있을 때는 색을 배운다
        t.update(*reversed(scene([(60, 120, red), (200, 120, blue)])))
    before = t.tracks[0].hist.copy()
    for i in range(5):                       # 박스가 닿을 만큼 가까워지면(빨강 박스 안에 파랑 일부) 갱신 멈춤
        f, d = scene([(100, 120, red), (115, 120, blue)])
        t.update(d, f)
    check("겹친 프레임에는 색 히스토그램을 갱신하지 않음", np.allclose(before, t.tracks[0].hist))


def test_measurement_rules() -> None:
    n, sw = count_id_switches([1] * 10 + [2] * 4 + [1] * 10)
    check("4프레임만 다른 ID는 ID Switch 아님 (5프레임 기준)", n == 0)
    n, sw = count_id_switches([1] * 10 + [None] * 3 + [2] * 5)
    check("놓친 뒤 새 ID로 5프레임 유지되면 ID Switch 1회", n == 1 and sw == [(1, 2)])
    n, _ = count_id_switches([1] * 6 + [2] * 6 + [1] * 6)
    check("1 -> 2 -> 1 은 2회", n == 2)
    tl = PersonTimeline(list(range(30)), [1] * 5 + [None] * 10 + [1] * 5 + [None] * 9 + [1], [False] * 30)
    check("10프레임 연속 미검출은 실패 1회, 9프레임은 아님", count_failures(tl)[0] == 1)
    tl = PersonTimeline(list(range(20)), [None] * 20, [False] * 5 + [True] * 10 + [False] * 5)
    f, occ, occ_m = count_failures(tl)
    check("50% 이상 가림 프레임은 실패에서 제외하고 연속을 끊음", f == 0 and occ == 10 and occ_m == 10)


def test_zone_and_keys() -> None:
    from tracker import Track
    with tempfile.TemporaryDirectory() as d:
        z = IntrusionZone(Path(d) / "log.csv")
        import cv2
        z.on_mouse(cv2.EVENT_LBUTTONDOWN, 10, 10, 0)
        z.on_mouse(cv2.EVENT_MOUSEMOVE, 40, 30, 0)
        z.on_mouse(cv2.EVENT_LBUTTONUP, 50, 40, 0)
        check("마우스로 끌어서 구역 (10,10,40,30) 지정", z.rect == (10, 10, 40, 30))
        inside = Track(key=0, bbox=(20, 15, 5, 5), centroid=(22, 17), area=25, tid=7)
        outside = Track(key=1, bbox=(100, 100, 5, 5), centroid=(102, 102), area=25, tid=8)
        check("구역에 들어온 ID 7만 경고", z.check([inside, outside], 5) == [7])
        check("구역 안에 머무는 동안은 다시 경고하지 않음", z.check([inside, outside], 6) == [])
        check("침입 로그 파일에 헤더 + 1줄", len((Path(d) / "log.csv").read_text().strip().splitlines()) == 2)
        z.check([outside], 7)                                   # 한 프레임 안 보임(경계 흔들림, 감지 끊김)
        check("잠깐(25프레임 이하) 나갔다 들어오면 다시 경고하지 않음", z.check([inside], 8) == [])
        z.check([outside], 9)
        check("25프레임보다 오래 밖에 있다 들어오면 다시 경고", z.check([inside], 40) == [7])
        z.on_mouse(cv2.EVENT_RBUTTONDOWN, 0, 0, 0)
        check("오른쪽 클릭으로 구역 지우기", z.rect is None)
    st = {"quit": False, "paused": False, "snapshot": False, "show_mask": False}
    handle_key(ord("p"), st)
    check("p: 일시정지", st["paused"])
    handle_key(ord("p"), st)
    check("p 다시: 재개", not st["paused"])
    handle_key(ord("s"), st)
    check("s: 스냅샷 요청", st["snapshot"])
    handle_key(-1, st)
    check("입력 없음(-1): 상태 변화 없음", not st["quit"])
    handle_key(ord("q"), st)
    check("q: 종료", st["quit"])


if __name__ == "__main__":
    for fn in (test_hungarian, test_hungarian_gate, test_iou, test_tracker, test_kalman_and_iou_tracker, test_reid,
               test_measurement_rules, test_zone_and_keys, test_cli_args):
        print(fn.__name__)
        fn()
    print(f"\n모두 통과: {len(PASSED)}개")
