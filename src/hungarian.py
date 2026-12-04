"""Hungarian Algorithm (헝가리안 알고리즘, 보너스 1). scipy 없이 NumPy만 쓴다.

문제: 이전 객체 n개와 현재 객체 m개 사이의 거리 행렬 C(n x m)가 있을 때,
      한 객체는 많아야 한 짝만 갖도록 짝을 지어 "짝들의 거리 합"이 가장 작게 만든다.

예: C = [[1, 2],      Greedy(가까운 짝부터): (0,0)=1 을 먼저 고르면 남은 짝은 (1,1)=100, 합 101
         [2, 100]]    Hungarian:             (0,1)=2 + (1,0)=2, 합 4

방법(퍼텐셜을 쓰는 O(n^2 m) 판본, e-maxx 정리):
- 행마다 u[i], 열마다 v[j]라는 "가격"을 두고, 항상 C[i][j] - u[i] - v[j] >= 0 을 지킨다.
- 이 값이 0인 칸(빡빡한 칸)만 써서 짝을 하나씩 늘린다. 막히면 가장 작은 여유(delta)만큼
  가격을 바꿔 새 빡빡한 칸을 만든다. 이렇게 하면 마지막 짝 집합의 합이 최소임이 보장된다.
"""
from __future__ import annotations

import numpy as np


def hungarian(cost: np.ndarray) -> list[tuple[int, int]]:
    """비용 행렬(n x m)의 최소 비용 할당을 (행, 열) 쌍 목록으로 돌려준다. 짝의 수는 min(n, m)."""
    cost = np.asarray(cost, dtype=np.float64)
    if cost.size == 0:
        return []
    transposed = cost.shape[0] > cost.shape[1]
    if transposed:                      # 행이 열보다 많으면 뒤집어서 풀고 다시 뒤집는다
        cost = cost.T
    n, m = cost.shape                   # 이제 n <= m

    INF = np.inf
    u = np.zeros(n + 1)
    v = np.zeros(m + 1)
    p = np.zeros(m + 1, dtype=np.int64)    # p[j]: 열 j(1부터)에 짝지어진 행(1부터), 0이면 비어 있음
    way = np.zeros(m + 1, dtype=np.int64)  # 경로를 되짚기 위한 "직전 열"

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, INF)          # 각 열까지의 최소 여유
        used = np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            # 아직 안 쓴 열 전체에 대해 여유를 한 번에 계산 (벡터화)
            cur = cost[i0 - 1, :] - u[i0] - v[1:]
            free = ~used[1:]
            better = free & (cur < minv[1:])
            minv[1:][better] = cur[better]
            way[1:][better] = j0
            cand = np.where(free, minv[1:], INF)
            j1 = int(np.argmin(cand)) + 1
            delta = cand[j1 - 1]
            # 가격 조정: 쓴 열은 v를 낮추고 그 열의 행은 u를 올린다, 나머지 열은 여유가 delta만큼 준다
            used_idx = np.nonzero(used)[0]
            u[p[used_idx]] += delta
            v[used_idx] -= delta
            minv[1:][free] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:                          # 찾은 경로를 따라 짝을 한 칸씩 옮긴다
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    pairs = [(int(p[j]) - 1, j - 1) for j in range(1, m + 1) if p[j] != 0]
    if transposed:
        pairs = [(c, r) for r, c in pairs]
    return sorted(pairs)


def greedy(cost: np.ndarray) -> list[tuple[int, int]]:
    """비교용 Greedy: 비용이 가장 작은 칸부터 골라 짝을 정하고, 그 행과 열은 다시 쓰지 않는다."""
    cost = np.asarray(cost, dtype=np.float64)
    if cost.size == 0:
        return []
    order = np.argsort(cost, axis=None, kind="stable")
    used_r, used_c, pairs = set(), set(), []
    for flat in order:
        r, c = divmod(int(flat), cost.shape[1])
        if r in used_r or c in used_c:
            continue
        used_r.add(r)
        used_c.add(c)
        pairs.append((r, c))
        if len(pairs) == min(cost.shape):
            break
    return sorted(pairs)
