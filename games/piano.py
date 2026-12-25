"""무음 건반 과제: 오선보 그림(잡음 포함)을 보고 24개 건반 중 맞는 건반을 누른다."""
from itertools import combinations

import torch

KEYS = 24  # C4~B5, 2옥타브
BLACK = (1, 3, 6, 8, 10)
NAMES = ("도", "도#", "레", "레#", "미", "파", "파#", "솔", "솔#", "라", "라#", "시")
# 건반 -> 오선보 세로 위치. 검은 건반은 바로 아래 흰 건반과 같은 줄에 #을 붙여 적는다.
STAFF = [o * 7 + p for o in range(2) for p in (0, 0, 1, 1, 2, 3, 3, 4, 4, 5, 5, 6)]
ROWS = 14
OBS = ROWS * 2  # 음표 머리 + 올림표
NOISE = 0.12
FIELDS = ("attempts", "exact", "targets", "hits", "wrong", "missing_only", "extra_only", "both")


def is_black(key):
    return key % 12 in BLACK


def _render_matrix():
    m = torch.zeros(KEYS, OBS)
    for key, row in enumerate(STAFF):
        for r, v in ((row - 1, 0.35), (row, 1.0), (row + 1, 0.35)):  # 번진 음표
            if 0 <= r < ROWS:
                m[key, r] = v
        if is_black(key):
            m[key, ROWS + row] = 1.0
    return m


RENDER = _render_matrix()


def observe(targets, generator):
    """캐릭터가 보는 입력. 정답 건반 번호는 들어 있지 않다. 잡음은 장치와 무관하게 CPU에서 뽑는다."""
    noise = torch.randn(*targets.shape[:-1], OBS, generator=generator).to(targets.device)
    return targets @ RENDER.to(targets.device) + NOISE * noise


def problem_sets():
    """1~3음 조합 전체(2,324개)를 학습 80% / 평가 20%로 겹치지 않게 나눈다."""
    chords = [c for n in (1, 2, 3) for c in combinations(range(KEYS), n)]
    order = torch.randperm(len(chords), generator=torch.Generator().manual_seed(2026))
    allp = torch.zeros(len(chords), KEYS)
    for i, c in enumerate(chords):
        allp[i, list(c)] = 1.0
    allp = allp[order]
    cut = int(len(chords) * 0.8)
    return allp[:cut], allp[cut:]


def grade(targets, pressed):
    """문제별 채점. 두 텐서 모두 0/1이고 마지막 축이 건반이다. FIELDS 순서로 돌려준다."""
    hits = (targets * pressed).sum(-1)
    total = targets.sum(-1)
    wrong = pressed.sum(-1) - hits
    missing, extra = hits < total, wrong > 0
    return torch.stack([
        torch.ones_like(hits), (~missing & ~extra).float(), total, hits, wrong,
        (missing & ~extra).float(), (~missing & extra).float(), (missing & extra).float(),
    ], -1)
