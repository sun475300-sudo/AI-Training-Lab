"""무음 건반 과제: 오선보 그림(잡음 포함)을 보고 24개 건반 중 맞는 건반을 누른다."""
from functools import lru_cache
from itertools import combinations

import torch

TITLE = "피아노"
METHODS = ("random", "supervised", "rl")
KEYS = 24  # C4~B5, 2옥타브
BLACK = (1, 3, 6, 8, 10)
NAMES = ("도", "도#", "레", "레#", "미", "파", "파#", "솔", "솔#", "라", "라#", "시")
# 건반 -> 오선보 세로 위치. 검은 건반은 바로 아래 흰 건반과 같은 줄에 #을 붙여 적는다.
STAFF = [o * 7 + p for o in range(2) for p in (0, 0, 1, 1, 2, 3, 3, 4, 4, 5, 5, 6)]
ROWS = 14
OBS = ROWS * 2  # 음표 머리 + 올림표
NOISE = 0.12
LR = 1e-3
FIELDS = ("attempts", "exact", "targets", "hits", "wrong", "missing_only", "extra_only", "both")
EVAL_FIELDS = ("eval_problems", "eval_exact", "eval_targets", "eval_hits", "eval_wrong")
UNIT, SCORE_NAME = "문제", "정답률"
PRACTICE = ("exact", "attempts")  # 분자, 분모
SCORE = ("eval_exact", "eval_problems")
MIN_GAIN = 0.01  # 이보다 적게 오르면 개선으로 보지 않는다
SIZES = {1: "1음 문제", 2: "2음 문제", 3: "3음 문제"}


def show(v):
    return "-" if v is None else f"{v:.1%}"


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


def split(targets, images):
    """문제 전체를 고정된 순서로 섞어 학습 80% / 평가 20%로 나눈다."""
    order = torch.randperm(len(targets), generator=torch.Generator().manual_seed(2026))
    cut = int(len(targets) * 0.8)
    return targets[order[:cut]], images[order[:cut]], targets[order[cut:]], images[order[cut:]]


@lru_cache(1)
def problems():
    """1~3음 조합 전체(2,324개). (학습 정답, 학습 그림, 평가 정답, 평가 그림)"""
    chords = [c for n in (1, 2, 3) for c in combinations(range(KEYS), n)]
    targets = torch.zeros(len(chords), KEYS)
    for i, c in enumerate(chords):
        targets[i, list(c)] = 1.0
    return split(targets, targets @ RENDER)


def key_name(k):
    return f"{NAMES[k % 12]}({4 + k // 12}옥타브)"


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
