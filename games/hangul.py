"""한글 타자 과제: 음절 그림(16×16, 잡음 포함)을 보고 두벌식 글쇠를 차례대로 누른다.

답은 '몇 번째 차례에 어떤 글쇠'로 채점한다. 그래서 '감'과 '막'은 다른 답이고 '각'도 표현된다.
쌍자음과 겹모음처럼 Shift나 두 번 입력이 필요한 자모는 넣지 않는다.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from games.piano import EVAL_FIELDS, FIELDS, MIN_GAIN, PRACTICE, SCORE, SCORE_NAME, UNIT, grade, show, split  # noqa: F401

TITLE = "타자"
METHODS = ("random", "supervised", "rl")
CHO = JONG = "ㄱㄴㄷㄹㅁㅂㅅㅇㅈㅊㅋㅌㅍㅎ"
JUNG = "ㅏㅐㅑㅓㅔㅕㅗㅛㅜㅠㅡㅣ"
ACTION_KEYS = CHO + JUNG + JONG
KEYS = len(ACTION_KEYS)
NOISE = 0.15
LR = 3e-3
SIDE = 16
OBS = SIDE * SIDE
SIZES = {2: "받침 없는 글자", 3: "받침 있는 글자"}

_CHO = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"  # 유니코드 배열 순서
_JUNG = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
_JONG = " ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ"


def _syllable(c, v, f):
    return chr(0xAC00 + (_CHO.index(c) * 21 + _JUNG.index(v)) * 28 + _JONG.index(f))


# (첫소리 번호, 가운뎃소리 번호, 끝소리 번호 또는 None, 글자)
SYLLABLES = [(i, j, k, _syllable(c, v, JONG[k] if k is not None else " "))
             for i, c in enumerate(CHO) for j, v in enumerate(JUNG) for k in (None, *range(len(JONG)))]


@lru_cache(1)
def problems():
    """음절 2,520개를 학습 80% / 평가 20%로 겹치지 않게 나눈다. (정답, 그림, 평가 정답, 평가 그림)"""
    targets = torch.zeros(len(SYLLABLES), KEYS)
    for row, (i, j, k, _) in zip(targets, SYLLABLES):
        row[i] = row[len(CHO) + j] = 1
        if k is not None:
            row[len(CHO) + len(JUNG) + k] = 1
    images = np.load(Path(__file__).resolve().parent.parent / "data" / "hangul.npz")["images"]
    return split(targets, torch.from_numpy(images).float().flatten(1) / 255)


def text(row):
    """정답 또는 누른 글쇠 -> 글자. 차례마다 글쇠가 하나씩이 아니면 자모를 늘어놓는다."""
    parts = [[k for k in range(a, b) if row[k]] for a, b in ((0, 14), (14, 26), (26, 40))]
    if len(parts[0]) == len(parts[1]) == 1 and len(parts[2]) <= 1:
        return _syllable(*(ACTION_KEYS[p[0]] if p else " " for p in parts))
    return "".join(ACTION_KEYS[k] for p in parts for k in p)


def key_name(k):
    turn = "첫소리" if k < 14 else "가운뎃소리" if k < 26 else "받침"
    return f"{turn} {ACTION_KEYS[k]}"
