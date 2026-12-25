"""2048 규칙. 보드는 16칸의 지수(0=빈칸, 1=2, 2=4, ...)이고 여러 판을 한꺼번에 계산한다."""
from functools import lru_cache

import torch

TITLE, UNIT = "2048", "수"
METHODS = ("random", "rl")  # 매 수의 정답이 없어 지도학습은 지원하지 않는다
REACH = {"reach_256": 8, "reach_512": 9, "reach_1024": 10, "reach_2048": 11}
FIELDS = ("moves", "games", "score", *REACH)  # 둔 수를 빼면 모두 끝난 게임 기준
EVAL_FIELDS = ("eval_games", "eval_score", "eval_reach_512", "eval_reach_1024", "eval_reach_2048")
PRACTICE, SCORE = ("score", "games"), ("eval_score", "eval_games")
SCORE_NAME, MIN_GAIN = "평균 점수", 200
LEFT, RIGHT, UP, DOWN = range(4)

_ROWS = [[r * 4 + c for c in range(4)] for r in range(4)]
_COLS = [[r * 4 + c for r in range(4)] for c in range(4)]
# 방향별로, 타일이 밀려가는 쪽부터 읽은 줄 4개의 칸 번호
_LINES = torch.tensor([_ROWS, [r[::-1] for r in _ROWS], _COLS, [c[::-1] for c in _COLS]]).view(4, 16)


def show(v):
    return "-" if v is None else f"{v:,.0f}점"


def _slide(row):
    tiles, out, reward = [t for t in row if t], [], 0
    while tiles:
        t = tiles.pop(0)
        if tiles and tiles[0] == t and t < 15:  # 15(32768)는 표의 한계라 합치지 않는다
            tiles.pop(0)
            t += 1
            reward += 2 ** t
        out.append(t)
    return out + [0] * (4 - len(out)), reward


def encoder(groups, base):
    """보드에 곱하면 4칸 묶음마다 base진수 네 자리 번호가 나오는 행렬 [16, 묶음 수]."""
    place = torch.tensor([base ** 3, base ** 2, base, 1.0]).expand(len(groups), -1)
    return torch.zeros(len(groups), 16).scatter_(1, groups, place).T


@lru_cache
def _tables(device):
    """한 줄의 모든 경우(16^4)에 대한 결과와 점수."""
    rows = [_slide((i >> 12, i >> 8 & 15, i >> 4 & 15, i & 15)) for i in range(16 ** 4)]
    return (torch.tensor([r for r, _ in rows], device=device), torch.tensor([s for _, s in rows], device=device),
            _LINES.argsort(1).to(device), encoder(_LINES.view(16, 4), 16).to(device))


def moves(boards):
    """[판, 16] -> 네 방향의 (이동 뒤 보드 [판, 4, 16], 얻는 점수 [판, 4], 둘 수 있는지 [판, 4])."""
    result, reward, inverse, encode = _tables(str(boards.device))
    code = (boards.float() @ encode).long().flatten()
    after = result.index_select(0, code).view(-1, 4, 16).gather(2, inverse.expand(len(boards), -1, -1))
    return after, reward.index_select(0, code).view(-1, 4, 4).sum(-1), (after != boards[:, None]).any(-1)


def spawn(boards, u):
    """빈칸 하나에 2(90%) 또는 4(10%)를 놓는다. u는 [판, 17] 균등 난수이고 빈칸이 하나 이상 있어야 한다."""
    cell = u[:, :16].masked_fill(boards != 0, -1).argmax(1, keepdim=True)
    return boards.scatter(1, cell, 1 + (u[:, 16:] < 0.1).long())


def new_boards(u):
    """u는 [판, 34] 균등 난수."""
    empty = torch.zeros(len(u), 16, dtype=torch.long, device=u.device)
    return spawn(spawn(empty, u[:, :17]), u[:, 17:])
