"""2048 강화학습. 캐릭터마다 4칸 묶음별 가치표를 따로 두고, 한 수 뒤의 가치로 직전 가치를 고친다(TD(0)).

수를 둔 직후(타일이 새로 나오기 전) 보드의 가치를 배운다. 배우는 신호는 합치기 점수뿐이다.
"""
import time

import torch

from games import merge2048 as g

GAMES, EVAL_GAMES = 8, 8
LEVELS = 12  # shortcut: 2048보다 큰 타일은 2048로 본다. 평균이 2048 도달을 넘으면 늘린다.
SHAPES = ((0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 4, 5), (1, 2, 5, 6), (5, 6, 9, 10))
SIZE = LEVELS ** 4


def _rotations():
    """모양 5개를 네 방향으로 돌린 묶음 20개. 같은 모양은 같은 표를 쓴다."""
    tuples, offsets = [], []
    for i, cells in enumerate(SHAPES):
        for _ in range(4):
            tuples.append(cells)
            offsets.append(i * SIZE)
            cells = tuple(c % 4 * 4 + 3 - c // 4 for c in cells)
    return torch.tensor(tuples), torch.tensor(offsets)


class Trainer2048:
    game = "2048"
    steps_per_gen = 400
    lr = 0.1

    def __init__(self, method, characters, seed, device="cpu"):
        if method not in g.METHODS:
            raise ValueError(f"2048에서 지원하지 않는 학습 방식: {method}")
        self.method, self.n, self.seed, self.device = method, characters, seed, device
        self.rng = torch.Generator().manual_seed(seed)
        tuples, offsets = _rotations()
        self.encode, self.offsets = g.encoder(tuples, LEVELS).to(device), offsets.to(device)
        self.weights = torch.zeros(characters if method == "rl" else 0, len(SHAPES) * SIZE, device=device)
        self.boards = g.new_boards(self._rand(characters * GAMES, 34, self.rng))
        self.scores = torch.zeros(characters * GAMES, dtype=torch.long, device=device)
        self.previous = torch.full((characters * GAMES, len(tuples)), -1, device=device)  # -1: 첫 수
        self.gen = self.step_in_gen = 0
        self.counts = torch.zeros(characters, len(g.FIELDS), device=device)
        self.last = None

    def _rand(self, rows, cols, rng):
        return torch.rand(rows, cols, generator=rng).to(self.device)

    def _index(self, boards, owner):
        """보드 [..., 16]의 묶음 20개가 가리키는 가치표 위치. owner는 [...] 모양의 캐릭터 번호."""
        code = (boards.clamp(max=LEVELS - 1).float() @ self.encode).long()
        return code + self.offsets + owner[..., None] * self.weights.shape[1]

    def _choose(self, boards, owner, u):
        """(고른 방향, 이동 뒤 보드, 얻은 점수, 가치표 위치, 가치, 게임 끝 여부)."""
        after, reward, legal = g.moves(boards)
        index = value = None
        if self.method == "random":
            q = u
        else:
            index = self._index(after, owner[:, None].expand(-1, 4))
            value = self.weights.take(index).sum(-1)
            q = reward + value
        action = q.masked_fill(~legal, -torch.inf).argmax(1)
        row = torch.arange(len(boards), device=self.device)
        if index is not None:
            index, value = index[row, action], value[row, action]
        return action, after[row, action], reward[row, action], index, value, ~legal.any(1)

    def step(self):
        """캐릭터마다 GAMES판에서 한 수씩 둔다. 끝난 판은 집계하고 새로 시작한다."""
        owner = torch.arange(self.n, device=self.device).repeat_interleave(GAMES)
        action, after, reward, index, value, over = self._choose(self.boards, owner, self._rand(len(owner), 4, self.rng))
        if self.method == "rl":
            known = self.previous[:, 0] >= 0
            target = torch.where(over, 0.0, reward + value)
            old = self.previous[known]
            flat = self.weights.view(-1)
            delta = (target[known] - flat.take(old).sum(-1)) * (self.lr / len(self.offsets))
            flat.index_add_(0, old.flatten(), delta.repeat_interleave(len(self.offsets)))
            self.previous = torch.where(over[:, None], -1, index)

        ended = [over.long(), self.scores * over, *(((self.boards.max(1)[0] >= e) & over).long() for e in g.REACH.values())]
        row = torch.stack([(~over).long(), *ended], 1).view(self.n, GAMES, -1).sum(1)
        self.counts += row

        u = self._rand(len(owner), 34, self.rng)
        self.scores = torch.where(over, 0, self.scores + reward)
        moved = g.spawn(torch.where(over[:, None], 0, after), u[:, :17])
        self.boards = torch.where(over[:, None], g.new_boards(u), moved)
        self.last = (self.boards[::GAMES], action.masked_fill(over, -1)[::GAMES], self.scores[::GAMES])
        self.step_in_gen += 1

    def evaluation(self, eval_seed=None):
        """학습 없이 캐릭터마다 EVAL_GAMES판을 끝까지 둔다. 약 10ms마다 None을, 마지막에 집계를 내놓는다."""
        rng = torch.Generator().manual_seed(self.seed + 1_000_003 if eval_seed is None else eval_seed)
        total = self.n * EVAL_GAMES
        boards = g.new_boards(self._rand(total, 34, rng))
        scores = torch.zeros(total, dtype=torch.long, device=self.device)
        active, t0 = torch.arange(total, device=self.device), time.perf_counter()
        while len(active):
            u = self._rand(total, 21, rng)[active]  # 캐릭터끼리 난수가 밀리지 않게 끝난 판 몫도 뽑는다
            _, after, reward, _, _, over = self._choose(boards[active], active // EVAL_GAMES, u[:, 17:])
            going = ~over
            active = active[going]
            boards[active] = g.spawn(after[going], u[going, :17])
            scores[active] += reward[going]
            if time.perf_counter() - t0 > 0.01:
                yield None
                t0 = time.perf_counter()
        best = boards.max(1)[0]
        columns = [torch.ones_like(scores), scores, *((best >= e).long() for e in (9, 10, 11))]
        yield torch.stack(columns, 1).view(self.n, EVAL_GAMES, -1).sum(1).float().cpu()

    def evaluate(self, eval_seed=None):
        *_, result = self.evaluation(eval_seed)
        return result

    def state(self):
        tensors = {k: getattr(self, k).cpu() for k in ("counts", "weights", "boards", "scores", "previous")}
        return {"game": self.game, "method": self.method, "n": self.n, "seed": self.seed, "gen": self.gen,
                "step_in_gen": self.step_in_gen, "rng": self.rng.get_state(), **tensors}

    @classmethod
    def from_state(cls, s, device="cpu"):
        t = cls(s["method"], s["n"], s["seed"], device)
        for k in ("counts", "weights", "boards", "scores", "previous"):
            setattr(t, k, s[k].to(device, copy=True))
        t.rng.set_state(s["rng"])
        t.gen, t.step_in_gen = s["gen"], s["step_in_gen"]
        return t
