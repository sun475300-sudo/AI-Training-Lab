import io
import random

import pytest
import torch

from games import merge2048 as g
from learning.td2048 import GAMES, Trainer2048


def slow_move(board, direction):
    """표를 쓰지 않는 순수 파이썬 구현. 비교용."""
    out, score = [0] * 16, 0
    for i in range(4):
        cells = [i * 4 + j if direction < 2 else j * 4 + i for j in range(4)]
        if direction in (g.RIGHT, g.DOWN):
            cells.reverse()
        merged, can_merge = [], False
        for t in (board[c] for c in cells if board[c]):
            if can_merge and merged[-1] == t:
                merged[-1] += 1
                score += 2 ** merged[-1]
                can_merge = False
            else:
                merged.append(t)
                can_merge = True
        for c, t in zip(cells, merged):
            out[c] = t
    return out, score


def move(cells, direction):
    after, reward, legal = g.moves(torch.tensor([cells]))
    return after[0, direction].tolist(), reward[0, direction].item(), legal[0, direction].item()


@pytest.mark.parametrize("row, expected, score", [
    ([1, 1, 1, 1], [2, 2, 0, 0], 8),
    ([2, 1, 1, 0], [2, 2, 0, 0], 4),  # 방금 합친 타일은 다시 합치지 않는다
    ([1, 1, 2, 0], [2, 2, 0, 0], 4),
    ([0, 3, 0, 3], [4, 0, 0, 0], 16),
    ([1, 2, 1, 2], [1, 2, 1, 2], 0),
])
def test_known_rows(row, expected, score):
    assert move(row + [0] * 12, g.LEFT) == (expected + [0] * 12, score, row != expected)


def test_directions():
    board = [1, 0, 0, 1] + [0] * 8 + [1, 0, 0, 0]
    at = lambda **cells: [cells.get(f"c{i}", 0) for i in range(16)]
    assert move(board, g.LEFT)[0] == at(c0=2, c12=1)
    assert move(board, g.RIGHT)[0] == at(c3=2, c15=1)
    assert move(board, g.UP)[0] == at(c0=2, c3=1)
    assert move(board, g.DOWN)[0] == at(c12=2, c15=1)


def test_matches_slow_implementation():
    rnd = random.Random(1)
    boards = [[rnd.choice((0, 0, 1, 1, 2, 3, rnd.randint(1, 11))) for _ in range(16)] for _ in range(500)]
    after, reward, legal = g.moves(torch.tensor(boards))
    for i, b in enumerate(boards):
        for d in range(4):
            out, score = slow_move(b, d)
            assert (after[i, d].tolist(), reward[i, d].item(), legal[i, d].item()) == (out, score, out != b)


def test_spawn_adds_one_tile_with_right_odds():
    board = torch.tensor([[1] * 12 + [0] * 4]).repeat(20000, 1)
    new = g.spawn(board, torch.rand(20000, 17, generator=torch.Generator().manual_seed(1)))
    changed = new != board
    assert (changed.sum(1) == 1).all() and not changed[:, :12].any()
    assert (new[changed] == 2).float().mean().item() == pytest.approx(0.1, abs=0.01)
    assert changed[:, 12:].float().mean(0).tolist() == pytest.approx([0.25] * 4, abs=0.02)


@pytest.mark.parametrize("method", g.METHODS)
def test_moves_are_legal_and_counts_add_up(method):
    t = Trainer2048(method, 3, 1)
    moves = ended = score = 0
    for _ in range(400):
        before, before_score = t.boards.clone(), t.scores.clone()
        t.step()
        legal = g.moves(before)[2]
        over = ~legal.any(1)
        moves, ended, score = moves + (~over).sum().item(), ended + over.sum().item(), score + before_score[over].sum().item()
        action = t.last[1]
        assert ((action == -1) == over[::GAMES]).all()
        played = action >= 0
        assert legal[::GAMES][played].gather(1, action[played][:, None]).all()
        assert (t.scores[over] == 0).all()
    total = dict(zip(g.FIELDS, t.counts.sum(0).tolist()))
    assert (total["moves"], total["games"], total["score"]) == (moves, ended, score)
    assert moves + ended == 400 * 3 * GAMES and ended > 0
    assert total["games"] >= total["reach_256"] >= total["reach_512"] >= total["reach_1024"] >= total["reach_2048"]


@pytest.mark.parametrize("method", g.METHODS)
def test_resume_equals_uninterrupted(method):
    a, b = Trainer2048(method, 2, 5), Trainer2048(method, 2, 5)
    for i in range(300):
        a.step()
        b.step()
        if i == 137:  # 게임 중간에서 저장
            f = io.BytesIO()
            torch.save(b.state(), f)
            f.seek(0)
            b = Trainer2048.from_state(torch.load(f, weights_only=True))
    for k, v in a.state().items():
        assert torch.equal(v, b.state()[k]) if isinstance(v, torch.Tensor) else v == b.state()[k]
    assert torch.equal(a.evaluate(), b.evaluate())


def test_characters_are_independent():
    a, b = Trainer2048("rl", 3, 1), Trainer2048("rl", 3, 1)
    b.weights[0] = torch.rand(b.weights.shape[1], generator=torch.Generator().manual_seed(1)) * 100
    for _ in range(100):
        a.step(), b.step()
    assert torch.equal(a.weights[1:], b.weights[1:]) and not torch.equal(a.weights[0], b.weights[0])
    first, second = a.evaluate(), b.evaluate()
    assert torch.equal(first[1:], second[1:]) and not torch.equal(first[0], second[0])


def test_evaluation_is_repeatable_and_does_not_train():
    t = Trainer2048("rl", 2, 1)
    before = t.state()
    chunks = list(t.evaluation())
    assert all(c is None for c in chunks[:-1]) and chunks[-1].shape == (2, len(g.EVAL_FIELDS))
    assert torch.equal(chunks[-1], t.evaluate()) and not torch.equal(chunks[-1], t.evaluate(eval_seed=9))
    assert all(torch.equal(v, t.state()[k]) for k, v in before.items() if isinstance(v, torch.Tensor))


def test_learning_beats_random_and_untrained():
    def average(t):
        e = t.evaluate(eval_seed=77).sum(0)
        return (e[1] / e[0]).item()
    t = Trainer2048("rl", 8, 3)
    untrained = average(t)
    for _ in range(4000):
        t.step()
    assert average(t) > untrained + g.MIN_GAIN
    assert average(t) > 2 * average(Trainer2048("random", 8, 3))


def test_rejects_supervised():
    with pytest.raises(ValueError):
        Trainer2048("supervised", 1, 1)
