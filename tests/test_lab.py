import csv

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from app.system import parse_nvidia_smi
from games import piano
from games.piano import FIELDS, KEYS, grade
from learning import bench as bench_module
from learning.evaluate import evaluate
from learning.session import Session, Store
from learning.trainer import BATCH, STEPS_PER_GEN, Trainer


def keys(*pressed):
    t = torch.zeros(KEYS)
    t[list(pressed)] = 1
    return t


@pytest.mark.parametrize("target, pressed, expected", [
    # attempts, exact, targets, hits, wrong, missing_only, extra_only, both
    ((0, 4, 7), (0, 4, 7), (1, 1, 3, 3, 0, 0, 0, 0)),
    ((0, 4, 7), (0, 4), (1, 0, 3, 2, 0, 1, 0, 0)),
    ((0, 4, 7), (0, 4, 7, 9), (1, 0, 3, 3, 1, 0, 1, 0)),
    ((0, 4, 7), (0, 5), (1, 0, 3, 1, 1, 0, 0, 1)),
    ((23,), (), (1, 0, 1, 0, 0, 1, 0, 0)),
    ((1,), range(24), (1, 0, 1, 1, 23, 0, 1, 0)),
])
def test_grading_fixed_answers(target, pressed, expected):
    assert tuple(grade(keys(*target), keys(*pressed)).tolist()) == expected


def test_train_and_eval_sets_do_not_overlap():
    train, held = ({tuple(p.nonzero().flatten().tolist()) for p in s} for s in piano.problem_sets())
    assert not train & held
    assert len(train) + len(held) == 24 + 276 + 2024


def test_every_chord_looks_different():
    assert len(torch.unique(torch.cat(piano.problem_sets()) @ piano.RENDER, dim=0)) == 2324


@pytest.mark.parametrize("method", ["random", "supervised", "rl"])
def test_counts_match_records(tmp_path, method):
    store = Store(tmp_path)
    s = Session.start(store, method, 4, 2, seed=1)
    for _ in range(STEPS_PER_GEN + 7):
        s.advance()
    assert s.total() == 4 * BATCH * (STEPS_PER_GEN + 7)
    while not s.finished:
        s.advance()
    s.advance()  # 끝난 뒤에는 횟수가 늘지 않는다
    totals = {f: store.total(s.run_id, f) for f in FIELDS}
    assert totals["attempts"] == s.total() == 4 * BATCH * STEPS_PER_GEN * 2
    assert totals["attempts"] == sum(totals[f] for f in ("exact", "missing_only", "extra_only", "both"))
    with open(store.export_csv(s.run_id), encoding="utf-8-sig") as f:
        assert sum(int(r["attempts"]) for r in csv.DictReader(f)) == totals["attempts"]


@pytest.mark.parametrize("method", ["supervised", "rl"])
def test_resume_equals_uninterrupted(tmp_path, method):
    a, b = Store(tmp_path / "a"), Store(tmp_path / "b")
    straight, cut = (Session.start(s, method, 3, 3, seed=5) for s in (a, b))
    while not straight.finished:
        straight.advance()
    for _ in range(STEPS_PER_GEN + 13):  # 세대 중간에서 끊는다
        cut.advance()
    cut.save()
    cut = Session.resume(b, cut.run_id)
    while not cut.finished:
        cut.advance()
    rows = [[tuple(r) for r in s.db.execute("SELECT * FROM records ORDER BY gen, character")] for s in (a, b)]
    assert rows[0] == rows[1]
    assert all(torch.equal(p, q) for p, q in zip(straight.trainer.params, cut.trainer.params))


def test_crash_between_record_and_checkpoint(tmp_path):
    store = Store(tmp_path)
    s = Session.start(store, "supervised", 2, 3, seed=1)
    s.save = lambda: None  # 기록 직후 꺼진 상황
    for _ in range(STEPS_PER_GEN):
        s.advance()
    r = Session.resume(store, s.run_id)
    assert r.trainer.gen == 0 and r.total() == store.total(s.run_id) == 0
    while not r.finished:
        r.advance()
    assert store.total(s.run_id) == 2 * BATCH * STEPS_PER_GEN * 3


def test_characters_learn_independently():
    """한 캐릭터의 가중치를 망가뜨려도 다른 캐릭터의 학습 결과는 같다."""
    a, b = Trainer("supervised", 3, 1), Trainer("supervised", 3, 1)
    with torch.no_grad():
        b.params[0][0] += 5
    for _ in range(20):
        a.step(), b.step()
    assert torch.equal(a.params[0][1:], b.params[0][1:])
    assert not torch.equal(a.params[0][0], b.params[0][0])


def test_rl_never_learns_from_missed_keys():
    """누르지 않은 건반의 정답은 강화학습 기울기에 들어가지 않는다."""
    t = Trainer("rl", 1, 1)
    t.step()
    bias_grad = t.params[3].grad.clone()
    pressed_any = torch.zeros(KEYS, dtype=torch.bool)
    t2 = Trainer("rl", 1, 1)
    original = piano.grade
    try:
        def spy(targets, pressed):
            pressed_any.logical_or_(pressed.bool().any(1)[0])
            return original(targets, pressed)
        piano.grade = spy
        t2.step()
    finally:
        piano.grade = original
    assert not pressed_any.all()
    assert (bias_grad[0, 0][~pressed_any] == 0).all()


@pytest.mark.parametrize("method, gens", [("supervised", 15), ("rl", 25)])
def test_learning_beats_random_on_held_out(method, gens):
    def rate(t):
        e = t.evaluate()
        return (e[:, 1] / e[:, 0]).mean().item()
    t = Trainer(method, 4, 3)
    assert rate(t) < 0.02
    for t.gen in range(gens):
        for _ in range(STEPS_PER_GEN):
            t.step()
    assert rate(t) > 0.2 > rate(Trainer("random", 4, 3))


def test_parse_nvidia_smi():
    assert parse_nvidia_smi("37, 2048, 8192\n") == ("37%", "2.0/8GB")


@pytest.mark.parametrize("method", ["random", "supervised", "rl"])
def test_cuda_path_never_mixes_devices(monkeypatch, method):
    """GPU 없이 가상 CUDA 텐서로 학습 경로를 따라간다. CPU 텐서가 섞이면 실패한다.
    역전파는 실제 CUDA가 있어야 해서 빈 기울기로 대신하며, 속도와 값은 확인하지 못한다."""
    sets = piano.problem_sets()
    monkeypatch.setattr(piano, "problem_sets", lambda: sets)
    monkeypatch.setattr(torch.Tensor, "item", lambda self: 0.12)  # 가상 텐서에는 값이 없다
    with FakeTensorMode(allow_non_fake_inputs=True):
        t = Trainer(method, 3, 1, "cuda")
        monkeypatch.setattr(torch.Tensor, "backward",
                            lambda self: [setattr(p, "grad", torch.zeros_like(p)) for p in t.params])
        t.step()
        t.step()
        assert t.counts.device.type == t.params[0].device.type == t.last[1].device.type == "cuda"
        assert t.evaluate().device.type == "cpu"
        assert t.state()["counts"].device.type == "cpu"


def test_evaluate_reproduces_record_without_changing_it(tmp_path):
    store = Store(tmp_path)
    s = Session.start(store, "supervised", 3, 12, seed=2)
    while not s.finished:
        s.advance()
    before = store.checkpoint_path(1).read_bytes(), list(map(tuple, store.db.execute("SELECT * FROM records")))
    status, exact = evaluate(store, 1, 3)
    assert status == "일치"
    assert abs(exact - s.curve[-1][1]) < 0.05
    assert before == (store.checkpoint_path(1).read_bytes(), list(map(tuple, store.db.execute("SELECT * FROM records"))))
    with store.db:  # 기록을 고치면 알아챈다
        store.db.execute("UPDATE records SET eval_exact=eval_exact+1 WHERE gen=12 AND character=0")
    assert evaluate(store, 1, 1)[0] == "불일치"


def test_evaluate_missing_run(tmp_path):
    with pytest.raises(SystemExit):
        evaluate(Store(tmp_path), 99, 1)


def test_bench_appends_real_measurements(tmp_path):
    threads = torch.get_num_threads()
    store = Store(tmp_path)
    for _ in range(2):
        rows = bench_module.bench(store, 1, counts=(1, 2), seconds=0.02)
    assert all(0 < r[6] <= r[5] <= r[7] for r in rows)
    assert torch.get_num_threads() == threads
    with open(store.results / "bench.csv", encoding="utf-8-sig") as f:
        assert len(list(csv.DictReader(f))) == 2 * len(rows)
