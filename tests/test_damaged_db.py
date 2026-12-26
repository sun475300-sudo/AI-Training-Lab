"""DB 파일이 손상되면 원인과 복구 방법을 안내하고, 파일은 건드리지 않는다."""
import os
import sqlite3
import sys

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pytest  # noqa: E402
import torch  # noqa: E402

import learning.session as session  # noqa: E402
import main  # noqa: E402
from learning.session import DamagedDB, Session, Store  # noqa: E402


@pytest.fixture
def db(tmp_path):
    store = Store(tmp_path)
    s = Session.start(store, "random", 8, 30, seed=1)
    counts = torch.zeros(8, len(s.game.FIELDS))
    evals = torch.ones(8, len(s.game.EVAL_FIELDS))
    for gen in range(1, 31):
        store.add_generation(s.run_id, gen, counts, evals, 0.0)
    s.save()
    s._lock.close()
    store.db.close()
    return tmp_path / "results" / "training.db"


@pytest.fixture
def at_tmp(tmp_path, monkeypatch):
    monkeypatch.setattr(session, "ROOT", tmp_path)
    monkeypatch.setattr(Store.__init__, "__defaults__", (tmp_path,))


def header(data):
    return b"not a database!!" + data[16:]


def middle(data):  # 앞부분은 멀쩡해 열리기는 하는 손상
    return data[:8192] + b"\xff" * (len(data) - 12288) + data[-4096:]


DAMAGE = {"header": header, "middle": middle, "cut": lambda d: d[:len(d) // 2], "empty": lambda d: b""}


@pytest.mark.parametrize("damage", DAMAGE.values(), ids=DAMAGE)
def test_damaged_file_is_reported_and_left_alone(db, damage):
    db.write_bytes(damage(db.read_bytes()))
    before = db.read_bytes()
    with pytest.raises(DamagedDB) as e:
        Store(db.parent.parent)
    assert str(db) in str(e.value) and "checkpoints" in str(e.value)
    assert db.read_bytes() == before
    db.rename(db.with_name("moved.db"))  # 안내가 떠 있는 동안에도 옮길 수 있다


def test_healthy_and_new_databases_open(db, tmp_path):
    assert Store(tmp_path).runs()[0]["gen"] == 30
    (tmp_path / "new" / "results").mkdir(parents=True)
    (tmp_path / "new" / "results" / "training.db").touch()  # 처음 켜다가 꺼진 경우
    assert Store(tmp_path / "new").runs() == []


def test_command_prints_the_guide(db, at_tmp, monkeypatch):
    db.write_bytes(header(db.read_bytes()))
    monkeypatch.setattr(sys, "argv", ["main.py", "evaluate", "--run", "1"])
    with pytest.raises(SystemExit) as e:
        main.main()
    assert str(db) in e.value.code


def test_window_shows_the_guide(db, at_tmp, monkeypatch):
    db.write_bytes(header(db.read_bytes()))
    shown = []
    monkeypatch.setattr(main, "show_error", shown.append)
    monkeypatch.setattr(sys, "argv", ["main.py"])
    with pytest.raises(SystemExit) as e:
        main.main()
    assert e.value.code == 1 and str(db) in shown[0]


def test_damage_found_while_running_is_reported_too(db, at_tmp, monkeypatch):
    def broken(store, *args):
        db.write_bytes(header(db.read_bytes()))
        store.db.close()
        store.db = sqlite3.connect(db)
        store.runs()
    monkeypatch.setattr("learning.evaluate.evaluate", broken)
    monkeypatch.setattr(sys, "argv", ["main.py", "evaluate", "--run", "1"])
    with pytest.raises(SystemExit) as e:
        main.main()
    assert str(db) in e.value.code


@pytest.mark.parametrize("action", ["train", "resume"])
def test_window_does_not_hide_damage(db, tmp_path, monkeypatch, action):
    from app.window import App
    app = App(Store(tmp_path), "cpu", 40)
    app.store.db.close()
    db.write_bytes(header(db.read_bytes()))
    app.store.db = sqlite3.connect(db)
    if action == "train":
        class Broken:
            finished, elapsed, game = False, 0.0, None
            advance = lambda self: app.store.runs()
        app.session, app.running = Broken(), True
    with pytest.raises(sqlite3.DatabaseError):
        app.tick(0.1) if action == "train" else app.resume_run(1)
