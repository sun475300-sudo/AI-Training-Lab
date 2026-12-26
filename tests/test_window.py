"""창 없이(dummy) 실제 버튼을 눌러 전체 흐름을 확인한다."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame  # noqa: E402
import pytest  # noqa: E402

from app.cards import key_states  # noqa: E402
from app.window import App, nice_top  # noqa: E402
from games import GAMES, hangul  # noqa: E402
from learning.session import Store  # noqa: E402


def click(app, x, y):
    app.draw()
    assert app.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(x, y)))


def run(app, until):
    for _ in range(3000):
        app.tick(1 / 60)
        app.draw()
        if until():
            return
    raise AssertionError("제한 안에 끝나지 않음")


def test_start_pause_restart_resume_finish(tmp_path):
    app = App(Store(tmp_path), "cpu", 3)
    x = app.screen.get_width() - 356
    click(app, x + 70 + 51 + 20, 140 + 100)  # 화면 수 4
    assert app.count == 4
    click(app, x + 60, 140 + 220)  # 새로 시작
    run(app, lambda: app.session.trainer.gen == 1)
    click(app, x + 180, 140 + 220)  # 일시정지
    assert not app.running
    paused = app.session.total()
    app.tick(1)
    assert app.session.total() == paused

    app.session = None
    again = App(Store(tmp_path), "cpu", 3)  # 프로그램을 다시 켠 상황
    click(again, x + 180, 140 + 220)  # 재개
    assert again.running and again.session.total() == paused
    run(again, lambda: again.session.finished)
    again.tick(0)
    assert again.session.total() == again.store.total(again.session.run_id) == 4 * 16 * 50 * 3
    click(again, 330, 20)  # 결과 탭
    click(again, 80, again.screen.get_height() - 48)  # CSV
    assert (tmp_path / "results" / "run_1.csv").exists()


def test_broken_checkpoint_does_not_crash(tmp_path):
    app = App(Store(tmp_path), "cpu", 3)
    app.count = 1
    app.start()
    app.store.checkpoint_path(1).write_bytes(b"broken")
    app.session = None
    again = App(Store(tmp_path), "cpu", 3)
    again.toggle()
    assert again.session is None and "손상" in again.message
    again.draw()


@pytest.mark.parametrize("column, key", list(enumerate(GAMES)))
def test_each_game_runs_and_shows_results(tmp_path, column, key):
    app = App(Store(tmp_path), "cpu", 2)
    x = app.screen.get_width() - 356
    app.draw()  # 시작 전 화면
    click(app, x + 70 + column * 85 + 20, 140 + 25)
    assert app.game_key == key and app.method in GAMES[key].METHODS
    app.count = 2
    click(app, x + 60, 140 + 220)
    assert app.session.game is GAMES[key]
    run(app, lambda: app.shown and app.session.total() > 0)
    app.running = False
    for name in ("결과", "연습실"):
        app.open_tab(name)
        app.draw()
    assert app.store.runs()[0]["game"] == key


def test_unsupported_method_is_not_clickable(tmp_path):
    app = App(Store(tmp_path), "cpu", 2)
    x = app.screen.get_width() - 356
    app.pick(game_key="2048")
    assert app.method == "rl"
    click(app, x + 70 + 85 + 20, 140 + 62)  # 지도학습
    assert app.method == "rl"


def test_repeated_letter_key_shows_worst_state():
    """'각'은 ㄱ을 두 번 쓴다. 하나만 맞히면 놓침으로 보여야 한다."""
    first, last = (a for a, key in enumerate(hangul.ACTION_KEYS) if key == "ㄱ")
    target = [a in (first, last) for a in range(len(hangul.ACTION_KEYS))]
    assert key_states(target, target)["ㄱ"] == "hit"
    assert key_states(target, [a == first for a in range(len(target))])["ㄱ"] == "missed"
    assert key_states([a == first for a in range(len(target))], target)["ㄱ"] == "wrong"


def test_chart_top():
    assert [nice_top(v) for v in (0, 1, 1100, 2400, 7300)] == [1, 1, 2000, 2500, 10000]


def test_a_run_open_in_another_window_cannot_be_resumed(tmp_path):
    first = App(Store(tmp_path), "cpu", 5)
    first.count = 1
    first.start()
    second = App(Store(tmp_path), "cpu", 5)
    second.toggle()
    assert second.session is None and "다른 창" in second.message
    first.session = None  # 첫 창을 닫음
    second.toggle()
    assert second.running
