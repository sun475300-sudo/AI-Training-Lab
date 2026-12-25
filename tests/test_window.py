"""창 없이(dummy) 실제 버튼을 눌러 전체 흐름을 확인한다."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame  # noqa: E402

from app.window import App  # noqa: E402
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
    click(app, x + 14 + 62 + 20, 140 + 105)  # 화면 수 4
    assert app.count == 4
    click(app, x + 60, 140 + 230)  # 새로 시작
    run(app, lambda: app.session.trainer.gen == 1)
    click(app, x + 180, 140 + 230)  # 일시정지
    assert not app.running
    paused = app.session.total()
    app.tick(1)
    assert app.session.total() == paused

    again = App(Store(tmp_path), "cpu", 3)  # 프로그램을 다시 켠 상황
    click(again, x + 180, 140 + 230)  # 재개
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
    again = App(Store(tmp_path), "cpu", 3)
    again.toggle()
    assert again.session is None and "손상" in again.message
    again.draw()
