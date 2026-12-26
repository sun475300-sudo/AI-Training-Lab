import argparse
import os
import sqlite3
import sys

import torch


def show_error(message):
    """창 프로그램에는 콘솔이 없으므로 Windows에서는 알림창으로 보여준다."""
    if os.name == "nt":
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, message, "AI Training Lab", 0x40010)  # 오류 아이콘, 맨 앞
    else:
        print(message, file=sys.stderr)


def main():
    p = argparse.ArgumentParser(description="AI Training Lab")
    p.add_argument("command", nargs="?", choices=("gui", "compare", "bench", "evaluate"), default="gui")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--gens", type=int, help="세대 수 (기본 100, bench는 20)")
    p.add_argument("--game", choices=("piano", "typing", "2048"), default="piano", help="compare와 bench에서 쓸 과제")
    p.add_argument("--characters", type=int, default=32, help="compare에서 쓸 캐릭터 수")
    p.add_argument("--seeds", type=int, default=3, help="compare의 독립 실험 횟수")
    p.add_argument("--run", type=int, help="evaluate에서 다시 채점할 실행 번호")
    p.add_argument("--repeats", type=int, default=5, help="evaluate의 반복 횟수")
    a = p.parse_args()
    if a.gens is None:
        a.gens = 20 if a.command == "bench" else 100
    if min(a.gens, a.characters, a.repeats) < 1:
        p.error("--gens, --characters, --repeats는 1 이상이어야 합니다.")
    if a.command == "evaluate" and a.run is None:
        p.error("evaluate에는 --run 실행번호가 필요합니다.")
    if a.device == "cuda" and not torch.cuda.is_available():
        p.error("이 PyTorch에서 CUDA GPU를 쓸 수 없습니다. docs/사용설명서.md의 GPU 항목을 확인하세요.")
    torch.set_num_threads(1)  # 작은 신경망이라 스레드를 늘려도 빨라지지 않는다

    from learning.session import ROOT, DamagedDB, is_damage
    try:
        run(a)
    except (DamagedDB, sqlite3.DatabaseError) as e:
        if isinstance(e, sqlite3.DatabaseError):
            if not is_damage(e):
                raise
            e = DamagedDB(ROOT / "results" / "training.db")
        if a.command != "gui":
            sys.exit(str(e))
        show_error(str(e))
        sys.exit(1)


def run(a):
    from learning.session import Store
    store = Store()
    if a.command != "gui" and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if a.command == "bench":
        from learning.bench import bench
        bench(store, a.game, a.gens)
    elif a.command == "evaluate":
        from learning.evaluate import evaluate
        evaluate(store, a.run, a.repeats)
    elif a.command == "compare":
        from learning.compare import compare
        compare(store, a.game, a.characters, a.gens, a.seeds, a.device)
    else:
        from app.window import App
        App(store, a.device, a.gens).loop()


if __name__ == "__main__":
    main()
