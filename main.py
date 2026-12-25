import argparse
import sys

import torch


def main():
    p = argparse.ArgumentParser(description="AI Training Lab")
    p.add_argument("command", nargs="?", choices=("gui", "compare"), default="gui")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--gens", type=int, default=100, help="목표 세대 수")
    p.add_argument("--characters", type=int, default=32, help="compare에서 쓸 캐릭터 수")
    p.add_argument("--seeds", type=int, default=3, help="compare의 독립 실험 횟수")
    a = p.parse_args()
    if a.gens < 1 or a.characters < 1:
        p.error("--gens와 --characters는 1 이상이어야 합니다.")
    if a.device == "cuda" and not torch.cuda.is_available():
        p.error("이 PyTorch에서 CUDA GPU를 쓸 수 없습니다. docs/사용설명서.md의 GPU 항목을 확인하세요.")
    torch.set_num_threads(1)  # 작은 신경망이라 스레드를 늘려도 빨라지지 않는다

    from learning.session import Store
    store = Store()
    if a.command == "compare":
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8")
        from learning.compare import compare
        compare(store, a.characters, a.gens, a.seeds, a.device)
    else:
        from app.window import App
        App(store, a.device, a.gens).loop()


if __name__ == "__main__":
    main()
