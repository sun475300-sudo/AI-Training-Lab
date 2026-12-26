"""CPU와 GPU의 학습 처리량·메모리·성적을 같은 조건(시드, 문제, 배치)에서 잰다."""
import csv
import os
import platform
import statistics
import time

import psutil
import torch

from games import GAMES, METHOD_NAMES
from learning.trainer import create

COUNTS = (1, 16, 32, 64, 256, 1024)
WARMUP, REPEATS, SECONDS = 10, 3, 0.7
FIELDS = ("measured_at", "game", "device", "hardware", "torch", "characters", "median_per_sec", "min_per_sec", "max_per_sec",
          "gpu_peak_mb", "process_ram_mb")


def configs():
    """(이름, 장치, CPU 스레드 수). CPU는 1스레드와 전체 코어를 모두 재서 빠른 쪽과 비교한다."""
    cores = psutil.cpu_count(logical=False) or os.cpu_count()
    found = [("CPU 1스레드", "cpu", 1)]
    if cores > 1:
        found.append((f"CPU {cores}스레드", "cpu", cores))
    if torch.cuda.is_available():
        found.append(("GPU", "cuda", 1))
    return found


def _main_method(game):
    return "supervised" if "supervised" in GAMES[game].METHODS else "rl"


def _sync(device):
    if device == "cuda":  # GPU 연산은 비동기라 끝날 때까지 기다려야 시간이 맞다
        torch.cuda.synchronize()


def _steps(trainer, steps):
    _sync(trainer.device)
    t0 = time.perf_counter()
    for _ in range(steps):
        trainer.step()
    _sync(trainer.device)
    return time.perf_counter() - t0


def throughput(game, device, threads, characters, seconds=SECONDS):
    """초당 연습 횟수(문제 또는 수) REPEATS회와 GPU 최대 메모리(MB)."""
    torch.set_num_threads(threads)
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    trainer = create(game, _main_method(game), characters, 0, device)
    _steps(trainer, WARMUP)
    steps = max(5, round(seconds / (_steps(trainer, WARMUP) / WARMUP)))
    rates = []
    for _ in range(REPEATS):
        before = trainer.counts[:, 0].sum().item()
        took = _steps(trainer, steps)
        rates.append((trainer.counts[:, 0].sum().item() - before) / took)
    return rates, torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None


def score(game, device, threads, method, characters, gens):
    """같은 시드로 학습한 뒤의 평가 성적과 걸린 시간."""
    torch.set_num_threads(threads)
    trainer, seconds = create(game, method, characters, 0, device), 0.0
    for trainer.gen in range(gens):
        seconds += _steps(trainer, trainer.steps_per_gen)
    e = trainer.evaluate()
    num, den = (GAMES[game].EVAL_FIELDS.index(f) for f in GAMES[game].SCORE)
    return (e[:, num].sum() / e[:, den].sum()).item(), seconds


def bench(store, game, gens, counts=COUNTS, seconds=SECONDS):
    task = GAMES[game]
    before = torch.get_num_threads()
    gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else None
    cpu = platform.processor() or platform.machine()
    print(f"CPU: {cpu} | GPU: {gpu or '없음'} | PyTorch {torch.__version__}")
    print(f"{task.TITLE} {METHOD_NAMES[_main_method(game)]}, 구성마다 {REPEATS}회 측정한 중앙값 (최소~최대)\n")
    rows, medians = [], {}
    try:
        for n in counts:
            for name, device, threads in configs():
                rates, peak = throughput(game, device, threads, n, seconds)
                medians[n, name] = statistics.median(rates)
                ram = psutil.Process().memory_info().rss / 2**20
                rows.append((time.strftime("%Y-%m-%d %H:%M:%S"), game, name, gpu if device == "cuda" else cpu, torch.__version__, n,
                             round(medians[n, name]), round(min(rates)), round(max(rates)),
                             "" if peak is None else round(peak, 1), round(ram)))
                print(f"캐릭터 {n:>4}개 | {name:<10} | 초당 {medians[n, name]:>11,.0f}{task.UNIT} ({min(rates):,.0f}~{max(rates):,.0f})"
                      + (f" | GPU 메모리 {peak:.0f}MB" if peak is not None else ""), flush=True)
            if gpu:
                ratio = medians[n, "GPU"] / max(v for (m, name), v in medians.items() if m == n and name != "GPU")
                print(f"  -> GPU가 가장 빠른 CPU 구성의 {ratio:.2f}배")
        print(f"\n성적 확인: 캐릭터 32개, {gens}세대, 같은 시드")
        for method in task.METHODS[1:]:  # 무작위는 뺀다
            for name, device, threads in configs():
                rate, took = score(game, device, threads, method, 32, gens)
                print(f"{METHOD_NAMES[method]} | {name:<10} | 평가 {task.SCORE_NAME} {task.show(rate)} | 학습 {took:.1f}초", flush=True)
    finally:
        torch.set_num_threads(before)
    if not gpu:
        print("\nCUDA GPU를 쓸 수 없어 CPU만 쟀습니다. GPU와의 비교 결과는 없습니다.")
    path = store.results / f"bench_{game}.csv"
    is_new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8-sig" if is_new else "utf-8") as f:
        out = csv.writer(f)
        if is_new:
            out.writerow(FIELDS)
        out.writerows(rows)
    print("측정 기록:", path)
    return rows
