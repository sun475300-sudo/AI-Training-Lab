"""세 학습 방식을 서로 다른 시드로 여러 번 돌려 비교한다. 개선이 없으면 실패로 표시한다."""
import statistics
import time

from games import GAMES, METHOD_NAMES
from learning.session import Session


def compare(store, game, characters, gens, seeds, device):
    if seeds < 3:
        raise SystemExit("독립 실험은 3회 이상이어야 합니다.")
    task, finals, ids = GAMES[game], {}, []
    show = task.show
    for method in task.METHODS:
        finals[method] = []
        for seed in range(seeds):
            s, t0 = Session.start(store, method, characters, gens, device, seed, game), time.perf_counter()
            while not s.finished:
                s.advance()
                s.elapsed = time.perf_counter() - t0
            last = store.generations(s.run_id)[-1]
            first, final = s.curve[0][1], s.curve[-1][1]
            finals[method].append((first, final))
            ids.append(s.run_id)
            detail = f"문제당 오답 {last['eval_wrong'] / last['eval_problems']:.2f}개" if "eval_wrong" in last else \
                f"512 도달 {last['eval_reach_512'] / last['eval_games']:.0%}"
            print(f"#{s.run_id} {METHOD_NAMES[method]} 시드 {seed}: 평가 {task.SCORE_NAME} {show(first)} -> {show(final)} | {detail} | "
                  f"연습 {s.total():,}{task.UNIT}, 초당 {s.total() / s.elapsed:,.0f}{task.UNIT}", flush=True)
    ceiling = max(final for _, final in finals["random"])
    print()
    for method, pairs in finals.items():
        scores = [f for _, f in pairs]
        verdict = "기준" if method == "random" else \
            "개선" if all(final > first + task.MIN_GAIN and final > ceiling for first, final in pairs) else "실패(개선 없음)"
        print(f"{METHOD_NAMES[method]}: 평균 {show(statistics.mean(scores))}, 표준편차 {show(statistics.stdev(scores))} ({seeds}회) -> {verdict}")
    print("그래프:", store.export_html(ids))
