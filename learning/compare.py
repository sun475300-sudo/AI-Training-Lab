"""세 학습 방식을 서로 다른 시드로 여러 번 돌려 비교한다. 개선이 없으면 실패로 표시한다."""
import statistics
import time

from learning.session import Session
from learning.trainer import METHODS


def compare(store, characters, gens, seeds, device):
    if seeds < 3:
        raise SystemExit("독립 실험은 3회 이상이어야 합니다.")
    finals, ids = {}, []
    for method in METHODS:
        finals[method] = []
        for seed in range(seeds):
            s, t0 = Session.start(store, method, characters, gens, device, seed), time.perf_counter()
            while not s.finished:
                s.advance()
                s.elapsed = time.perf_counter() - t0
            last = store.generations(s.run_id)[-1]
            first, final = s.curve[0][1], s.curve[-1][1]
            finals[method].append((first, final))
            ids.append(s.run_id)
            print(f"#{s.run_id} {METHODS[method]} 시드 {seed}: 평가 정답률 {first:.1%} -> {final:.1%} | "
                  f"음표 적중 {last['eval_hits'] / last['eval_targets']:.1%} | "
                  f"문제당 오답 건반 {last['eval_wrong'] / last['eval_problems']:.2f}개 | "
                  f"연습 {s.total():,}문제, 초당 {s.total() / s.elapsed:,.0f}문제", flush=True)
    ceiling = max(final for _, final in finals["random"])
    print()
    for method, pairs in finals.items():
        scores = [f for _, f in pairs]
        verdict = "기준" if method == "random" else \
            "개선" if all(final > first and final > ceiling for first, final in pairs) else "실패(개선 없음)"
        print(f"{METHODS[method]}: 평균 {statistics.mean(scores):.1%}, 표준편차 {statistics.stdev(scores):.1%} ({seeds}회) -> {verdict}")
    print("그래프:", store.export_html(ids))
