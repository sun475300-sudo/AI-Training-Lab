"""저장된 학습 결과를 학습 없이 다시 채점한다. 기록과 저장본은 바꾸지 않는다."""
import csv
import statistics

from games.piano import FIELDS, KEYS, NAMES
from learning.trainer import METHODS


def rates(counts):
    """FIELDS 합계 -> (완전 정답률, 맞힌 음표, 누른 건반 중 정답, 문제당 오답 건반)."""
    c = dict(zip(FIELDS, counts.tolist()))
    pressed = c["hits"] + c["wrong"]
    return (c["exact"] / c["attempts"], c["hits"] / c["targets"], c["hits"] / pressed if pressed else 0.0,
            c["wrong"] / c["attempts"])


def recheck(store, run_id, trainer):
    """DB에 적힌 마지막 평가 성적이 저장본에서 똑같이 다시 나오는지 확인한다. 확인할 수 없으면 이유를 돌려준다."""
    if trainer.step_in_gen:
        return "확인 안 함(세대 중간에 저장됨)"
    if trainer.device != store.run(run_id)["device"]:
        return "확인 안 함(학습한 장치와 다름)"
    saved = [tuple(r) for r in store.db.execute(
        "SELECT eval_problems, eval_exact, eval_targets, eval_hits, eval_wrong FROM records "
        "WHERE run_id=? AND gen=? ORDER BY character", (run_id, trainer.gen))]
    return "일치" if saved == [tuple(map(int, r)) for r in trainer.evaluate()[:, :5].tolist()] else "불일치"


def evaluate(store, run_id, repeats):
    run = store.run(run_id)
    if not run or not store.checkpoint_path(run_id).exists():
        raise SystemExit(f"실행 #{run_id}의 저장본이 없습니다.")
    trainer, _ = store.load_trainer(run_id)
    overlap = {tuple(p) for p in trainer.train_set.tolist()} & {tuple(p) for p in trainer.eval_set.tolist()}
    status = recheck(store, run_id, trainer)
    print(f"실행 #{run_id}: {METHODS[run['method']]}, 캐릭터 {trainer.n}개, {trainer.gen}세대")
    print(f"학습·평가 문제 중복: {len(overlap)}개 | 기록된 성적 재현: {status}")

    # 학습 중에 쓴 적 없는 잡음으로 반복해서 잰다
    held = [trainer.answer(trainer.eval_set, trainer.noise_seed + 1 + r) for r in range(repeats)]
    train = trainer.answer(trainer.train_set, trainer.noise_seed + 1)[0]
    per_repeat = [rates(result.sum((0, 1)))[0] for result, _ in held]
    result = sum(r for r, _ in held)
    exact, recall, precision, wrong = rates(result.sum((0, 1)))
    spread = f" (반복 표준편차 {statistics.stdev(per_repeat):.2%})" if repeats > 1 else ""
    print(f"\n평가 문제, 새 잡음 {repeats}회: 정답률 {exact:.1%}{spread}")
    print(f"맞힌 음표 {recall:.1%} | 누른 건반 중 정답 {precision:.1%} | 문제당 오답 건반 {wrong:.2f}개")
    print(f"학습에 쓴 문제의 정답률 {rates(train.sum((0, 1)))[0]:.1%}")
    size = trainer.eval_set.sum(1)
    for n in (1, 2, 3):
        part = result[:, size == n]
        print(f"  {n}음 문제 {part.shape[1]}개: 정답률 {rates(part.sum((0, 1)))[0]:.1%}")
    missed = sum(((trainer.eval_set == 1) & (p == 0)).sum((0, 1)) for _, p in held)
    asked = trainer.eval_set.sum(0) * trainer.n * repeats
    worst = sorted(range(KEYS), key=lambda k: -(missed[k] / asked[k]).item())[:3]
    print("자주 놓친 건반: " + ", ".join(
        f"{NAMES[k % 12]}({4 + k // 12}옥타브) {missed[k] / asked[k]:.1%}" for k in worst))

    path = store.results / f"evaluate_{run_id}.csv"
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        out = csv.writer(f)
        out.writerow(("character", "exact_rate", "note_recall", "press_precision", "wrong_per_problem"))
        out.writerows((i, *(round(v, 5) for v in rates(c))) for i, c in enumerate(result.sum(1)))
    print("캐릭터별 결과:", path)
    return status, exact
