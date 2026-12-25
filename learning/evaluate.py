"""저장된 학습 결과를 학습 없이 다시 채점한다. 기록과 저장본은 바꾸지 않는다."""
import csv
import statistics

from games import GAMES, METHOD_NAMES
from games.piano import FIELDS
from learning.session import TABLES


def rates(counts):
    """FIELDS 합계 -> (완전 정답률, 맞힌 글쇠, 누른 글쇠 중 정답, 문제당 오답 글쇠)."""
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
        f"SELECT {', '.join(GAMES[trainer.game].EVAL_FIELDS)} FROM {TABLES[trainer.game]} "
        "WHERE run_id=? AND gen=? ORDER BY character", (run_id, trainer.gen))]
    return "일치" if saved == [tuple(map(int, r)) for r in trainer.evaluate().tolist()] else "불일치"


def evaluate(store, run_id, repeats):
    run = store.run(run_id)
    if not run or not store.checkpoint_path(run_id).exists():
        raise SystemExit(f"실행 #{run_id}의 저장본이 없습니다.")
    trainer, _ = store.load_trainer(run_id)
    status = recheck(store, run_id, trainer)
    print(f"실행 #{run_id}: {GAMES[run['game']].TITLE} {METHOD_NAMES[run['method']]}, 캐릭터 {trainer.n}개, {trainer.gen}세대")
    print(f"기록된 성적 재현: {status}")
    header, rows, score = (_games if run["game"] == "2048" else _problems)(trainer, repeats)
    path = store.results / f"evaluate_{run_id}.csv"
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        out = csv.writer(f)
        out.writerow(("character", *header))
        out.writerows((i, *(round(v, 5) for v in row)) for i, row in enumerate(rows))
    print("캐릭터별 결과:", path)
    return status, score


def _games(trainer, repeats):
    """2048: 학습 중 평가에 쓴 적 없는 새 게임으로 잰다."""
    seeds = [trainer.seed + 2_000_003 + r for r in range(repeats)]
    results = [trainer.evaluate(s).double() for s in seeds]
    total = sum(results)
    mean = [(r[:, 1].sum() / r[:, 0].sum()).item() for r in results]
    games, score, *reach = total.sum(0).tolist()
    spread = f" (반복 표준편차 {statistics.stdev(mean):,.0f}점)" if repeats > 1 else ""
    print(f"\n새 게임 {games:,.0f}판: 평균 {score / games:,.0f}점{spread}")
    for tile, n in zip((512, 1024, 2048), reach):
        print(f"  {tile} 이상 도달: {n / games:.1%}")
    header = ("mean_score", "reach_512", "reach_1024", "reach_2048")
    return header, (total[:, 1:] / total[:, :1]).tolist(), score / games


def _problems(trainer, repeats):
    """피아노·타자: 학습에 쓰지 않은 문제를 새 잡음으로 잰다."""
    task = trainer.task
    overlap = {tuple(p) for p in trainer.train_set.tolist()} & {tuple(p) for p in trainer.eval_set.tolist()}
    print(f"학습·평가 문제 중복: {len(overlap)}개")

    held = [trainer.answer(trainer.eval_set, trainer.eval_images, trainer.noise_seed + 1 + r) for r in range(repeats)]
    train = trainer.answer(trainer.train_set, trainer.train_images, trainer.noise_seed + 1)[0]
    per_repeat = [rates(result.sum((0, 1)))[0] for result, _ in held]
    result = sum(r for r, _ in held)
    exact, recall, precision, wrong = rates(result.sum((0, 1)))
    spread = f" (반복 표준편차 {statistics.stdev(per_repeat):.2%})" if repeats > 1 else ""
    print(f"\n평가 문제, 새 잡음 {repeats}회: 정답률 {exact:.1%}{spread}")
    print(f"맞힌 글쇠 {recall:.1%} | 누른 글쇠 중 정답 {precision:.1%} | 문제당 오답 글쇠 {wrong:.2f}개")
    print(f"학습에 쓴 문제의 정답률 {rates(train.sum((0, 1)))[0]:.1%}")
    size = trainer.eval_set.sum(1)
    for n, name in task.SIZES.items():
        part = result[:, size == n]
        print(f"  {name} {part.shape[1]}개: 정답률 {rates(part.sum((0, 1)))[0]:.1%}")
    missed = sum(((trainer.eval_set == 1) & (p == 0)).sum((0, 1)) for _, p in held)
    asked = trainer.eval_set.sum(0) * trainer.n * repeats
    worst = sorted(range(task.KEYS), key=lambda k: -(missed[k] / asked[k]).item())[:3]
    print("자주 놓친 글쇠: " + ", ".join(
        f"{task.key_name(k)} {missed[k] / asked[k]:.1%}" for k in worst))

    header = ("exact_rate", "key_recall", "press_precision", "wrong_per_problem")
    return header, [rates(c) for c in result.sum(1)], exact
