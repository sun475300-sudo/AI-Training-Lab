"""실행 1회의 진행, 기록(SQLite), 학습 저장본(checkpoints)을 함께 관리한다."""
import csv
import os
import sqlite3
import sys
import time
from pathlib import Path

import torch

from games import GAMES, METHOD_NAMES
from learning.trainer import create, restore

# 실행 파일로 묶으면 기록을 실행 파일 옆에 둔다. 그래야 폴더째 옮길 수 있다.
ROOT = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent.parent
KEY = ("run_id", "gen", "character")
# 피아노와 타자는 기록 항목이 같아 표를 함께 쓴다.
TABLES = {"piano": "records", "typing": "records", "2048": "records_2048"}


def columns(game):
    return (*KEY, *GAMES[game].FIELDS, *GAMES[game].EVAL_FIELDS)


def ratio(row, pair):
    """(분자, 분모) 항목 이름으로 비율이나 평균을 구한다. 분모가 0이면 None."""
    return row[pair[0]] / row[pair[1]] if row[pair[1]] else None


class RunInUse(Exception):
    pass


class DamagedDB(Exception):
    def __init__(self, path):
        super().__init__(
            f"학습 기록 파일이 손상되어 열 수 없습니다.\n{path}\n\n"
            "이 파일은 고치거나 지우지 않고 그대로 두었습니다. 프로그램을 모두 닫고 다음 중 하나를 하세요.\n\n"
            "- 백업이 있으면: results와 checkpoints 폴더를 함께 백업한 것으로 바꿉니다.\n"
            "- 백업이 없으면: 두 폴더를 함께 다른 곳으로 옮긴 뒤 다시 켭니다. 새 기록으로 시작합니다.\n\n"
            "한 폴더만 옮기면 새 실행이 이전 학습 저장본을 덮어쓸 수 있습니다.")


def is_damage(e):
    """잠금이나 디스크 부족이 아니라 DB 파일 내용이 깨져서 난 오류인지."""
    return getattr(e, "sqlite_errorcode", 0) & 0xFF in (sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB)


def lock_file(path):
    """다른 창이나 명령이 쓰는 중이면 RunInUse. 프로그램이 강제로 꺼져도 운영체제가 잠금을 풀어 준다."""
    f = open(path, "a+b")
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        raise RunInUse(path) from None
    return f


class Store:
    def __init__(self, root=ROOT):
        self.results, self.checkpoints = Path(root) / "results", Path(root) / "checkpoints"
        self.results.mkdir(parents=True, exist_ok=True)
        self.checkpoints.mkdir(parents=True, exist_ok=True)
        path = self.results / "training.db"
        # 빈 파일은 SQLite가 새 DB로 여긴다. 저장본이 있다면 내용이 사라진 것이다.
        if path.exists() and not path.stat().st_size and any(self.checkpoints.glob("run_*.pt")):
            raise DamagedDB(path)
        self.db = sqlite3.connect(path)
        try:  # 250MB에 약 1초
            healthy = self.db.execute("PRAGMA quick_check(1)").fetchone()[0] == "ok"
        except sqlite3.DatabaseError as e:
            if not is_damage(e):
                raise
            healthy = False
        if not healthy:
            self.db.close()  # 안내가 떠 있는 동안 파일을 옮길 수 있게
            raise DamagedDB(path)
        self.db.row_factory = sqlite3.Row
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS runs(
                id INTEGER PRIMARY KEY AUTOINCREMENT, started_at TEXT NOT NULL, method TEXT NOT NULL,
                characters INTEGER NOT NULL, seed INTEGER NOT NULL, device TEXT NOT NULL,
                target_gens INTEGER NOT NULL, elapsed REAL NOT NULL DEFAULT 0, game TEXT NOT NULL DEFAULT 'piano')""")
        if "game" not in [c["name"] for c in self.db.execute("PRAGMA table_info(runs)")]:  # v0.3까지의 DB
            self.db.execute("ALTER TABLE runs ADD COLUMN game TEXT NOT NULL DEFAULT 'piano'")
        for game, table in TABLES.items():
            ints = ", ".join(f"{c} INTEGER NOT NULL" for c in columns(game))
            self.db.execute(f"CREATE TABLE IF NOT EXISTS {table}({ints}, PRIMARY KEY(run_id, gen, character))")

    def new_run(self, game, method, characters, seed, device, target_gens):
        with self.db:
            cur = self.db.execute(
                "INSERT INTO runs(started_at, game, method, characters, seed, device, target_gens) VALUES(?,?,?,?,?,?,?)",
                (time.strftime("%Y-%m-%d %H:%M:%S"), game, method, characters, seed, device, target_gens))
        return cur.lastrowid

    def add_generation(self, run_id, gen, counts, evals, elapsed):
        rows = [(run_id, gen, i, *map(int, c), *map(int, e)) for i, (c, e) in enumerate(zip(counts.tolist(), evals.tolist()))]
        with self.db:
            self.db.executemany(f"INSERT INTO {self.table(run_id)} VALUES({','.join('?' * len(rows[0]))})", rows)
            self.db.execute("UPDATE runs SET elapsed=? WHERE id=?", (elapsed, run_id))

    def rollback_to(self, run_id, gen):
        with self.db:
            self.db.execute(f"DELETE FROM {self.table(run_id)} WHERE run_id=? AND gen>?", (run_id, gen))

    def run(self, run_id):
        return self.db.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()

    def table(self, run_id):
        return TABLES[self.run(run_id)["game"]]

    def runs(self, limit=8):
        """최근 실행과 마지막 세대까지의 요약."""
        found = []
        for run in self.db.execute("SELECT * FROM runs ORDER BY id DESC LIMIT ?", (limit,)).fetchall():
            game, table = GAMES[run["game"]], TABLES[run["game"]]
            num, den = game.SCORE
            gen, practice, best = self.db.execute(
                f"SELECT MAX(gen), SUM({game.FIELDS[0]}), MAX(1.0*{num}/{den}) FROM {table} WHERE run_id=?",
                (run["id"],)).fetchone()
            if gen is None:
                continue
            final = self.db.execute(f"SELECT 1.0*SUM({num})/SUM({den}) FROM {table} WHERE run_id=? AND gen=?",
                                    (run["id"], gen)).fetchone()[0]
            found.append({**dict(run), "gen": gen, "practice": practice, "final_mean": final, "best": best})
        return found

    def generations(self, run_id):
        """세대별 전체 캐릭터 합계."""
        sums = ", ".join(f"SUM({c}) AS {c}" for c in columns(self.run(run_id)["game"])[len(KEY):])
        return [dict(r) for r in self.db.execute(
            f"SELECT gen, {sums} FROM {self.table(run_id)} WHERE run_id=? GROUP BY gen ORDER BY gen", (run_id,))]

    def eval_history(self, run_id):
        """[세대][캐릭터] 평가 성적."""
        num, den = GAMES[self.run(run_id)["game"]].SCORE
        history = []
        for gen, value in self.db.execute(
                f"SELECT gen, 1.0*{num}/{den} FROM {self.table(run_id)} WHERE run_id=? ORDER BY gen, character", (run_id,)):
            if gen == len(history):
                history.append([])
            history[gen].append(value)
        return history

    def total(self, run_id, field=None):
        """한 항목의 합계. 항목을 주지 않으면 연습 횟수."""
        names = columns(self.run(run_id)["game"])
        field = field or names[len(KEY)]
        assert field in names
        return self.db.execute(f"SELECT COALESCE(SUM({field}),0) FROM {self.table(run_id)} WHERE run_id=?",
                               (run_id,)).fetchone()[0]

    def checkpoint_path(self, run_id):
        return self.checkpoints / f"run_{run_id}.pt"

    def lock(self, run_id):
        return lock_file(self.checkpoints / f"run_{run_id}.lock")

    def load_trainer(self, run_id):
        """시작할 때 쓴 장치로 불러온다. GPU로 시작했지만 지금 GPU가 없으면 CPU를 쓴다."""
        device = "cuda" if self.run(run_id)["device"] == "cuda" and torch.cuda.is_available() else "cpu"
        state = torch.load(self.checkpoint_path(run_id), weights_only=True, map_location="cpu")
        return restore(state["trainer"], device), state["elapsed"]

    def export_csv(self, run_id):
        path = self.results / f"run_{run_id}.csv"
        with open(path, "w", newline="", encoding="utf-8-sig") as f:  # 엑셀에서 한글이 깨지지 않게
            out = csv.writer(f)
            out.writerow(columns(self.run(run_id)["game"]))
            out.writerows(tuple(r) for r in self.db.execute(
                f"SELECT * FROM {self.table(run_id)} WHERE run_id=? ORDER BY gen, character", (run_id,)))
        return path

    def export_html(self, run_ids):
        """실행별 평가 성적 비교 그래프. 같은 과제의 실행만 넣는다."""
        import plotly.graph_objects as go
        keys = {self.run(i)["game"] for i in run_ids}
        if len(keys) != 1:
            raise ValueError("같은 과제의 실행만 비교할 수 있습니다.")
        game = GAMES[keys.pop()]
        fig = go.Figure()
        for run_id in sorted(run_ids):
            run, gens = self.run(run_id), self.generations(run_id)
            fig.add_scatter(x=[g["gen"] for g in gens], y=[ratio(g, game.SCORE) for g in gens],
                            name=f"#{run_id} {METHOD_NAMES[run['method']]} ×{run['characters']}", line_width=2)
        axis = dict(tickformat=".0%", range=[0, 1]) if game.SCORE_NAME == "정답률" else dict(rangemode="tozero")
        fig.update_layout(title=f"{game.TITLE}: 별도 평가 {game.SCORE_NAME} (캐릭터 평균)", template="plotly_white",
                          hovermode="x unified", xaxis_title="세대", yaxis=dict(title=game.SCORE_NAME, **axis))
        path = self.results / "compare.html"
        fig.write_html(path)
        return path


class Session:
    def __init__(self, store, run_id, trainer, elapsed=0.0, lock=None):
        self._lock = lock  # 이 객체가 사라지면 풀린다
        self.store, self.run_id, self.trainer, self.elapsed = store, run_id, trainer, elapsed
        run = store.run(run_id)
        self.target_gens, self.game = run["target_gens"], GAMES[run["game"]]
        self._evaluation = None
        # 화면에서 매번 전체 기록을 다시 계산하지 않도록 세대가 끝날 때만 갱신한다.
        self.scores, self.best, self.curve = [], [], []
        for row in store.eval_history(run_id):
            self._add_scores(row)
        self.saved = {f: store.total(run_id, f) for f in self.game.FIELDS}
        gens = store.generations(run_id)
        self.last_gen = dict(gens[-1]) if gens else None

    @classmethod
    def start(cls, store, method, characters, target_gens, device="cpu", seed=None, game="piano"):
        if seed is None:  # 실행마다 다른 시드. DB에 남으므로 다시 만들 수 있다.
            seed = int.from_bytes(os.urandom(3), "big")
        trainer = create(game, method, characters, seed, device)
        run_id = store.new_run(game, method, characters, seed, device, target_gens)
        s = cls(store, run_id, trainer, lock=store.lock(run_id))
        while not s.curve:  # 0세대: 학습 전 성적
            s._record()
        return s

    @classmethod
    def resume(cls, store, run_id):
        lock = store.lock(run_id)  # 둘이 같은 실행을 학습하면 서로의 기록과 저장본을 덮어쓴다
        trainer, elapsed = store.load_trainer(run_id)
        # 기록 직후 저장본을 쓰기 전에 꺼진 경우, 저장본에 없는 세대는 다시 학습한다.
        store.rollback_to(run_id, trainer.gen)
        return cls(store, run_id, trainer, elapsed, lock)

    @property
    def finished(self):
        return self.trainer.gen >= self.target_gens

    @property
    def progress(self):
        return min(1.0, (self.trainer.gen + self.trainer.step_in_gen / self.trainer.steps_per_gen) / self.target_gens)

    def total(self, field=None):
        """기록된 세대 + 진행 중인 세대. 항목을 주지 않으면 연습 횟수."""
        field = field or self.game.FIELDS[0]
        return self.saved[field] + int(self.trainer.counts[:, self.game.FIELDS.index(field)].sum())

    def advance(self):
        """한 단계 진행한다. 세대가 다 찼으면 평가하고 기록한다(기록에 실패하면 그대로 다시 시도할 수 있다)."""
        if self.finished:
            return
        if self.trainer.step_in_gen < self.trainer.steps_per_gen:
            self.trainer.step()
        if self.trainer.step_in_gen >= self.trainer.steps_per_gen:
            self._record()

    def _record(self):
        """평가를 한 조각 진행하고, 끝났으면 기록한다. 2048 평가는 길어서 화면이 멈추지 않게 나눠서 한다."""
        t = self.trainer
        if self._evaluation is None:
            self._evaluation = t.evaluation()
        evals = next(self._evaluation)
        if evals is None:
            return
        self._evaluation = None
        gen = t.gen + 1 if t.step_in_gen else 0
        counts = t.counts.cpu()
        self.store.add_generation(self.run_id, gen, counts, evals, self.elapsed)
        for i, f in enumerate(self.game.FIELDS):
            self.saved[f] += int(counts[:, i].sum())
        self.last_gen = {f: int(counts[:, i].sum()) for i, f in enumerate(self.game.FIELDS)}
        num, den = (self.game.EVAL_FIELDS.index(f) for f in self.game.SCORE)
        self._add_scores((evals[:, num] / evals[:, den]).tolist())
        t.gen, t.step_in_gen, t.counts = gen, 0, torch.zeros_like(t.counts)
        self.save()

    def _add_scores(self, row):
        self.scores = row  # 캐릭터별 현재 평가 정답률
        self.best = [max(a, b) for a, b in zip(self.best or row, row)]
        self.curve.append((max(row), sum(row) / len(row), min(row)))

    def save(self):
        path = self.store.checkpoint_path(self.run_id)
        tmp = path.with_suffix(".tmp")
        torch.save({"trainer": self.trainer.state(), "elapsed": self.elapsed}, tmp)
        os.replace(tmp, path)  # 쓰는 도중 꺼져도 이전 저장본이 남는다
