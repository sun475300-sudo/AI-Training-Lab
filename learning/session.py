"""실행 1회의 진행, 기록(SQLite), 학습 저장본(checkpoints)을 함께 관리한다."""
import csv
import os
import sqlite3
import time
from pathlib import Path

import torch

from games.piano import FIELDS
from learning.trainer import METHODS, STEPS_PER_GEN, Trainer

ROOT = Path(__file__).resolve().parent.parent
EVAL_FIELDS = ("eval_problems", "eval_exact", "eval_targets", "eval_hits", "eval_wrong")
COLUMNS = ("run_id", "gen", "character", *FIELDS, *EVAL_FIELDS)


class Store:
    def __init__(self, root=ROOT):
        self.results, self.checkpoints = Path(root) / "results", Path(root) / "checkpoints"
        self.results.mkdir(parents=True, exist_ok=True)
        self.checkpoints.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.results / "training.db")
        self.db.row_factory = sqlite3.Row
        ints = ", ".join(f"{c} INTEGER NOT NULL" for c in COLUMNS)
        self.db.executescript(f"""
            CREATE TABLE IF NOT EXISTS runs(
                id INTEGER PRIMARY KEY AUTOINCREMENT, started_at TEXT NOT NULL, method TEXT NOT NULL,
                characters INTEGER NOT NULL, seed INTEGER NOT NULL, device TEXT NOT NULL,
                target_gens INTEGER NOT NULL, elapsed REAL NOT NULL DEFAULT 0);
            CREATE TABLE IF NOT EXISTS records({ints}, PRIMARY KEY(run_id, gen, character));
        """)

    def new_run(self, method, characters, seed, device, target_gens):
        with self.db:
            cur = self.db.execute(
                "INSERT INTO runs(started_at, method, characters, seed, device, target_gens) VALUES(?,?,?,?,?,?)",
                (time.strftime("%Y-%m-%d %H:%M:%S"), method, characters, seed, device, target_gens))
        return cur.lastrowid

    def add_generation(self, run_id, gen, counts, evals, elapsed):
        rows = [(run_id, gen, i, *map(int, c), int(e[0]), int(e[1]), int(e[2]), int(e[3]), int(e[4]))
                for i, (c, e) in enumerate(zip(counts.tolist(), evals.tolist()))]
        with self.db:
            self.db.executemany(f"INSERT INTO records VALUES({','.join('?' * len(COLUMNS))})", rows)
            self.db.execute("UPDATE runs SET elapsed=? WHERE id=?", (elapsed, run_id))

    def rollback_to(self, run_id, gen):
        with self.db:
            self.db.execute("DELETE FROM records WHERE run_id=? AND gen>?", (run_id, gen))

    def run(self, run_id):
        return self.db.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()

    def runs(self, limit=8):
        """최근 실행과 마지막 세대까지의 요약."""
        return self.db.execute("""
            SELECT r.*, MAX(g.gen) AS gen, SUM(g.attempts) AS attempts,
                (SELECT 1.0*SUM(eval_exact)/SUM(eval_problems) FROM records WHERE run_id=r.id
                    AND gen=(SELECT MAX(gen) FROM records WHERE run_id=r.id)) AS final_mean,
                MAX(1.0*g.eval_exact/g.eval_problems) AS best
            FROM runs r JOIN records g ON g.run_id=r.id GROUP BY r.id ORDER BY r.id DESC LIMIT ?""", (limit,)).fetchall()

    def generations(self, run_id):
        """세대별 전체 캐릭터 합계."""
        sums = ", ".join(f"SUM({c}) AS {c}" for c in (*FIELDS, *EVAL_FIELDS))
        return self.db.execute(f"SELECT gen, {sums} FROM records WHERE run_id=? GROUP BY gen ORDER BY gen",
                               (run_id,)).fetchall()

    def eval_history(self, run_id):
        """[세대][캐릭터] 평가 정답률."""
        history = []
        for gen, rate in self.db.execute(
                "SELECT gen, 1.0*eval_exact/eval_problems FROM records WHERE run_id=? ORDER BY gen, character", (run_id,)):
            if gen == len(history):
                history.append([])
            history[gen].append(rate)
        return history

    def total(self, run_id, field="attempts"):
        assert field in COLUMNS
        return self.db.execute(f"SELECT COALESCE(SUM({field}),0) FROM records WHERE run_id=?", (run_id,)).fetchone()[0]

    def checkpoint_path(self, run_id):
        return self.checkpoints / f"run_{run_id}.pt"

    def load_trainer(self, run_id):
        """시작할 때 쓴 장치로 불러온다. GPU로 시작했지만 지금 GPU가 없으면 CPU를 쓴다."""
        device = "cuda" if self.run(run_id)["device"] == "cuda" and torch.cuda.is_available() else "cpu"
        state = torch.load(self.checkpoint_path(run_id), weights_only=True, map_location="cpu")
        return Trainer.from_state(state["trainer"], device), state["elapsed"]

    def export_csv(self, run_id):
        path = self.results / f"run_{run_id}.csv"
        with open(path, "w", newline="", encoding="utf-8-sig") as f:  # 엑셀에서 한글이 깨지지 않게
            out = csv.writer(f)
            out.writerow(COLUMNS)
            out.writerows(tuple(r) for r in self.db.execute(
                "SELECT * FROM records WHERE run_id=? ORDER BY gen, character", (run_id,)))
        return path

    def export_html(self, run_ids):
        """실행별 평가 정답률 비교 그래프."""
        import plotly.graph_objects as go
        fig = go.Figure()
        for run_id in sorted(run_ids):
            run, gens = self.run(run_id), self.generations(run_id)
            fig.add_scatter(x=[g["gen"] for g in gens], y=[g["eval_exact"] / g["eval_problems"] for g in gens],
                            name=f"#{run_id} {METHODS[run['method']]} ×{run['characters']}", line_width=2)
        fig.update_layout(title="별도 평가 세트 정답률 (캐릭터 평균)", template="plotly_white", hovermode="x unified",
                          xaxis_title="세대", yaxis=dict(title="정답률", tickformat=".0%", range=[0, 1]))
        path = self.results / "compare.html"
        fig.write_html(path)
        return path


class Session:
    def __init__(self, store, run_id, trainer, elapsed=0.0):
        self.store, self.run_id, self.trainer, self.elapsed = store, run_id, trainer, elapsed
        self.target_gens = store.run(run_id)["target_gens"]
        # 화면에서 매번 전체 기록을 다시 계산하지 않도록 세대가 끝날 때만 갱신한다.
        self.scores, self.best, self.curve = [], [], []
        for row in store.eval_history(run_id):
            self._add_scores(row)
        self.saved = {f: store.total(run_id, f) for f in FIELDS}
        gens = store.generations(run_id)
        self.last_gen = dict(gens[-1]) if gens else None

    @classmethod
    def start(cls, store, method, characters, target_gens, device="cpu", seed=None):
        if seed is None:  # 실행마다 다른 시드. DB에 남으므로 다시 만들 수 있다.
            seed = int.from_bytes(os.urandom(3), "big")
        trainer = Trainer(method, characters, seed, device)
        run_id = store.new_run(method, characters, seed, device, target_gens)
        s = cls(store, run_id, trainer)
        s._record()  # 0세대: 학습 전 성적
        return s

    @classmethod
    def resume(cls, store, run_id):
        trainer, elapsed = store.load_trainer(run_id)
        # 기록 직후 저장본을 쓰기 전에 꺼진 경우, 저장본에 없는 세대는 다시 학습한다.
        store.rollback_to(run_id, trainer.gen)
        return cls(store, run_id, trainer, elapsed)

    @property
    def finished(self):
        return self.trainer.gen >= self.target_gens

    @property
    def progress(self):
        return min(1.0, (self.trainer.gen + self.trainer.step_in_gen / STEPS_PER_GEN) / self.target_gens)

    def total(self, field="attempts"):
        """기록된 세대 + 진행 중인 세대."""
        return self.saved[field] + int(self.trainer.counts[:, FIELDS.index(field)].sum())

    def advance(self):
        """한 단계 진행한다. 세대가 다 찼으면 기록만 한다(기록에 실패하면 그대로 다시 시도할 수 있다)."""
        if self.finished:
            return
        if self.trainer.step_in_gen < STEPS_PER_GEN:
            self.trainer.step()
        if self.trainer.step_in_gen >= STEPS_PER_GEN:
            self._record()

    def _record(self):
        t = self.trainer
        gen = t.gen + 1 if t.step_in_gen else 0
        evals, counts = t.evaluate(), t.counts.cpu()
        self.store.add_generation(self.run_id, gen, counts, evals, self.elapsed)
        for i, f in enumerate(FIELDS):
            self.saved[f] += int(counts[:, i].sum())
        self.last_gen = {f: int(counts[:, i].sum()) for i, f in enumerate(FIELDS)}
        self._add_scores((evals[:, 1] / evals[:, 0]).tolist())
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
