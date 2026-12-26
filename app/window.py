"""메인 창: 연습실(캐릭터 화면·대시보드)과 결과 화면."""
import math
import sqlite3
import time
import webbrowser

import pygame
import torch

from app.cards import BG, CARD, FELT, FELT_DARK, INK, LINE, MUTED, Cards, font, label, write
from app.system import Monitor
from games import GAMES, METHOD_NAMES
from learning.session import RunInUse, Session, is_damage

SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
COUNTS = (1, 4, 16, 32, 64)
DEVICES = {"cpu": "CPU", "cuda": "GPU"}
SPEEDS = {"느리게": 2, "보통": 20, "최대": None}  # 초당 단계 수


def ratio(row, pair):
    """row에서 분자/분모. 분모가 0이면(끝난 게임이 아직 없음) None."""
    return row[pair[0]] / row[pair[1]] if row[pair[1]] else None


def is_percent(game):
    return game.SCORE_NAME == "정답률"


def nice_top(v):
    """v 이상인 1·2·2.5·5 x 10^k 중 가장 작은 값."""
    base = 10 ** math.floor(math.log10(max(v, 1)))
    return next(m * base for m in (1, 2, 2.5, 5, 10) if m * base >= v)


def clock(sec):
    return f"{int(sec) // 3600:02d}:{int(sec) // 60 % 60:02d}:{int(sec) % 60:02d}"


class App:
    def __init__(self, store, device, target_gens):
        pygame.init()
        pygame.display.set_caption("AI Training Lab")
        self.screen = pygame.display.set_mode((1440, 900), pygame.RESIZABLE)
        self.store, self.device, self.target_gens = store, device, target_gens
        self.has_gpu = torch.cuda.is_available()
        self.monitor = Monitor()
        self.session, self.running, self.tab = None, False, "연습실"
        self.game_key, self.method, self.count, self.speed = "piano", "supervised", 32, "최대"
        self.view = 32
        self.budget = 0.0
        self.rate, self.rate_mark = 0.0, None
        self.shown, self.shown_at = None, 0.0
        self.cards = Cards()
        self.buttons, self.message = [], "학습 방식과 화면 수를 고르고 시작을 누르세요."
        self.selected, self.pending = None, None
        self.cache, self.cached_at = None, 0.0
        runs = store.runs(1)
        if runs:
            self.selected = runs[0]["id"]
            if self.can_resume(runs[0]):
                self.pending = runs[0]["id"]
                self.message = f"지난 실행 #{runs[0]['id']}을 이어서 학습할 수 있습니다."

    @property
    def game(self):
        """화면에 그릴 과제: 진행 중인 실행의 과제, 없으면 고른 과제."""
        return self.session.game if self.session else GAMES[self.game_key]

    # ---- 동작 ----
    def can_resume(self, run):
        return run["gen"] < run["target_gens"] and self.store.checkpoint_path(run["id"]).exists()

    def start(self):
        self.save()
        self.attach(Session.start(self.store, self.method, self.count, self.target_gens, self.device,
                                  game=self.game_key))
        self.message = f"실행 #{self.session.run_id} 시작: {self.game.TITLE} {METHOD_NAMES[self.method]}, 캐릭터 {self.count}개, {DEVICES[self.device]}"

    def attach(self, session):
        self.session, self.running = session, True
        self.selected, self.view, self.tab = session.run_id, session.trainer.n, "연습실"
        self.shown, self.rate, self.rate_mark = None, 0.0, None
        self.cards.arms.clear()
        self.game_key = next(k for k, g in GAMES.items() if g is session.game)
        self.method = session.trainer.method

    def resume_run(self, run_id):
        if self.session and self.session.run_id == run_id:
            self.running, self.tab = True, "연습실"
            return
        self.save()
        try:
            self.attach(Session.resume(self.store, run_id))
            self.message = f"실행 #{run_id}을 {self.session.trainer.gen}세대부터 {DEVICES[self.session.trainer.device]}로 이어갑니다."
        except RunInUse:
            self.message = f"실행 #{run_id}은 다른 창이나 명령에서 학습 중입니다. 그쪽을 닫은 뒤 이어가세요."
        except Exception as e:  # 손상된 저장본은 어떤 예외든 낼 수 있다. 창은 닫지 않는다.
            if is_damage(e):  # 저장본이 아니라 DB가 깨졌다. main.py가 안내한다.
                raise
            self.message = f"실행 #{run_id}의 저장본이 손상되어 이어갈 수 없습니다. 기록은 그대로 남아 있습니다."

    def toggle(self):
        if self.session and not self.session.finished:
            self.running = not self.running
            self.rate_mark = None
            if not self.running:
                self.save()
                self.message = "일시정지했습니다. 진행 상황을 저장했습니다."
            else:
                self.message = "학습 중입니다."
        elif not self.session and self.pending:
            self.resume_run(self.pending)

    def save(self):
        if self.session:
            try:
                self.session.save()
                self.message = f"실행 #{self.session.run_id}을 저장했습니다."
                return True
            except (OSError, RuntimeError) as e:
                self.message = f"저장하지 못했습니다: {e}"
        return False

    def export(self, kind):
        try:
            path = self.store.export_csv(self.selected) if kind == "csv" else \
                self.store.export_html([r["id"] for r in self.store.runs() if r["game"] == self.store.run(self.selected)["game"]])
            self.message = f"저장했습니다: {path}"
            if kind == "html":
                webbrowser.open(path.as_uri())
        except OSError as e:  # 엑셀에서 열어 둔 파일 등
            self.message = f"내보내지 못했습니다. 파일이 열려 있는지 확인하세요: {e}"

    def tick(self, dt):
        s = self.session
        if not (s and self.running):
            return
        s.elapsed += dt
        per_sec, t0 = SPEEDS[self.speed], time.perf_counter()
        self.budget = min(self.budget + dt * (per_sec or 0), 3)
        try:
            # shortcut: 화면과 같은 스레드에서 프레임당 14ms만 학습한다. 처리량이 더 필요하면 학습 스레드로 분리한다.
            while not s.finished and time.perf_counter() - t0 < 0.014 and (per_sec is None or self.budget >= 1):
                s.advance()
                self.budget -= 1
        except (sqlite3.Error, OSError, RuntimeError) as e:
            if is_damage(e):
                raise
            self.running = False
            self.message = f"기록하지 못해 멈췄습니다: {e}"
        now, done = time.perf_counter(), s.total()
        if self.rate_mark is None:
            self.rate_mark = (now, done)
        elif now - self.rate_mark[0] >= 1:
            self.rate = (done - self.rate_mark[1]) / (now - self.rate_mark[0])
            self.rate_mark = (now, done)
        if s.trainer.last is not None and now - self.shown_at > 0.25:
            self.shown, self.shown_at = [part.tolist() for part in s.trainer.last], now
        if s.finished and self.running:
            self.running = False
            first, last = s.curve[0][1], s.curve[-1][1]
            verdict = "학습하지 않는 기준 성적" if s.trainer.method == "random" else "개선됨" if last > first + s.game.MIN_GAIN else "실패: 개선되지 않음"
            self.message = f"목표 {s.target_gens}세대 완료. 평가 {s.game.SCORE_NAME} " \
                           f"{s.game.show(first)} -> {s.game.show(last)} ({verdict})"

    # ---- 그리기 도구 ----
    def text(self, *args, **kw):
        return write(self.screen, *args, **kw)

    def panel(self, rect, color=CARD):
        pygame.draw.rect(self.screen, color, rect, border_radius=6)

    def button(self, rect, name, action, active=False, enabled=True, primary=False):
        rect = pygame.Rect(rect)
        hover = enabled and rect.collidepoint(pygame.mouse.get_pos())
        fill = INK if active else FELT if primary and enabled else "#eef2f5" if hover else CARD
        if primary and hover:
            fill = FELT_DARK
        pygame.draw.rect(self.screen, fill, rect, border_radius=5)
        pygame.draw.rect(self.screen, LINE, rect, 1, border_radius=5)
        color = "#ffffff" if active or (primary and enabled) else INK if enabled else "#9aa4af"
        img = label(name, 15, color, active or primary)
        self.screen.blit(img, img.get_rect(center=rect.center))
        if enabled:
            self.buttons.append((rect, action))

    def chart(self, rect, title, series, game):
        """series: (이름, 색, 값 목록). 정답률은 0~100%로 고정하고, 점수는 0부터 최댓값까지 그린다."""
        top = 1 if is_percent(game) else nice_top(max((max(v) for _, _, v in series if v), default=1))
        self.panel(rect)
        self.text(title, rect.x + 14, rect.y + 10, 15, bold=True)
        plot = pygame.Rect(rect.x + 48, rect.y + 62, rect.w - 48 - 62, rect.h - 62 - 34)
        x = rect.x + 14
        for name, color, _ in series:
            pygame.draw.line(self.screen, color, (x, rect.y + 45), (x + 14, rect.y + 45), 3)
            x = self.text(name, x + 19, rect.y + 36, 13, MUTED).right + 14
        for v in (0, top / 2, top):
            y = plot.bottom - v / top * plot.h
            pygame.draw.line(self.screen, LINE, (plot.x, y), (plot.right, y))
            self.text(f"{v:.0%}" if is_percent(game) else f"{v:,.0f}", plot.x - 6, y - 8, 12, MUTED, right=True)
        longest = max((len(v) for _, _, v in series), default=0)
        if not longest:
            self.text("기록이 아직 없습니다.", plot.centerx, plot.centery - 22, 14, MUTED, center=True)
            return
        span = max(longest - 1, 1)
        point = lambda i, v: (plot.x + i / span * plot.w, plot.bottom - v / top * plot.h)
        self.text("0", plot.x, plot.bottom + 6, 12, MUTED)
        self.text(f"{longest - 1}세대", plot.right, plot.bottom + 6, 12, MUTED, right=True)
        ends = []
        for _, color, values in series:
            stride = max(1, len(values) // max(plot.w, 1))
            pts = [point(i, values[i]) for i in range(0, len(values), stride)] + [point(len(values) - 1, values[-1])]
            pygame.draw.lines(self.screen, color, False, pts, 2)
            pygame.draw.circle(self.screen, CARD, pts[-1], 6)
            pygame.draw.circle(self.screen, color, pts[-1], 4)
            if all(abs(pts[-1][1] - y) > 14 for y in ends):
                self.text(game.show(values[-1]) if is_percent(game) else f"{values[-1]:,.0f}", pts[-1][0] + 9, pts[-1][1] - 8, 13, INK)
                ends.append(pts[-1][1])
        mouse = pygame.mouse.get_pos()
        if plot.collidepoint(mouse):
            i = round((mouse[0] - plot.x) / plot.w * span)
            px = point(i, 0)[0]
            pygame.draw.line(self.screen, MUTED, (px, plot.y), (px, plot.bottom))
            rows = [(n, c, v[i]) for n, c, v in series if i < len(v)]
            box = pygame.Rect(0, 0, 190, 26 + 19 * len(rows))
            box.topleft = (min(px + 10, rect.right - 194), plot.y)
            if box.right >= rect.right - 4:
                box.right = px - 10
            self.panel(box, INK)
            self.text(f"{i}세대", box.x + 9, box.y + 5, 13, "#ffffff", True)
            for j, (n, c, v) in enumerate(rows):
                pygame.draw.line(self.screen, c, (box.x + 9, box.y + 33 + 19 * j), (box.x + 19, box.y + 33 + 19 * j), 3)
                self.text(n, box.x + 25, box.y + 24 + 19 * j, 13, "#ffffff")
                self.text(game.show(v), box.right - 9, box.y + 24 + 19 * j, 13, "#ffffff", right=True)

    # ---- 화면 ----
    def header(self, w):
        pygame.draw.rect(self.screen, INK, (0, 0, w, 52))
        pygame.draw.rect(self.screen, FELT, (0, 52, w, 4))
        self.text("AI Training Lab", 20, 13, 20, "#ffffff", True)
        for i, name in enumerate(("연습실", "결과")):
            r = pygame.Rect(210 + i * 86, 0, 80, 52)
            self.text(name, r.centerx, 16, 16, "#ffffff" if self.tab == name else "#a9b4c0", self.tab == name, center=True)
            if self.tab == name:
                pygame.draw.rect(self.screen, "#ffffff", (r.x + 12, 49, r.w - 24, 3))
            self.buttons.append((r, lambda n=name: self.open_tab(n)))
        msg = self.message
        while font(14).size(msg)[0] > w - 420 and len(msg) > 5:
            msg = msg[:-2].rstrip("…") + "…"
        self.text(msg, w - 20, 17, 14, "#dbe2e9", right=True)

    def tiles(self, w):
        s, game = self.session, self.game
        last = s.last_gen if s and s.trainer.gen else None
        best = max((v, -i) for i, v in enumerate(s.best)) if s else None
        m = self.monitor
        data = [
            ("누적 연습 횟수", f"{s.total():,}{game.UNIT}" if s else "-"),
            (f"직전 세대 {game.SCORE_NAME}", game.show(ratio(last, game.PRACTICE)) if last else "-"),
            (f"평가 {game.SCORE_NAME}" + (" (평균)" if is_percent(game) else ""), game.show(s.curve[-1][1]) if s else "-"),
            ("최고 기록 (평가)", f"{game.show(best[0])} · {1 - best[1]}번" if best else "-"),
            ("초당 처리", f"{self.rate:,.0f}{game.UNIT}" if self.running else "-"),
            ("경과 시간", clock(s.elapsed) if s else "-"),
            ("CPU / RAM", f"{m.cpu} · {m.ram}"),
            ("GPU / VRAM", m.gpu if m.vram == m.gpu else f"{m.gpu} · {m.vram}"),
        ]
        tw = (w - 32 - 7 * 8) / 8
        for i, (name, value) in enumerate(data):
            r = pygame.Rect(16 + i * (tw + 8), 68, tw, 60)
            self.panel(r)
            self.text(name, r.x + 12, r.y + 8, 13, MUTED)
            size = 19
            while font(size, True).size(value)[0] > r.w - 20 and size > 11:
                size -= 1
            self.text(value, r.x + 12, r.y + 28, size, bold=True)

    def lab(self, w, h):
        s, game = self.session, self.game
        self.tiles(w)
        side = 340
        area = pygame.Rect(16, 140, w - side - 48, h - 156)
        shown = min(self.view, s.trainer.n) if s else self.count
        cols = min(range(1, shown + 1), key=lambda c: abs(
            math.log((area.w / c) / (area.h / math.ceil(shown / c)) / 1.35)))
        rows = math.ceil(shown / cols)
        gap = 6 if shown > 16 else 10
        cw, ch = (area.w - gap * (cols - 1)) / cols, (area.h - gap * (rows - 1)) / rows
        now = time.perf_counter()
        for i in range(shown):
            rect = pygame.Rect(area.x + i % cols * (cw + gap), area.y + i // cols * (ch + gap), cw, ch)
            self.cards.draw(self.screen, i, rect, now, game, self.shown, s.scores[i] if s else None,
                            s.best[i] if s else None, self.running)

        x, y = w - side - 16, 140
        c = pygame.Rect(x, y, side, 250)
        self.panel(c)
        idle = not s or s.finished
        picked = GAMES[self.game_key]
        rows = (
            ("과제", [(g.TITLE, k == self.game_key, True, lambda k=k: self.pick(game_key=k)) for k, g in GAMES.items()]),
            ("방식", [(name, k == self.method, k in picked.METHODS, lambda k=k: self.pick(method=k))
                    for k, name in METHOD_NAMES.items()]),
            ("화면 수", [(str(n), n == (self.view if s else self.count), True, lambda n=n: self.pick_count(n)) for n in COUNTS]),
            ("속도", [(n, n == self.speed, True, lambda n=n: setattr(self, "speed", n)) for n in SPEEDS]),
            ("장치", [(name, k == self.device, k == "cpu" or self.has_gpu, lambda k=k: self.pick(device=k))
                    for k, name in DEVICES.items()]),
        )
        for j, (name, options) in enumerate(rows):
            ry, step = y + 12 + 37 * j, 256 / max(3, len(options))
            self.text(name, x + 14, ry + 7, 13, MUTED)
            for i, (title, active, enabled, action) in enumerate(options):
                self.button((x + 70 + i * step, ry, step - 5, 30), title, action, active, enabled)
        self.button((x + 14, y + 202, 112, 36), "새로 시작", self.start, primary=idle)
        self.button((x + 132, y + 202, 112, 36), "일시정지" if self.running else "재개", self.toggle,
                    enabled=bool(not s and self.pending) or not idle)
        self.button((x + 250, y + 202, 76, 36), "저장", self.save, enabled=bool(s))

        p = pygame.Rect(x, c.bottom + 10, side, 62)
        self.panel(p)
        gen, goal = (s.trainer.gen, s.target_gens) if s else (0, self.target_gens)
        self.text(f"학습 세대 {gen} / {goal}", x + 14, p.y + 9, 15, bold=True)
        progress = s.progress if s else 0
        self.text(f"{progress:.0%}", p.right - 14, p.y + 9, 15, MUTED, right=True)
        bar = pygame.Rect(x + 14, p.y + 38, side - 28, 10)
        pygame.draw.rect(self.screen, "#e3e8ed", bar, border_radius=4)
        if progress:
            pygame.draw.rect(self.screen, FELT, (*bar.topleft, max(8, bar.w * progress), bar.h), border_radius=4)

        room = h - 16 - p.bottom - 10
        g = pygame.Rect(x, p.bottom + 10, side, max(170, room - 214))
        self.chart(g, f"평가 {game.SCORE_NAME} (학습에 쓰지 않은 {'문제' if is_percent(game) else '게임'})", [
            (name, SERIES[i], [c[i] for c in s.curve]) for i, name in enumerate(("최고 캐릭터", "평균", "최저"))] if s else [], game)
        t = pygame.Rect(x, g.bottom + 10, side, h - 16 - g.bottom - 10)
        if t.h < 80:
            return
        self.panel(t)
        self.text("상위 캐릭터 (현재 평가 성적)", x + 14, t.y + 10, 15, bold=True)
        if s:
            order = sorted(range(len(s.scores)), key=lambda i: -s.scores[i])[:5]
            lines = [(f"{r + 1}위  {i + 1}번", s.scores[i]) for r, i in enumerate(order)]
            lines.append((f"전체 평균 ({len(s.scores)}개)", s.curve[-1][1]))
            for j, (name, v) in enumerate(lines):
                if t.y + 38 + 26 * j + 20 < t.bottom:
                    self.text(name, x + 14, t.y + 38 + 26 * j, 14, MUTED if j == len(lines) - 1 else INK)
                    self.text(game.show(v), t.right - 14, t.y + 38 + 26 * j, 14, bold=True, right=True)

    def open_tab(self, name):
        self.tab, self.cache = name, None

    def pick(self, **choice):
        """새 학습에 적용할 과제·방식·장치를 고른다."""
        for name, value in choice.items():
            setattr(self, name, value)
        if self.method not in GAMES[self.game_key].METHODS:
            self.method = "rl"
        if self.session:
            self.message = "고른 과제·방식·장치는 새로 시작하면 적용됩니다."

    def pick_count(self, n):
        self.count = n
        self.view = n
        if self.session and n > self.session.trainer.n:
            self.message = f"현재 학습 캐릭터는 {self.session.trainer.n}개입니다. {n}개는 새로 시작하면 적용됩니다."

    def outcome(self, w, h):
        now = time.perf_counter()
        if self.cache is None or now - self.cached_at > 1:  # 결과 화면은 1초마다 다시 읽는다
            runs = self.store.runs()
            self.cache, self.cached_at = (runs, {r["id"]: self.store.generations(r["id"]) for r in runs}), now
        runs, all_gens = self.cache
        half = (w - 42) // 2
        color = lambda run_id: SERIES[(run_id - 1) % 8]  # 최근 8개만 보여주므로 겹치지 않는다
        table = pygame.Rect(16, 72, half, 330)
        self.panel(table)
        self.text("실행별 비교 (최근 8개, 눌러서 선택)", 30, 82, 15, bold=True)
        cols = [(30, "실행"), (80, "과제"), (138, "방식"), (212, "캐릭터"), (264, "세대"), (345, "연습 횟수"),
                (448, "평가 평균"), (546, "최고"), (640, "장치")]
        k = half / 690
        for cx, name in cols:
            self.text(name, 16 + cx * k, 112, 13, MUTED)
        for i, r in enumerate(runs):
            row = pygame.Rect(22, 134 + i * 32, half - 12, 30)
            if r["id"] == self.selected:
                pygame.draw.rect(self.screen, "#e6ebf0", row, border_radius=4)
            pygame.draw.rect(self.screen, color(r["id"]), (28, row.y + 9, 12, 12), border_radius=3)
            show = GAMES[r["game"]].show
            values = (f"#{r['id']}", GAMES[r["game"]].TITLE, METHOD_NAMES[r["method"]], r["characters"],
                      f"{r['gen']}/{r['target_gens']}", f"{r['practice']:,}", show(r["final_mean"]), show(r["best"]),
                      DEVICES[r["device"]])
            for (cx, _), v in zip(cols, values):
                self.text(v, 16 + cx * k, row.y + 5, 14)
            self.buttons.append((row, lambda n=r["id"]: setattr(self, "selected", n)))

        run = next((r for r in runs if r["id"] == self.selected), None)
        game = GAMES[run["game"]] if run else self.game
        # 과제마다 점수의 단위가 달라 선택한 실행과 같은 과제만 겹쳐 그린다
        series = [(f"#{r['id']}", color(r["id"]), [ratio(g, game.SCORE) for g in all_gens[r["id"]]])
                  for r in sorted(runs, key=lambda r: r["id"]) if run and r["game"] == run["game"]]
        self.chart(pygame.Rect(26 + half, 72, w - half - 42, 330),
                   f"{game.TITLE} 실행별 평가 {game.SCORE_NAME} (캐릭터 평균)", series, game)

        y = 412
        left, right = pygame.Rect(16, y, half, h - y - 16), pygame.Rect(26 + half, y, w - half - 42, h - y - 16)
        self.panel(left)
        self.panel(right)
        if not run:
            self.text("연습실에서 학습을 시작하면 결과가 여기에 쌓입니다.", 30, y + 12, 14, MUTED)
            return
        gens = all_gens[run["id"]]
        total = {f: sum(g[f] for g in gens) for f in game.FIELDS}
        (self.failures if is_percent(game) else self.reached)(run, total, half, y)
        by = left.bottom - 50
        self.button((30, by, 140, 36), "CSV 내보내기", lambda: self.export("csv"), primary=True)
        self.button((178, by, 150, 36), "비교 그래프 열기", lambda: self.export("html"))
        self.button((336, by, 150, 36), "이 실행 이어하기", lambda: self.resume_run(run["id"]), enabled=self.can_resume(run))

        self.text(f"연습 기록 · 실행 #{run['id']} 최근 세대", right.x + 14, y + 12, 15, bold=True)
        if is_percent(game):
            cols = ("세대", "연습 문제", "연습 정답률", "맞힌 음표" if game is GAMES["piano"] else "맞힌 글쇠", "오답 건반" if game is GAMES["piano"] else "오답 글쇠", "평가 정답률")
            cells = lambda g: (f"{g['attempts']:,}", game.show(ratio(g, game.PRACTICE)), game.show(ratio(g, ("hits", "targets"))),
                               f"{g['wrong']:,}")
        else:
            cols = ("세대", "둔 수", "끝난 게임", "평균 점수", "512 이상", "평가 점수")
            cells = lambda g: (f"{g['moves']:,}", f"{g['games']:,}", game.show(ratio(g, game.PRACTICE)),
                               "-" if not g["games"] else f"{g['reach_512'] / g['games']:.1%}")
        cw = (right.w - 28) / len(cols)
        for i, name in enumerate(cols):
            self.text(name, right.x + 14 + cw * i, y + 42, 13, MUTED)
        for j, g in enumerate(reversed(gens[-max(1, (right.h - 74) // 24):])):
            for i, v in enumerate((g["gen"] or "학습 전", *cells(g), game.show(ratio(g, game.SCORE)))):
                self.text(v, right.x + 14 + cw * i, y + 64 + j * 24, 14)

    def bars(self, rows, half, y):
        """(이름, 비율, 건수) 가로 막대."""
        for i, (name, share, count) in enumerate(rows):
            by = y + 76 + i * 38
            self.text(name, 30, by, 14)
            bw = (half - 330) * share
            pygame.draw.rect(self.screen, SERIES[0], (170, by, max(bw, 1), 18), border_top_right_radius=4, border_bottom_right_radius=4)
            self.text(f"{share:.1%} ({count})", 180 + bw, by, 14)

    def failures(self, run, total, half, y):
        self.text(f"실패 유형 · 실행 #{run['id']} 연습 전체", 30, y + 12, 15, bold=True)
        note, key = ("음표", "건반") if run["game"] == "piano" else ("글쇠", "글쇠")
        if total["attempts"]:
            self.text(f"맞힌 {note} {total['hits'] / total['targets']:.1%}  ·  잘못 누른 {key} {total['wrong']:,}개 "
                      f"(문제당 {total['wrong'] / total['attempts']:.2f}개)", 30, y + 40, 14, MUTED)
        failed = max(1, total["attempts"] - total["exact"])
        self.bars([(name, total[f] / failed, f"{total[f]:,}문제") for f, name in (
            ("missing_only", "정답 누락만"), ("extra_only", f"오답 {key}만"), ("both", "누락과 오답 모두"))], half, y)

    def reached(self, run, total, half, y):
        self.text(f"도달한 타일 · 실행 #{run['id']} 연습 전체", 30, y + 12, 15, bold=True)
        games = total["games"]
        self.text(f"끝난 게임 {games:,}판 중 해당 타일 이상을 만든 비율", 30, y + 40, 14, MUTED)
        self.bars([(f"{n} 이상", total[f"reach_{n}"] / max(1, games), f"{total[f'reach_{n}']:,}판")
                   for n in (256, 512, 1024, 2048)], half, y)

    def draw(self):
        self.buttons = []
        w, h = self.screen.get_size()
        self.screen.fill(BG)
        (self.lab if self.tab == "연습실" else self.outcome)(w, h)
        self.header(w)

    def handle(self, e):
        """False를 돌려주면 종료한다."""
        if e.type == pygame.QUIT:
            return False
        if e.type == pygame.VIDEORESIZE and (e.w < 1200 or e.h < 760):
            self.screen = pygame.display.set_mode((max(e.w, 1200), max(e.h, 760)), pygame.RESIZABLE)
        if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
            for rect, action in reversed(self.buttons):
                if rect.collidepoint(e.pos):
                    action()
                    break
        if e.type == pygame.KEYDOWN:
            if e.key == pygame.K_SPACE:
                self.toggle()
            elif e.key == pygame.K_s:
                self.save()
            elif e.key == pygame.K_TAB:
                self.open_tab("결과" if self.tab == "연습실" else "연습실")
        return True

    def loop(self):
        ticker = pygame.time.Clock()
        try:
            while all([self.handle(e) for e in pygame.event.get()]):
                self.tick(ticker.tick(60) / 1000)
                self.draw()
                pygame.display.flip()
        finally:
            self.save()
            pygame.quit()
