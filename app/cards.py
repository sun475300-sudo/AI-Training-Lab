"""캐릭터 한 명의 카드: 과제(피아노·타자·2048)와 음표 모양 캐릭터를 그린다."""
import math
from functools import lru_cache

import pygame

from games import hangul, merge2048, piano
from games.piano import KEYS, STAFF, is_black

BG, CARD, INK, MUTED, LINE = "#dfe5ea", "#ffffff", "#1c2530", "#5b6673", "#c5cdd6"
FELT, FELT_DARK = "#8c1f33", "#6d1526"  # 피아노 건반 위 펠트 색
HIT, WRONG, MISSED = "#008a17", "#d5383a", "#b87900"
OUTLINE = "#8c97a3"
WHITES = [k for k in range(KEYS) if not is_black(k)]
KEY_ROWS = ("ㅂㅈㄷㄱㅅㅛㅕㅑㅐㅔ", "ㅁㄴㅇㄹㅎㅗㅓㅏㅣ", "ㅋㅌㅊㅍㅠㅜㅡ")
# 타일 2, 4, 8 ... : 값이 클수록 진한 한 가지 색
TILES = ("#e8edf2", "#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#338ced", "#257de0", "#2370cd",
         "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e")
ARROWS = ((-1, 0), (1, 0), (0, -1), (0, 1))  # 왼쪽, 오른쪽, 위, 아래


@lru_cache(None)
def font(size, bold=False):
    return pygame.font.SysFont("malgungothic,nanumgothic,applesdgothicneo,notosanscjkkr", size, bold=bold)


@lru_cache(2048)
def label(s, size, color, bold=False):
    return font(size, bold).render(s, True, color)


def write(screen, s, x, y, size=15, color=INK, bold=False, right=False, center=False):
    img = label(str(s), size, color, bold)
    r = img.get_rect(topleft=(x, y))
    if right:
        r.right = x
    if center:
        r.centerx = x
    screen.blit(img, r)
    return r


class Cards:
    def __init__(self):
        self.arms = {}

    def draw(self, screen, i, rect, now, game, shown, score, best, moving):
        """shown: trainer.last를 목록으로 바꾼 것. 아직 푼 문제가 없으면 None."""
        pygame.draw.rect(screen, CARD, rect, border_radius=6)
        scale = min(rect.w / 230, rect.h / 170)
        size = max(10, min(18, round(13 * scale ** 0.6)))
        pad = max(5, round(8 * min(scale, 2)))
        write(screen, i + 1, rect.x + pad, rect.y + 3, size, INK, True)
        head = f"{game.show(score)}  최고 {game.show(best)}" if rect.w > 150 else game.show(score)
        write(screen, head, rect.right - pad, rect.y + 3, size, MUTED, right=True)
        body = pygame.Rect(rect.x + pad, rect.y + 6 + font(size).get_height(), rect.w - 2 * pad, 0)
        body.h = rect.bottom - pad - body.y
        paint = {piano: self._piano, hangul: self._typing, merge2048: self._merge}[game]
        paint(screen, i, body, now, [part[i] for part in shown] if shown else None, moving)

    # ---- 과제별 ----
    def _piano(self, screen, i, body, now, state, moving):
        target, pressed = state or (None, None)
        kb = pygame.Rect(body.x, 0, body.w, round(body.h * 0.37))
        kb.bottom = body.bottom
        with_staff = body.w > 195
        cx = body.x + body.w * (0.74 if with_staff else 0.5)
        if with_staff:
            staff(screen, pygame.Rect(body.x + 4, body.y + 2, body.w * 0.46, kb.y - body.y - 12), target)
        centers = keyboard(screen, kb, target, pressed)
        on = [centers[k] for k in range(KEYS) if pressed and pressed[k]]
        r = max(6, (kb.y - body.y) * 0.33)
        self._creature(screen, i, cx, kb.y - r * 1.25, r, body.y, now, moving,
                       (on[0], on[-1]) if on else None, target == pressed if state else None)

    def _typing(self, screen, i, body, now, state, moving):
        target, pressed = state or (None, None)
        kb = pygame.Rect(body.x, 0, body.w, round(body.h * 0.46))
        kb.bottom = body.bottom
        room = kb.y - body.y
        centers = letter_keys(screen, kb, target, pressed)
        if state:
            wide = body.w > 260
            img = label(hangul.text(target), max(14, round(room * (0.55 if wide else 0.62))), INK, True)
            x = body.x + body.w * 0.24
            screen.blit(img, img.get_rect(center=(x, body.y + room * (0.38 if wide else 0.45))))
            if wide:
                typed = " ".join(hangul.ACTION_KEYS[a] for a, p in enumerate(pressed) if p) or "없음"
                write(screen, f"누른 글쇠: {typed}", x, body.y + room * 0.76, max(12, round(room * 0.09)), MUTED, center=True)
        on = sorted(centers[hangul.ACTION_KEYS[a]] for a, p in enumerate(pressed or ()) if p)
        r = max(6, room * 0.33)
        self._creature(screen, i, body.x + body.w * 0.68, kb.y - r * 1.25, r, body.y, now, moving,
                       (on[0], on[-1]) if on else None, target == pressed if state else None)

    def _merge(self, screen, i, body, now, state, moving):
        board, action, score = state or ([0] * 16, -1, 0)
        side = min(body.h, round(body.w * 0.6))
        grid = pygame.Rect(body.x, body.y + (body.h - side) // 2, side, side)
        tiles(screen, grid, board)
        left = pygame.Rect(grid.right, body.y, body.right - grid.right, body.h)
        r = max(6, min(left.w * 0.26, left.h * 0.2))
        cx, cy = left.centerx + 2, left.y + left.h * 0.42
        goals, action = None, int(action)
        if action >= 0:
            dx, dy = ARROWS[action]
            arrow = (cx, left.y + left.h * 0.7)
            a = r * 0.55
            pygame.draw.polygon(screen, FELT, [
                (arrow[0] + dx * a, arrow[1] + dy * a),
                (arrow[0] - dx * a + dy * a, arrow[1] - dy * a + dx * a),
                (arrow[0] - dx * a - dy * a, arrow[1] - dy * a - dx * a)])
            goals = ((cx - r * 1.2 + dx * r * 0.5, cy + r * 0.7 + dy * r * 0.6),
                     (cx + r * 1.2 + dx * r * 0.5, cy + r * 0.7 + dy * r * 0.6))
        self._creature(screen, i, cx, cy, r, body.y, now, moving, goals, True if state else None)
        if state:
            size = max(11, min(22, round(left.h * 0.13)))
            text = f"{int(score):,}점" if left.w > 100 else f"{int(score):,}"
            write(screen, text, cx, left.bottom - size * 1.35, size, INK, True, center=True)

    # ---- 음표 머리 모양 캐릭터 ----
    def _creature(self, screen, i, cx, cy, r, top, now, moving, goals, happy):
        color = pygame.Color(0)
        color.hsla = (i * 137.5 % 360, 45, 52, 100)
        cy += math.sin(now * 3 + i) * r * 0.06 if moving else 0
        rest = (cx - r * 1.2, cy + r * 0.9), (cx + r * 1.2, cy + r * 0.9)
        # 창 크기나 화면 수가 바뀌어도 팔이 어긋나지 않게 몸을 기준으로 한 상대 위치를 기억한다
        aims = [((g[0] - cx) / r, (g[1] - cy) / r) for g in goals or rest]
        arms = [(h[0] + (a[0] - h[0]) * 0.35, h[1] + (a[1] - h[1]) * 0.35) for h, a in zip(self.arms.get(i, aims), aims)]
        self.arms[i] = arms
        hands = [(cx + x * r, cy + y * r) for x, y in arms]
        width = max(2, round(r * 0.16))
        for side, hand in zip((-1, 1), hands):
            pygame.draw.line(screen, color, (cx + side * r * 0.9, cy + r * 0.2), hand, width)
            pygame.draw.circle(screen, color, hand, width * 1.1)
        pygame.draw.line(screen, color, (cx + r * 1.02, cy), (cx + r * 1.02, max(top, cy - r * 1.7)), width)
        pygame.draw.ellipse(screen, color, (cx - r * 1.15, cy - r * 0.88, r * 2.3, r * 1.76))
        eye = max(1, r * 0.13)
        for side in (-1, 1):
            ex = cx + side * r * 0.38
            if (now * 0.9 + i * 0.37) % 4 < 0.12:
                pygame.draw.line(screen, INK, (ex - eye, cy - r * 0.15), (ex + eye, cy - r * 0.15), 2)
            else:
                pygame.draw.circle(screen, INK, (ex, cy - r * 0.15), eye)
        if happy is not None:
            mouth = pygame.Rect(cx - r * 0.3, cy + r * 0.12, r * 0.6, r * 0.4)
            arc = (math.pi, 2 * math.pi) if happy else (0, math.pi)
            pygame.draw.arc(screen, INK, mouth, *arc, max(1, round(r * 0.08)))


def ring(screen, c, r, dark=False):
    """놓친 정답: 속이 빈 고리."""
    pygame.draw.circle(screen, "#ffc24a" if dark else MISSED, c, r, max(1, r // 3))


def cross(screen, c, r):
    """오답: X."""
    for d in (-1, 1):
        pygame.draw.line(screen, "#ffffff", (c[0] - r, c[1] - d * r), (c[0] + r, c[1] + d * r), max(1, r // 3))


def keyboard(screen, rect, target, pressed):
    """누른 건반과 정답을 표시하고 건반별 중심 좌표를 돌려준다."""
    centers, w = {}, rect.w / len(WHITES)
    pygame.draw.rect(screen, FELT, (rect.x, rect.y - 3, rect.w, 3))
    boxes = {k: pygame.Rect(round(rect.x + i * w), rect.y, round(rect.x + (i + 1) * w) - round(rect.x + i * w), rect.h)
             for i, k in enumerate(WHITES)}
    for k in range(KEYS):
        if is_black(k):
            left = boxes[k - 1]
            boxes[k] = pygame.Rect(round(left.right - w * 0.32), rect.y, max(3, round(w * 0.64)), round(rect.h * 0.6))
    for k in sorted(boxes, key=is_black):
        b = boxes[k]
        t, p = (target[k], pressed[k]) if target else (False, False)
        fill = HIT if t and p else WRONG if p else INK if is_black(k) else "#fbfcfd"
        pygame.draw.rect(screen, fill, b)
        pygame.draw.rect(screen, OUTLINE, b, 1)
        c = (b.centerx, b.bottom - max(5, b.w // 2 + 2))
        r = max(2, min(b.w // 2 - 1, 7))
        if t and not p:
            ring(screen, c, r, is_black(k))
        elif p and not t:
            cross(screen, c, r)
        centers[k] = (b.centerx, b.y + b.h * 0.35)
    return centers


def staff(screen, rect, target):
    """캐릭터에게 제시된 문제(잡음을 더하기 전)."""
    gap = rect.h / 15
    for line in (2, 4, 6, 8, 10):
        y = rect.bottom - (line + 1) * gap
        pygame.draw.line(screen, OUTLINE, (rect.x, y), (rect.right, y))
    if not target:
        return
    notes = [k for k in range(KEYS) if target[k]]
    for i, k in enumerate(notes):
        x, y = rect.x + rect.w * (i + 1) / (len(notes) + 1), rect.bottom - (STAFF[k] + 1) * gap
        if STAFF[k] in (0, 12, 13):  # 덧줄
            ly = rect.bottom - (min(STAFF[k], 12) + 1) * gap
            pygame.draw.line(screen, OUTLINE, (x - gap * 1.8, ly), (x + gap * 1.8, ly))
        pygame.draw.ellipse(screen, INK, (x - gap * 1.2, y - gap * 0.85, gap * 2.4, gap * 1.7))
        if is_black(k):
            img = label("#", max(9, round(gap * 3)), INK, True)
            screen.blit(img, img.get_rect(center=(x - gap * 2.6, y)))


def key_states(target, pressed):
    """자모 -> 'wrong' | 'missed' | 'hit'. 한 글쇠를 두 차례 쓰면(각) 나쁜 쪽을 보여준다."""
    states, order = {}, ("hit", "missed", "wrong")
    for key, t, p in zip(hangul.ACTION_KEYS, target, pressed):
        if t or p:
            now = "hit" if t and p else "wrong" if p else "missed"
            states[key] = max(states.get(key, "hit"), now, key=order.index)
    return states


def letter_keys(screen, rect, target, pressed):
    """두벌식 자판. 자모별 중심 좌표를 돌려준다."""
    centers, w, h = {}, rect.w / 10, rect.h / 3
    states = key_states(target, pressed) if target else {}
    gap = 1 if w < 22 else 3
    for row, keys in enumerate(KEY_ROWS):
        for col, key in enumerate(keys):
            b = pygame.Rect(round(rect.x + (col + row * 0.5) * w), round(rect.y + row * h), round(w) - gap, round(h) - gap)
            state = states.get(key)
            fill = {"hit": HIT, "wrong": WRONG}.get(state, "#fbfcfd")
            radius = min(4, b.w // 5)
            pygame.draw.rect(screen, fill, b, border_radius=radius)
            pygame.draw.rect(screen, OUTLINE, b, 1, border_radius=radius)
            r = max(2, min(b.w, b.h) // 2 - 2)
            if state == "missed":
                ring(screen, b.center, r)
            elif state == "wrong":
                cross(screen, b.center, min(r, 7))
            if b.w >= 20 and b.h >= 16 and state != "wrong":
                img = label(key, min(20, round(min(b.w, b.h) * 0.6)), "#ffffff" if state == "hit" else INK)
                screen.blit(img, img.get_rect(center=b.center))
            centers[key] = b.center
    return centers


def tiles(screen, rect, board):
    gap = max(1, rect.w // 40)
    pygame.draw.rect(screen, LINE, rect, border_radius=3)
    cell = (rect.w - gap * 5) / 4
    for n, e in enumerate(int(v) for v in board):
        x, y = rect.x + gap + n % 4 * (cell + gap), rect.y + gap + n // 4 * (cell + gap)
        b = pygame.Rect(round(x), round(y), round(x + cell) - round(x), round(y + cell) - round(y))
        pygame.draw.rect(screen, TILES[min(e, len(TILES) - 1)], b, border_radius=min(4, b.w // 6))
        if e:
            text = str(2 ** e)
            size = max(8, min(round(cell * 0.5), round(cell * 1.6 / len(text))))
            img = label(text, size, INK if e < 6 else "#ffffff", True)
            screen.blit(img, img.get_rect(center=b.center))
