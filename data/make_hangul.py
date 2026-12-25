"""타자 과제의 글자 그림을 만든다. 결과(hangul.npz)가 저장소에 있으므로 다시 실행할 필요는 없다.

사용: python data/make_hangul.py NanumGothic.ttf
"""
import sys
from pathlib import Path

import numpy as np
import pygame

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from games.hangul import SIDE, SYLLABLES  # noqa: E402

pygame.font.init()
font = pygame.font.Font(sys.argv[1], 64)
images = np.zeros((len(SYLLABLES), SIDE, SIDE), np.uint8)
for i, (_, _, _, char) in enumerate(SYLLABLES):
    glyph = font.render(char, True, "white", "black")
    box = pygame.Rect(0, 0, 64, 64)
    box.center = glyph.get_rect().center
    canvas = pygame.Surface((64, 64))
    canvas.blit(glyph, (-box.x, -box.y))
    small = pygame.transform.smoothscale(canvas, (SIDE, SIDE))
    images[i] = pygame.surfarray.array3d(small)[:, :, 0].T
np.savez_compressed(Path(__file__).with_name("hangul.npz"), images=images)
