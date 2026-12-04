"""Small drawing helpers shared by the menu and the game modes."""

from functools import lru_cache

import pygame

from .world import WIN_WIDTH

WHITE = (255, 255, 255)
INK = (52, 45, 58)
CREAM = (250, 240, 205)
YELLOW = (250, 200, 60)
GREEN = (115, 190, 70)
RED = (230, 95, 75)
GREY = (150, 145, 150)


@lru_cache(maxsize=None)
def font(size):
    return pygame.font.SysFont("comicsans", size, bold=True)


def text(win, message, size, color=WHITE, outline=INK, **anchor):
    """Draw outlined text. The anchor is any pygame Rect keyword, e.g. center=(x, y)."""
    surface = font(size).render(str(message), True, color)
    rect = surface.get_rect(**anchor)
    if outline:
        shadow = font(size).render(str(message), True, outline)
        for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2), (2, 3)):
            win.blit(shadow, rect.move(dx, dy))
    win.blit(surface, rect)
    return rect


def panel(win, rect, color=CREAM, border=INK, alpha=255):
    layer = pygame.Surface(rect.size, pygame.SRCALPHA)
    pygame.draw.rect(layer, (*color, alpha), layer.get_rect(), border_radius=12)
    pygame.draw.rect(layer, (*border, 255), layer.get_rect(), 3, border_radius=12)
    win.blit(layer, rect)


def dim(win, alpha=110):
    layer = pygame.Surface(win.get_size(), pygame.SRCALPHA)
    layer.fill((0, 0, 0, alpha))
    win.blit(layer, (0, 0))


class Button:
    def __init__(self, label, y, hint="", width=320, height=74):
        self.rect = pygame.Rect((WIN_WIDTH - width) // 2, y, width, height)
        self.label = label
        self.hint = hint

    def draw(self, win):
        hovered = self.rect.collidepoint(pygame.mouse.get_pos())
        panel(win, self.rect, YELLOW if hovered else CREAM)
        shift = -11 if self.hint else 0
        cx, cy = self.rect.center
        text(win, self.label, 24, INK, None, center=(cx, cy + shift))
        if self.hint:
            text(win, self.hint, 14, INK, None, center=(cx, cy + 18))

    def clicked(self, event):
        return (event.type == pygame.MOUSEBUTTONDOWN and event.button == 1
                and self.rect.collidepoint(event.pos))
