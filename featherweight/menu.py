"""Main menu and mode launcher."""

import sys

import pygame

from . import play, scores, ui
from .world import BG_IMG, WIN_WIDTH, Base, Bird

MODES = ("play", "hand", "ai")


def launch(win, mode, model=None, camera=0):
    """Run one mode. Returns an error message to show, or None.

    Heavy libraries are imported here, so each mode only needs its own.
    """
    try:
        if mode == "play":
            return play.run(win, play.KeyboardController())
        if mode == "hand":
            from .hand import HandController
            return play.run(win, HandController(camera))
        from .drl import watch
        return watch.run(win, model)
    except ImportError as err:
        print(f"Import failed: {err}")
        return f"Missing package: {err.name or 'see console'}"


def run(win, model=None, camera=0):
    clock = pygame.time.Clock()
    bird, base = Bird(x=WIN_WIDTH // 2 - 34, y=215), Base()
    buttons = {
        "play": ui.Button("1  Spacebar", 330),
        "hand": ui.Button("2  Hand", 420),
        "ai": ui.Button("3  Neural network", 510),
    }
    error = None

    def refresh():
        for mode, button in buttons.items():
            button.hint = f"Best: {scores.best(mode)}"

    refresh()
    while True:
        clock.tick(60)
        chosen = None
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return
                for i, mode in enumerate(MODES):
                    # Scancodes are physical keys, so this also works on AZERTY keyboards.
                    if event.scancode in (pygame.KSCAN_1 + i, pygame.KSCAN_KP1 + i):
                        chosen = mode
            for mode, button in buttons.items():
                if button.clicked(event):
                    chosen = mode
        if chosen:
            error = launch(win, chosen, model, camera)
            refresh()
            continue

        base.move()
        win.blit(BG_IMG, (0, 0))
        base.draw(win)
        bird.draw(win)
        ui.text(win, "Featherweight", 54, ui.YELLOW, center=(WIN_WIDTH // 2, 120))
        ui.text(win, "one bird, three pilots", 22, center=(WIN_WIDTH // 2, 175))
        for button in buttons.values():
            button.draw(win)
        if error:
            ui.text(win, error, 18, ui.RED, ui.WHITE, center=(WIN_WIDTH // 2, 635))
        pygame.display.update()
