"""Human game loop, driven by any controller (keyboard or hand)."""

import sys

import pygame

from . import scores, ui
from .world import WIN_HEIGHT, WIN_WIDTH, human_world

FPS = 30
CENTER_X = WIN_WIDTH // 2
RETRY_DELAY = 600    # ms during which flaps are ignored after a crash


class KeyboardController:
    mode = "play"
    hint = "Space to flap"
    ready = True
    error = None

    def wants_flap(self, events):
        return any(
            (e.type == pygame.KEYDOWN and e.key in (pygame.K_SPACE, pygame.K_UP))
            or (e.type == pygame.MOUSEBUTTONDOWN and e.button == 1)
            for e in events
        )

    def draw(self, win):
        pass

    def close(self):
        pass


def _events():
    events = pygame.event.get()
    if any(e.type == pygame.QUIT for e in events):
        sys.exit()
    return events


def _pressed(events, key):
    return any(e.type == pygame.KEYDOWN and e.key == key for e in events)


def _play_round(win, clock, controller):
    """Play until the bird crashes. Returns the world, or None to leave."""
    world = human_world()
    started = paused = False

    while not world.dead:
        clock.tick(FPS)
        events = _events()
        if _pressed(events, pygame.K_ESCAPE) or controller.error:
            return None
        if started and _pressed(events, pygame.K_p):
            paused = not paused

        flap = controller.wants_flap(events)
        if not started and controller.ready and flap:
            started = True
        if started and not paused:
            world.step(flap)

        world.draw(win)
        controller.draw(win)
        ui.text(win, world.score, 52, midtop=(CENTER_X, 20))
        if not started:
            ui.text(win, "Get ready", 44, ui.YELLOW, center=(CENTER_X, 230))
            ui.text(win, controller.hint, 22, center=(CENTER_X, 480))
            ui.text(win, "P pause   Esc menu", 16, center=(CENTER_X, 520))
        elif paused:
            ui.dim(win)
            ui.text(win, "Paused", 48, center=(CENTER_X, WIN_HEIGHT // 2))
        pygame.display.update()

    return world


def _game_over(win, clock, controller, world):
    """Show the result. Returns True to play again."""
    new_best = scores.submit(controller.mode, world.score)
    best = scores.best(controller.mode)
    retry = ui.Button("Try again", 430, "or just flap")
    leave = ui.Button("Menu", 520)
    crashed_at = pygame.time.get_ticks()
    armed = False    # A fist still closed from the crash must not restart the game

    while True:
        clock.tick(FPS)
        events = _events()
        if _pressed(events, pygame.K_ESCAPE) or controller.error:
            return False
        if any(leave.clicked(e) for e in events):
            return False
        if any(retry.clicked(e) for e in events):
            return True

        flap = controller.wants_flap(events)
        if pygame.time.get_ticks() - crashed_at > RETRY_DELAY:
            if armed and flap:
                return True
            armed = armed or not flap

        world.draw(win)
        ui.dim(win)
        controller.draw(win)
        ui.text(win, "Game over", 52, ui.YELLOW, center=(CENTER_X, 200))
        box = pygame.Rect(90, 260, 320, 140)
        ui.panel(win, box)
        ui.text(win, f"Score  {world.score}", 30, ui.INK, None, center=(CENTER_X, 300))
        if new_best:
            ui.text(win, "New best!", 24, ui.RED, None, center=(CENTER_X, 355))
        else:
            ui.text(win, f"Best  {best}", 24, ui.INK, None, center=(CENTER_X, 355))
        retry.draw(win)
        leave.draw(win)
        pygame.display.update()


def run(win, controller):
    """Play rounds until the player leaves. Returns an error message or None."""
    clock = pygame.time.Clock()
    try:
        while True:
            world = _play_round(win, clock, controller)
            if world is None or not _game_over(win, clock, controller, world):
                return controller.error
    finally:
        controller.close()
