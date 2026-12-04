"""Watch a trained agent fly, with a live view of what it sees and thinks."""

import sys
from pathlib import Path

import pygame
import torch

from .. import scores, ui
from ..paths import MODELS
from ..world import BIRD_IMGS, PIPE_WIDTH, WIN_HEIGHT, WIN_WIDTH
from .env import FlappyEnv
from .networks import load_network

FPS = 60
SPEEDS = (1, 2, 4, 8)
DEFAULT_MODEL = MODELS / "dueling_ddqn_v2.pth"
HUD = pygame.Rect(10, WIN_HEIGHT - 108, WIN_WIDTH - 20, 98)


class Agent:
    def __init__(self, path):
        self.path = Path(path)
        # The network is so small that the CPU beats the GPU round trip.
        self.network = load_network(self.path)
        self.q_values = (0.0, 0.0)

    def act(self, env):
        with torch.no_grad():
            self.q_values = self.network(torch.from_numpy(env.state()).unsqueeze(0))[0].tolist()
        return int(self.q_values[1] > self.q_values[0])


def _draw_vision(win, env):
    """Lines from the bird to the two gap corners fed to the network."""
    bird, pipe = env.world.bird, env.world.next_pipe()
    eye = BIRD_IMGS[0].get_rect(topleft=(bird.x, bird.y)).center
    x = pipe.x + PIPE_WIDTH // 2
    for y, color in ((pipe.height, ui.RED), (pipe.bottom, ui.GREEN)):
        pygame.draw.line(win, color, eye, (x, y), 3)
        pygame.draw.circle(win, color, (x, y), 7)


def _draw_hud(win, agent, env, speed):
    ui.panel(win, HUD, alpha=235)
    glide, flap = agent.q_values
    # Q-values are close to each other, so the bars show how far each is from their mean.
    margin = max(-1.0, min(1.0, (flap - glide) / 0.2))
    rows = (("Glide", glide, 0.5 - margin / 2), ("Flap", flap, 0.5 + margin / 2))
    for i, (name, value, share) in enumerate(rows):
        y = HUD.y + 25 + i * 26
        chosen = value == max(glide, flap)
        ui.text(win, name, 16, ui.INK, None, midleft=(HUD.x + 16, y))
        bar = pygame.Rect(HUD.x + 76, y - 7, 150, 14)
        pygame.draw.rect(win, ui.WHITE, bar, border_radius=7)
        fill = pygame.Rect(bar.x, bar.y, max(14, round(bar.width * share)), bar.height)
        pygame.draw.rect(win, ui.GREEN if chosen else ui.GREY, fill, border_radius=7)
        ui.text(win, f"{value:.2f}", 16, ui.INK, None, midleft=(bar.right + 10, y))
    ui.text(win, agent.path.stem, 15, ui.INK, None, midright=(HUD.right - 14, HUD.y + 25))
    ui.text(win, f"Speed x{speed}", 15, ui.INK, None, midright=(HUD.right - 14, HUD.y + 51))
    ui.text(win, "Up/Down speed   M model   V vision   Esc menu", 13, ui.INK, None,
            center=(HUD.centerx, HUD.y + 80))


def run(win, model=None):
    """Let the agent play game after game until the viewer leaves."""
    clock = pygame.time.Clock()
    agent = Agent(model or DEFAULT_MODEL)
    playlist = sorted(MODELS.glob("*.pth"))
    if agent.path.resolve() not in [p.resolve() for p in playlist]:
        playlist.append(agent.path)
    env = FlappyEnv()
    speed = 0
    vision = True

    while True:
        clock.tick(FPS)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                sys.exit()
            if event.type != pygame.KEYDOWN:
                continue
            if event.key == pygame.K_ESCAPE:
                scores.submit("ai", env.world.score)
                return
            if event.key == pygame.K_UP:
                speed = min(speed + 1, len(SPEEDS) - 1)
            elif event.key == pygame.K_DOWN:
                speed = max(speed - 1, 0)
            elif event.key == pygame.K_v:
                vision = not vision
            elif event.key == pygame.K_m:
                scores.submit("ai", env.world.score)
                names = [p.resolve() for p in playlist]
                index = (names.index(agent.path.resolve()) + 1) % len(playlist)
                agent = Agent(playlist[index])
                env = FlappyEnv()

        for _ in range(SPEEDS[speed]):
            env.step(agent.act(env))
            if env.world.dead:
                scores.submit("ai", env.world.score)
                print(f"{agent.path.stem}: {env.world.score} pipes")
                env = FlappyEnv()

        env.world.draw(win)
        if vision:
            _draw_vision(win, env)
        ui.text(win, env.world.score, 52, midtop=(WIN_WIDTH // 2, 20))
        _draw_hud(win, agent, env, SPEEDS[speed])
        pygame.display.update()
