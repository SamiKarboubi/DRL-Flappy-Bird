"""Game physics and sprites, shared by every mode.

The trained agents depend on the exact numbers in this file (gravity, flap
strength, pipe speed, update order). Changing them means retraining.
"""

import random

import pygame

from .paths import ASSETS

WIN_WIDTH, WIN_HEIGHT = 500, 800
FLOOR_Y = 730          # A bird touching this line is dead
BIRD_X, BIRD_Y = 230, 350
PIPE_SPAWN_X = 600


def _load(name):
    return pygame.transform.scale2x(pygame.image.load(str(ASSETS / name)))


BIRD_IMGS = [_load(f"bird{i}.png") for i in range(1, 4)]
PIPE_BOTTOM_IMG = _load("pipe.png")
PIPE_TOP_IMG = pygame.transform.flip(PIPE_BOTTOM_IMG, False, True)
BASE_IMG = _load("base.png")
BG_IMG = _load("bg.png")

# Building a mask is expensive, so it is done once per sprite, not per frame.
BIRD_MASKS = [pygame.mask.from_surface(img) for img in BIRD_IMGS]
PIPE_TOP_MASK = pygame.mask.from_surface(PIPE_TOP_IMG)
PIPE_BOTTOM_MASK = pygame.mask.from_surface(PIPE_BOTTOM_IMG)

PIPE_WIDTH = PIPE_BOTTOM_IMG.get_width()
PIPE_HEIGHT = PIPE_BOTTOM_IMG.get_height()
BIRD_HEIGHT = BIRD_IMGS[0].get_height()


class Bird:
    FLAP_VEL = -8.5
    GRAVITY = 1.2
    MAX_FALL = 14
    MAX_ROTATION = 25
    ROT_VEL = 50
    ANIMATION_TIME = 5
    ANIMATION = (0, 1, 2, 1)

    def __init__(self, x=BIRD_X, y=BIRD_Y):
        self.x = x
        self.y = y
        self.tilt = 0
        self.tick_count = 0
        self.vel = 0
        self.current_vel = 0    # Displacement of the last frame, seen by the agent
        self.flap_y = y         # Height at which the last flap happened
        self.img_count = 0
        self.frame = 0

    def flap(self):
        self.vel = self.FLAP_VEL
        self.tick_count = 0
        self.flap_y = self.y

    def move(self):
        self.tick_count += 1
        d = self.vel * self.tick_count + self.GRAVITY * self.tick_count ** 2
        d = min(d, self.MAX_FALL)
        if d < 0:
            d -= 2
        self.current_vel = d
        self.y += d

        if d < 0 or self.y < self.flap_y + 50:
            self.tilt = max(self.tilt, self.MAX_ROTATION)
        elif self.tilt > -70:
            self.tilt -= self.ROT_VEL

    def draw(self, win):
        self.img_count += 1
        self.frame = self.ANIMATION[self.img_count // self.ANIMATION_TIME % len(self.ANIMATION)]
        img = BIRD_IMGS[self.frame]
        rotated = pygame.transform.rotate(img, self.tilt)
        center = img.get_rect(topleft=(self.x, self.y)).center
        win.blit(rotated, rotated.get_rect(center=center).topleft)

    @property
    def mask(self):
        return BIRD_MASKS[self.frame]


class Pipe:
    VEL = 5

    def __init__(self, x, gap, height_range):
        self.x = x
        self.passed = False
        self.height = random.randrange(*height_range)   # Bottom edge of the top pipe
        self.bottom = self.height + gap                 # Top edge of the bottom pipe
        self.top = self.height - PIPE_HEIGHT

    def move(self):
        self.x -= self.VEL

    def draw(self, win):
        win.blit(PIPE_TOP_IMG, (self.x, self.top))
        win.blit(PIPE_BOTTOM_IMG, (self.x, self.bottom))

    def collide(self, bird):
        dx, y = self.x - bird.x, round(bird.y)
        return bool(
            bird.mask.overlap(PIPE_TOP_MASK, (dx, self.top - y))
            or bird.mask.overlap(PIPE_BOTTOM_MASK, (dx, self.bottom - y))
        )


class Base:
    VEL = 5
    Y = 720
    WIDTH = BASE_IMG.get_width()

    def __init__(self):
        self.x1 = 0
        self.x2 = self.WIDTH

    def move(self):
        self.x1 -= self.VEL
        self.x2 -= self.VEL
        if self.x1 + self.WIDTH < 0:
            self.x1 = self.x2 + self.WIDTH
        if self.x2 + self.WIDTH < 0:
            self.x2 = self.x1 + self.WIDTH

    def draw(self, win):
        win.blit(BASE_IMG, (self.x1, self.Y))
        win.blit(BASE_IMG, (self.x2, self.Y))


class World:
    """One bird, its pipes and the rules. Knows nothing about who is flying."""

    def __init__(self, gap, height_range, deadly_ceiling, start_y=BIRD_Y):
        self.gap = gap
        self.height_range = height_range
        self.deadly_ceiling = deadly_ceiling
        self.bird = Bird(y=start_y)
        self.base = Base()
        self.pipes = [self._new_pipe()]
        self.score = 0
        self.dead = False

    def _new_pipe(self):
        return Pipe(PIPE_SPAWN_X, self.gap, self.height_range)

    def next_pipe(self):
        """First pipe whose right edge is still ahead of the bird's left edge."""
        return next((p for p in self.pipes if p.x + PIPE_WIDTH > self.bird.x), self.pipes[0])

    def step(self, flap):
        """Advance one frame. Returns True when a pipe was just passed."""
        bird = self.bird
        if flap:
            bird.flap()
        bird.move()

        if bird.y < 0:
            if self.deadly_ceiling:
                self.dead = True
            else:
                # Without this, a player could simply fly over the pipes.
                bird.y = 0

        passed = False
        for pipe in self.pipes:
            if pipe.collide(bird):
                self.dead = True
            if not pipe.passed and pipe.x < bird.x:
                pipe.passed = passed = True
            pipe.move()

        # A pipe is dropped one frame after leaving the screen entirely.
        self.pipes = [p for p in self.pipes if p.x + Pipe.VEL + PIPE_WIDTH >= 0]
        if passed:
            self.score += 1
            self.pipes.append(self._new_pipe())

        if bird.y + BIRD_HEIGHT >= FLOOR_Y:
            self.dead = True

        self.base.move()
        return passed

    def draw(self, win):
        win.blit(BG_IMG, (0, 0))
        for pipe in self.pipes:
            pipe.draw(win)
        self.base.draw(win)
        self.bird.draw(win)


def human_world():
    """Forgiving settings for people: wide gap, harmless ceiling."""
    return World(gap=270, height_range=(50, 450), deadly_ceiling=False)
