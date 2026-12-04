"""Reinforcement learning view of the game: state, action, reward."""

import numpy as np

from ..world import BIRD_Y, WIN_HEIGHT, WIN_WIDTH, World

STATE_SIZE = 6
ACTION_SIZE = 2       # 0: glide, 1: flap
FLAP_COOLDOWN = 8     # Minimum number of frames between two flaps


class FlappyEnv:
    def __init__(self, start_y=BIRD_Y):
        self.world = World(gap=220, height_range=(80, 410), deadly_ceiling=True, start_y=start_y)
        self.frames_since_flap = FLAP_COOLDOWN

    @property
    def can_flap(self):
        return self.frames_since_flap >= FLAP_COOLDOWN

    def state(self):
        bird, pipe = self.world.bird, self.world.next_pipe()
        return np.array([
            bird.y / WIN_HEIGHT,
            bird.current_vel / 15.0,
            (pipe.x - bird.x) / WIN_WIDTH,
            pipe.height / WIN_HEIGHT,
            pipe.bottom / WIN_HEIGHT,
            float(self.can_flap),
        ], dtype=np.float32)

    def step(self, action):
        """Play one frame. Returns (reward, dead)."""
        flap = action == 1 and self.can_flap
        self.frames_since_flap = 0 if flap else self.frames_since_flap + 1
        passed = self.world.step(flap)
        return self._reward(passed), self.world.dead

    def _reward(self, passed):
        if self.world.dead:
            return -1.0
        if passed:
            return 1.0
        # Tiny bonus for staying near the gap: it guides early exploration.
        pipe = self.world.next_pipe()
        gap_center = (pipe.height + pipe.bottom) / 2
        return 0.01 * (1 - abs(self.world.bird.y - gap_center) / WIN_HEIGHT)
