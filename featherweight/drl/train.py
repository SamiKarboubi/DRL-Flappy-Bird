"""Train a dueling double DQN on a flock of birds flying in parallel.

Everything is written to a new folder in runs/, so the bundled models are
never overwritten. Press Ctrl+C to stop early and keep the best checkpoint.
"""

import random
from collections import deque
from datetime import datetime

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from ..paths import RUNS
from .env import ACTION_SIZE, STATE_SIZE, FlappyEnv
from .networks import DuelingQNetwork

LEARNING_RATE = 1e-3
GAMMA = 0.99
BATCH_SIZE = 512
BUFFER_SIZE = 50_000
WARMUP_STEPS = 3000
LEARN_EVERY = 2
TAU = 0.005                  # Share of the online network blended into the target
EPSILON_START = 1.0
EPSILON_END = 0.01
EPSILON_DECAY = 0.99985      # Per episode
MAX_EPISODE_FRAMES = 10_000  # About 135 pipes; a perfect bird would never land
REPORT_EVERY = 20


class ReplayBuffer:
    def __init__(self, capacity, device):
        self.buffer = deque(maxlen=capacity)
        self.device = device

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        states, actions, rewards, next_states, dones = zip(*random.sample(self.buffer, batch_size))

        def tensor(values, dtype=torch.float32):
            return torch.as_tensor(np.array(values), dtype=dtype, device=self.device)

        return (tensor(states), tensor(actions, torch.int64), tensor(rewards),
                tensor(next_states), tensor(dones))

    def __len__(self):
        return len(self.buffer)


class Learner:
    def __init__(self, device):
        self.device = device
        self.online = DuelingQNetwork(STATE_SIZE, ACTION_SIZE).to(device)
        self.target = DuelingQNetwork(STATE_SIZE, ACTION_SIZE).to(device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        self.optimizer = optim.Adam(self.online.parameters(), lr=LEARNING_RATE)
        self.criterion = nn.HuberLoss()
        self.memory = ReplayBuffer(BUFFER_SIZE, device)

    def act(self, states, epsilon):
        """Epsilon-greedy action for each bird."""
        with torch.no_grad():
            greedy = self.online(torch.as_tensor(states, device=self.device)).argmax(dim=1).cpu().numpy()
        explore = np.random.random(len(states)) < epsilon
        return np.where(explore, np.random.randint(0, ACTION_SIZE, len(states)), greedy)

    def learn(self):
        if len(self.memory) < BATCH_SIZE:
            return
        states, actions, rewards, next_states, dones = self.memory.sample(BATCH_SIZE)
        q_values = self.online(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # Double DQN: the online network picks the action, the target one grades it.
        with torch.no_grad():
            next_actions = self.online(next_states).argmax(dim=1, keepdim=True)
            next_q = self.target(next_states).gather(1, next_actions).squeeze(1)
            target_q = rewards + GAMMA * next_q * (1 - dones)

        loss = self.criterion(q_values, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), max_norm=10)
        self.optimizer.step()

        # Soft update after every learning step. TAU is small, so doing this only
        # once in a while would leave the target close to its random weights.
        with torch.no_grad():
            for target, online in zip(self.target.parameters(), self.online.parameters()):
                target.lerp_(online, TAU)


def _run_episode(learner, n_birds, epsilon, total_steps):
    """Fly until every bird is dead. Returns (mean reward, best score, total steps)."""
    flock = [FlappyEnv(start_y=random.randint(300, 400)) for _ in range(n_birds)]
    alive = list(flock)
    total_reward = 0.0

    for _ in range(MAX_EPISODE_FRAMES):
        states = np.stack([env.state() for env in alive])
        actions = learner.act(states, 1.0 if total_steps < WARMUP_STEPS else epsilon)

        for env, state, action in zip(alive, states, actions):
            reward, dead = env.step(int(action))
            learner.memory.push(state, int(action), reward, env.state(), float(dead))
            total_reward += reward

        total_steps += 1
        if total_steps >= WARMUP_STEPS and total_steps % LEARN_EVERY == 0:
            learner.learn()

        alive = [env for env in alive if not env.world.dead]
        if not alive:
            break

    return total_reward / n_birds, max(env.world.score for env in flock), total_steps


def _save_curve(rewards, path):
    matplotlib.use("Agg")    # Write to a file, no window needed
    import matplotlib.pyplot as plt

    plt.figure(figsize=(10, 5))
    plt.plot(rewards, alpha=0.3, label="Episode reward")
    if len(rewards) >= REPORT_EVERY:
        smoothed = np.convolve(rewards, np.ones(REPORT_EVERY) / REPORT_EVERY, mode="valid")
        plt.plot(range(REPORT_EVERY - 1, len(rewards)), smoothed, linewidth=2,
                 label=f"{REPORT_EVERY}-episode mean")
    plt.xlabel("Episode")
    plt.ylabel("Mean reward per bird")
    plt.title("Dueling double DQN training")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def train(episodes=20_000, n_birds=64):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = RUNS / datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True)
    print(f"Training {n_birds} birds on {device}, saving to {run_dir}")

    learner = Learner(device)
    epsilon = EPSILON_START
    total_steps = 0
    rewards = []
    best_mean = -float("inf")

    try:
        for episode in range(1, episodes + 1):
            reward, score, total_steps = _run_episode(learner, n_birds, epsilon, total_steps)
            rewards.append(reward)
            epsilon = max(EPSILON_END, epsilon * EPSILON_DECAY)

            if episode % REPORT_EVERY == 0:
                mean = np.mean(rewards[-REPORT_EVERY:])
                print(f"Ep {episode:5d} | Best score {score:3d} | Reward {reward:7.2f} "
                      f"| Mean-{REPORT_EVERY} {mean:7.2f} | Eps {epsilon:.3f}")
                if mean > best_mean:
                    best_mean = mean
                    torch.save(learner.online.state_dict(), run_dir / "best.pth")
                    print(f"  -> New best model saved (mean={mean:.2f})")
    except KeyboardInterrupt:
        print("\nStopped early.")

    if rewards:
        _save_curve(rewards, run_dir / "training_curve.png")
    if (run_dir / "best.pth").exists():
        print(f'Watch it with: python main.py ai --model "{run_dir / "best.pth"}"')
