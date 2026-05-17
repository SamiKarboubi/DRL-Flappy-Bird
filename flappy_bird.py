import os
import random
import numpy as np
import pygame
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import matplotlib.pyplot as plt
from collections import deque
from models import QNetwork, ReplayBuffer
import sys

LEARNING_RATE   = 1e-3
GAMMA           = 0.99
BATCH_SIZE      = 512
WARMUP_STEPS    = 3000
TARGET_UPDATE_FREQ = 4000
EPSILON_START   = 1.0
EPSILON_END     = 0.01
EPSILON_DECAY   = 0.99985
MAX_EPISODES    = 20000

pygame.font.init()
WIN_WIDTH, WIN_HEIGHT = 500, 800            
FRAME_JUMP_COOLDOWN = 12       
BIRDS_IMGS = [pygame.transform.scale2x(pygame.image.load(os.path.join("imgs", f"bird{i}.png"))) for i in range(1, 4)]
PIPE_IMG   = pygame.transform.scale2x(pygame.image.load(os.path.join("imgs", "pipe.png")))
BASE_IMG   = pygame.transform.scale2x(pygame.image.load(os.path.join("imgs", "base.png")))
BG_IMG     = pygame.transform.scale2x(pygame.image.load(os.path.join("imgs", "bg.png")))
STAT_FONT  = pygame.font.SysFont("comicsans", 30)


class Bird:
    IMGS = BIRDS_IMGS
    MAX_ROTATION = 25
    ROT_VEL = 50
    ANIMATION_TIME = 5

    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.tilt = 0
        self.tick_count = 0
        self.vel = 0
        self.current_vel = 0
        self.height = self.y
        self.img_count = 0
        self.img = self.IMGS[0]

    def jump(self):
        self.vel = -8.5
        self.tick_count = 0
        self.height = self.y

    def move(self):
        self.tick_count += 1
        d = self.vel * self.tick_count + 1.2 * self.tick_count ** 2
        d = min(d, 14)
        if d < 0:
            d -= 2
        self.current_vel = d
        self.y += d
        if d < 0 or self.y < self.height + 50:
            self.tilt = max(self.tilt, self.MAX_ROTATION)
        elif self.tilt > -70:
            self.tilt -= self.ROT_VEL

    def draw(self, win):
        self.img_count += 1
        cycle = self.img_count % (self.ANIMATION_TIME * 4)
        if   cycle < self.ANIMATION_TIME:     self.img = self.IMGS[0]
        elif cycle < self.ANIMATION_TIME * 2: self.img = self.IMGS[1]
        elif cycle < self.ANIMATION_TIME * 3: self.img = self.IMGS[2]
        else:                                  self.img = self.IMGS[1]
        if self.tilt <= -80:
            self.img = self.IMGS[1]
        rotated = pygame.transform.rotate(self.img, self.tilt)
        new_rect = rotated.get_rect(center=self.img.get_rect(topleft=(self.x, self.y)).center)
        win.blit(rotated, new_rect.topleft)

    def get_mask(self):
        return pygame.mask.from_surface(self.img)


class Pipe:
    GAP = 220
    VEL = 5

    def __init__(self, x):
        self.x = x
        self.PIPE_TOP    = pygame.transform.flip(PIPE_IMG, False, True)
        self.PIPE_BOTTOM = PIPE_IMG
        self.passed = False
        self.set_height()

    def set_height(self):
        self.height = random.randrange(80, 410)
        self.top    = self.height - self.PIPE_TOP.get_height()
        self.bottom = self.height + self.GAP

    def move(self):
        self.x -= self.VEL

    def draw(self, win):
        win.blit(self.PIPE_TOP,    (self.x, self.top))
        win.blit(self.PIPE_BOTTOM, (self.x, self.bottom))

    def collide(self, bird):
        bird_mask   = bird.get_mask()
        top_mask    = pygame.mask.from_surface(self.PIPE_TOP)
        bottom_mask = pygame.mask.from_surface(self.PIPE_BOTTOM)
        top_offset    = (self.x - bird.x, self.top    - round(bird.y))
        bottom_offset = (self.x - bird.x, self.bottom - round(bird.y))
        return bird_mask.overlap(top_mask, top_offset) or bird_mask.overlap(bottom_mask, bottom_offset)


class Base:
    VEL   = 5
    WIDTH = BASE_IMG.get_width()
    IMG   = BASE_IMG

    def __init__(self, y):
        self.y  = y
        self.x1 = 0
        self.x2 = self.WIDTH

    def move(self):
        self.x1 -= self.VEL
        self.x2 -= self.VEL
        if self.x1 + self.WIDTH < 0: self.x1 = self.x2 + self.WIDTH
        if self.x2 + self.WIDTH < 0: self.x2 = self.x1 + self.WIDTH

    def draw(self, win):
        win.blit(self.IMG, (self.x1, self.y))
        win.blit(self.IMG, (self.x2, self.y))


def get_state(bird, pipes, frames_since_jump):
    
    pipe = next((p for p in pipes if p.x + PIPE_IMG.get_width() > bird.x), pipes[0])
    can_jump = 1.0 if frames_since_jump >= FRAME_JUMP_COOLDOWN else 0.0
    state = np.array([
        bird.y        / WIN_HEIGHT,
        bird.current_vel      / 15.0,
        (pipe.x - bird.x) / WIN_WIDTH,
        pipe.height   / WIN_HEIGHT,
        pipe.bottom   / WIN_HEIGHT,
        can_jump,
    ], dtype=np.float32)
    return state


def draw_window(win, bird, pipes, base, score, episode, epsilon):
    win.blit(BG_IMG, (0, 0))
    for pipe in pipes:
        pipe.draw(win)
    base.draw(win)
    bird.draw(win)
    win.blit(STAT_FONT.render(f"Score: {score}",   1, (255,255,255)), (10, 10))
    win.blit(STAT_FONT.render(f"Ep: {episode}",    1, (255,255,255)), (10, 40))
    win.blit(STAT_FONT.render(f"Eps: {epsilon:.3f}", 1, (255,255,255)), (10, 70))
    pygame.display.update()


device     = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
online_net1 = QNetwork(6, 2).to(device)
online_net2 = QNetwork(6, 2).to(device)
target_net1 = QNetwork(6, 2).to(device)
target_net2 = QNetwork(6, 2).to(device)
target_net1.load_state_dict(online_net1.state_dict())
target_net2.load_state_dict(online_net2.state_dict())
target_net1.eval()
target_net2.eval()

memory    = ReplayBuffer(capacity=100_000)
optimizer1 = optim.Adam(online_net1.parameters(), lr=LEARNING_RATE)
optimizer2 = optim.Adam(online_net2.parameters(), lr=LEARNING_RATE)


def train_step():
    if len(memory) < BATCH_SIZE:
        return None
    states, actions, rewards, next_states, dones = memory.sample(BATCH_SIZE)

    q_values1 = online_net1(states).gather(1, actions.unsqueeze(1)).squeeze(1)
    q_values2 = online_net2(states).gather(1, actions.unsqueeze(1)).squeeze(1)

    with torch.no_grad():
        next_actions = online_net1(next_states).argmax(dim=1)
        next_q1      = target_net1(next_states).gather(1, next_actions.unsqueeze(1)).squeeze(1)
        next_q2       = target_net2(next_states).gather(1, next_actions.unsqueeze(1)).squeeze(1)
        next_q = torch.min(next_q1,next_q2)
        target_q     = rewards + GAMMA * next_q * (1 - dones)


    loss1 = F.mse_loss(q_values1, target_q)
    loss2 = F.mse_loss(q_values2, target_q)

    optimizer1.zero_grad()
    loss1.backward()
    torch.nn.utils.clip_grad_norm_(online_net1.parameters(), max_norm=10)
    optimizer1.step()

    optimizer2.zero_grad()
    loss2.backward()
    torch.nn.utils.clip_grad_norm_(online_net2.parameters(), max_norm=10)
    optimizer2.step()

    return loss1.item() + loss2.item()


def main():
    pygame.init()
    win = pygame.display.set_mode((WIN_WIDTH, WIN_HEIGHT))
    pygame.display.set_caption("Flappy Bird — DDQN")
    clock = pygame.time.Clock()

    epsilon      = EPSILON_START
    total_steps  = 0
    episode_rewards = []
    best_mean    = -float('inf')

    for episode in range(1, MAX_EPISODES + 1):

        frames_since_jump = FRAME_JUMP_COOLDOWN  
        bird  = Bird(230, 350)
        base  = Base(720)
        pipes = [Pipe(600)]
        score = 0
        episode_reward = 0
        done  = False

        state = get_state(bird, pipes, frames_since_jump)

        while not done:

            
            if total_steps < WARMUP_STEPS or random.random() < epsilon:
                action = random.randint(0, 1)
            else:
                online_net1.eval()
                online_net2.eval()
                with torch.no_grad():
                    s_t    = torch.FloatTensor(state).unsqueeze(0).to(device)
                    q1 = online_net1(s_t)
                    q2 = online_net2(s_t)
                    action = ((q1+q2)/2).argmax().item() 
                online_net1.train()
                online_net2.train()

            if action == 1 and frames_since_jump >= FRAME_JUMP_COOLDOWN:
                bird.jump()
                frames_since_jump = 0
            else:
                frames_since_jump += 1

            bird.move()

            add_pipe, rem = False, []
            for pipe in pipes:
                if pipe.collide(bird):
                    done = True
                if pipe.x + pipe.PIPE_TOP.get_width() < 0:
                    rem.append(pipe)
                if not pipe.passed and pipe.x < bird.x:
                    pipe.passed = True
                    add_pipe    = True
                pipe.move()

            if add_pipe:
                score += 1
                pipes.append(Pipe(600))
            for r in rem:
                pipes.remove(r)

            if bird.y + bird.img.get_height() >= 730 or bird.y < 0:
                done = True

            if done:
                reward = -1.0
            elif add_pipe:
                reward = 1.0
            else:
                next_pipe = next((p for p in pipes if p.x + p.PIPE_TOP.get_width() > bird.x), pipes[0])
                gap_center = (next_pipe.height + next_pipe.bottom) / 2
                distance_to_center = abs(bird.y - gap_center) / WIN_HEIGHT
                reward = 0.01 * (1 - distance_to_center)

            next_state = get_state(bird, pipes, frames_since_jump)

            memory.push(state, action, reward, next_state, float(done))
            state           = next_state
            episode_reward += reward
            total_steps    += 1

            if total_steps >= WARMUP_STEPS and total_steps % 4 == 0:
                train_step()

            if total_steps % TARGET_UPDATE_FREQ == 0:
                target_net1.load_state_dict(online_net1.state_dict())
                target_net2.load_state_dict(online_net2.state_dict())

            base.move()

        epsilon = max(EPSILON_END, epsilon * EPSILON_DECAY)
        episode_rewards.append(episode_reward)

        if (episode) % 20 == 0:
            mean_r = np.mean(episode_rewards[-20:])
            print(f"Ep {episode:4d} | Score {score:3d} | Reward {episode_reward:7.1f} | Mean-20 {mean_r:7.1f} | Eps {epsilon:.3f}")
            if mean_r > best_mean:
                best_mean = mean_r
                torch.save(online_net1.state_dict(), "best_ddqn_flappy1.pth")
                torch.save(online_net2.state_dict(), "best_ddqn_flappy2.pth")
                print(f"  → Meilleur modèle sauvegardé (mean={mean_r:.1f})")

    pygame.quit()
    return episode_rewards


def play_trained_model(model_path1="best_ddqn_flappy1.pth", model_path2="best_ddqn_flappy2.pth"):
    """Joue à l'infini avec le modèle entraîné jusqu'à ce que l'utilisateur quitte."""
    win = pygame.display.set_mode((WIN_WIDTH, WIN_HEIGHT))
    pygame.display.set_caption("Flappy Bird — Trained Agent")
    clock = pygame.time.Clock()

    online_net1.load_state_dict(torch.load(model_path1, map_location=device))
    online_net2.load_state_dict(torch.load(model_path2, map_location=device))
    online_net1.eval()
    online_net2.eval()

    game = 1
    best_score = 0

    while True:
        frames_since_jump = FRAME_JUMP_COOLDOWN
        bird  = Bird(230, 350)
        base  = Base(720)
        pipes = [Pipe(600)]
        score = 0
        done  = False

        state = get_state(bird, pipes, frames_since_jump)

        while not done:
            clock.tick(60)

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    return
      
            with torch.no_grad():
                s_t    = torch.FloatTensor(state).unsqueeze(0).to(device)
                q1 = online_net1(s_t)
                q2 = online_net2(s_t)
                action = ((q1+q2)/2).argmax().item() 

            if action == 1 and frames_since_jump >= FRAME_JUMP_COOLDOWN:
                bird.jump()
                frames_since_jump = 0
            else:
                frames_since_jump += 1

            bird.move()

            add_pipe, rem = False, []
            for pipe in pipes:
                if pipe.collide(bird):
                    done = True
                if pipe.x + pipe.PIPE_TOP.get_width() < 0:
                    rem.append(pipe)
                if not pipe.passed and pipe.x < bird.x:
                    pipe.passed = True
                    add_pipe    = True
                pipe.move()

            if add_pipe:
                score += 1
                pipes.append(Pipe(600))
            for r in rem:
                pipes.remove(r)

            if bird.y + bird.img.get_height() >= 730 or bird.y < 0:
                done = True

            state = get_state(bird, pipes, frames_since_jump)
            base.move()
            draw_window(win, bird, pipes, base, score, game, 0.0)

        best_score = max(best_score, score)
        print(f"Partie {game} terminée | Score: {score} | Meilleur: {best_score}")
        game += 1


if __name__ == "__main__":

    if len(sys.argv) > 1:

        arg = sys.argv[1]

        if arg == "-train":

            rewards = main()
            window   = 20
            smoothed = np.convolve(rewards, np.ones(window) / window, mode='valid')
            plt.figure(figsize=(10, 5))
            plt.plot(rewards, alpha=0.3, label='Episode reward')
            plt.plot(range(window - 1, len(rewards)), smoothed, linewidth=2, label=f'{window}-ep mean')
            plt.xlabel('Episode')
            plt.ylabel('Total Reward')
            plt.title('DDQN Training — Flappy Bird')
            plt.legend()
            plt.tight_layout()
            plt.savefig('training_curve_flappy.png', dpi=150)
            plt.show()

        elif arg == "-test":

            play_trained_model()

        else:

            print("Argument inconnu !")

    else:

        print("Aucun argument !")
    