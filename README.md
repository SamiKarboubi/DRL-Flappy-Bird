# 🪶 Featherweight

**One bird, three pilots: your thumb, your fist, and a brain of 9,123 numbers.**

![The menu, a spacebar game, and the neural network at 42 pipes](docs/screenshot.png)

Flappy Bird asks a single question, about thirty times a second: *flap, or not?*
Featherweight lets three very different pilots answer it.

| Pilot | How it decides | What usually kills it |
|---|---|---|
| **Spacebar** | Reflexes | Overconfidence around pipe 12 |
| **Hand** | A webcam watches for a closed fist | Waving at someone |
| **Neural network** | Compares two numbers, picks the larger | Very little |

## Take off

```bash
pip install -r requirements.txt
python main.py
```

The menu opens; press `1`, `2` or `3`. You can also skip it:

```bash
python main.py play     # spacebar
python main.py hand     # webcam, add --camera 1 to use another one
python main.py ai       # watch the trained agent
```

Only here for the spacebar? `pip install pygame` is enough. Each mode loads only
the libraries it needs.

## The three pilots

### 1. Spacebar

`Space`, `Up` or a left click flaps, `P` pauses, `Esc` goes back to the menu.
Best scores are kept between sessions, so there is no denying them.

### 2. Hand

Close your fist to flap, open it to fall. Keep it closed and the bird flaps every
250 ms. After a crash, open your hand and close it again to restart.

MediaPipe locates 21 points on your hand, and a fist is simply four fingertips
sitting below their own knuckles. The preview in the corner shows the detected
skeleton, and its frame turns green when a fist is recognized. Tracking runs in its
own thread, so a slow webcam does not slow the bird down. Video is processed on your
machine and never saved.

### 3. Neural network

The agent never sees the screen. Each frame, it gets six numbers:

> its height, its speed, the distance to the next pipe, the two edges of the gap,
> and whether it is allowed to flap yet

and returns two: how promising it is to **glide**, and how promising it is to
**flap**. The panel at the bottom shows both live, and the red and green lines show
the gap it is aiming for.

| Key | Action |
|---|---|
| `Up` / `Down` | Speed, from x1 to x8 |
| `M` | Switch to the next model |
| `V` | Show or hide what the agent looks at |

Its game is harsher than yours: a narrower gap (220 px instead of 270), a deadly
ceiling, and at least 8 frames between two flaps.

## Inside the brain

The agent is a **dueling double DQN**:

- **DQN**: learn the long-term value of each action from replayed memories.
- **Double**: one network picks the next action, a slower copy grades it, which
  keeps the agent from believing its own hype.
- **Dueling**: one branch estimates how good the situation is, the other how much the
  choice matters. Most of the time, between two pipes, it barely does.

Passing a pipe earns +1 and crashing costs 1. A crumb of reward (at most 0.01 per
frame) for staying close to the gap gets it through its clumsy childhood.

Two trained models are included. Each flew 20 games, stopped after 15,000 frames,
which is 197 pipes:

| Model | Architecture | Parameters | Games that reached the limit |
|---|---|---|---|
| `ddqn_v1` | Double DQN | 9,666 | 20 / 20 |
| `dueling_ddqn_v2` (default) | Dueling double DQN | 9,123 | 19 / 20 (the other got 108) |

Learning was not a smooth climb. Here is v2: more than 10,000 episodes of hitting
pipes, and then it clicks.

![Training curve of the dueling double DQN](docs/training_curve.png)

### Raise your own

```bash
python main.py train                          # 20,000 episodes, 64 birds at once
python main.py train --episodes 2000 --birds 32
```

Training uses the GPU if there is one and opens no window. Each run gets its own
folder in `runs/` with the best checkpoint and its curve, so the included models are
never overwritten. `Ctrl+C` stops early and keeps the best checkpoint so far.

The training loop has been revised since the included models were made (parallel
birds, soft target updates), so expect a different curve from the one above.

## Map of the nest

```
main.py                 entry point and command line
featherweight/
  world.py              physics, sprites and rules, shared by all pilots
  play.py               human game loop and spacebar controller
  hand.py               webcam controller
  menu.py  ui.py  scores.py  paths.py
  drl/
    env.py              state, actions and rewards
    networks.py         the two architectures
    train.py            replay buffer, learning step, training loop
    watch.py            live viewer for trained agents
assets/                 sprites and the MediaPipe hand model
models/                 trained agents
```

To add a fourth pilot, write a class with the same methods as `KeyboardController`
in `play.py`. A microphone, maybe?

## Credits

Built with pygame, PyTorch and MediaPipe. The original Flappy Bird is by Dong Nguyen;
this is a non-commercial learning project.
