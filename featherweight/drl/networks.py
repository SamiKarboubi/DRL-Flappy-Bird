"""Q-networks and checkpoint loading."""

import torch
import torch.nn as nn


class QNetwork(nn.Module):
    """Plain Q-network: state in, one value per action out."""

    def __init__(self, state_size, action_size):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_size, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Linear(64, action_size),
        )

    def forward(self, x):
        return self.net(x)


class DuelingQNetwork(nn.Module):
    """Dueling network: separates "how good is this state" from "which action is better"."""

    def __init__(self, state_size, action_size):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_size, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
        )
        self.v = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
        self.a = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, action_size))

    def forward(self, x):
        x = self.net(x)
        a = self.a(x)
        # Centering the advantages makes the V/A split unique.
        return self.v(x) + a - a.mean(dim=1, keepdim=True)


def load_network(path, device="cpu"):
    """Load a checkpoint, picking the architecture from its weight names."""
    weights = torch.load(path, map_location=device, weights_only=True)
    dueling = any(name.startswith("a.") for name in weights)
    state_size = weights["net.0.weight"].shape[1]
    action_size = weights["a.2.weight" if dueling else "net.6.weight"].shape[0]

    network = (DuelingQNetwork if dueling else QNetwork)(state_size, action_size)
    network.load_state_dict(weights)
    return network.to(device).eval()
