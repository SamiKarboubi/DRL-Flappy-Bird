import random
import numpy as np
import matplotlib . pyplot as plt
from collections import deque

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F


class QNetwork(nn.Module):

    def __init__(self,state_size, action_size):

        super(QNetwork,self).__init__()

        self.net = nn.Sequential(
            nn.Linear(state_size,128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128,64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Linear(64,action_size)
        )

    def forward(self , x):
        return self.net(x)
    
class DuelingQNetwork(nn.Module):

    def __init__(self,state_size, action_size):

        super(DuelingQNetwork,self).__init__()

        self.net = nn.Sequential(
            nn.Linear(state_size,64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Linear(64,64),
            nn.LayerNorm(64),
            nn.ReLU(),
        )

        self.v = nn.Sequential(
            nn.Linear(64,32),
            nn.ReLU(),
            nn.Linear(32,1)
        )

        self.a = nn.Sequential(
            nn.Linear(64,32),
            nn.ReLU(),
            nn.Linear(32,action_size)
        )

    def forward(self , x):
        x = self.net(x)
        a = self.a(x)
        v = self.v(x)
        return v + (a - a.mean(dim=1, keepdim=True))
    
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class ReplayBuffer:
    def __init__(self, capacity=50000):
        self.buffer = deque(maxlen=capacity)  

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)  
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            torch.FloatTensor(np.array(states)).to(device),
            torch.LongTensor(actions).to(device),
            torch.FloatTensor(rewards).to(device),
            torch.FloatTensor(np.array(next_states)).to(device),
            torch.FloatTensor(dones).to(device),
        )

    def __len__(self):
        return len(self.buffer)
    

