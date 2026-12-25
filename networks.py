import torch
import torch.nn as nn
import torch.nn.functional as F
import config as cfg


class ActorNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, fc1=cfg.A_FC1_DIMS, fc2=cfg.A_FC2_DIMS):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, fc1)
        self.ln1 = nn.LayerNorm(fc1)
        self.fc2 = nn.Linear(fc1, fc2)
        self.ln2 = nn.LayerNorm(fc2)
        self.mu = nn.Linear(fc2, action_dim)


    def forward_with_preact(self, s):
        x = F.relu(self.ln1(self.fc1(s)))
        x = F.relu(self.ln2(self.fc2(x)))
        pre = self.mu(x)
        return torch.tanh(pre), pre

    def forward(self, s):
        act, _ = self.forward_with_preact(s)
        return act


class CriticNetwork(nn.Module):
    def __init__(self, state_dim, action_dim,
                 fc1=cfg.C_FC1_DIMS, fc2=cfg.C_FC2_DIMS, fc3=cfg.C_FC3_DIMS):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, fc1)
        self.ln1 = nn.LayerNorm(fc1)
        self.fc2 = nn.Linear(fc1, fc2)
        self.ln2 = nn.LayerNorm(fc2)
        self.act_fc = nn.Linear(action_dim, fc2)
        self.fc3 = nn.Linear(fc2, fc3)
        self.ln3 = nn.LayerNorm(fc3)
        self.q = nn.Linear(fc3, 1)


    def forward(self, s, a):
        sv = self.ln2(self.fc2(F.relu(self.ln1(self.fc1(s)))))
        av = self.act_fc(a)
        x = F.relu(self.ln3(self.fc3(F.relu(sv + av))))
        return self.q(x)