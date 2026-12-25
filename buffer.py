import numpy as np
import torch


class MARLReplayBuffer:
    def __init__(self, max_size, state_dim, action_dim, n_agents, device):
        self.max_size = max_size
        self.ptr = 0
        self.size = 0
        self.device = device
        self.s = np.zeros((max_size, n_agents, state_dim), dtype=np.float32)
        self.a = np.zeros((max_size, n_agents, action_dim), dtype=np.float32)
        self.rg = np.zeros((max_size, 1), dtype=np.float32)
        self.rl = np.zeros((max_size, n_agents), dtype=np.float32)
        self.s_next = np.zeros((max_size, n_agents, state_dim), dtype=np.float32)
        self.done = np.zeros((max_size, 1), dtype=np.float32)

    def add(self, s, a, rg, rl, s_next, done=False):
        self.s[self.ptr] = s
        self.a[self.ptr] = a
        self.rg[self.ptr, 0] = rg
        self.rl[self.ptr] = rl
        self.s_next[self.ptr] = s_next
        self.done[self.ptr, 0] = float(done)
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample(self, batch_size):
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.from_numpy(self.s[idx]).to(self.device),
            torch.from_numpy(self.a[idx]).to(self.device),
            torch.from_numpy(self.rg[idx]).to(self.device),
            torch.from_numpy(self.rl[idx]).to(self.device),
            torch.from_numpy(self.s_next[idx]).to(self.device),
            torch.from_numpy(self.done[idx]).to(self.device),
        )


class SingleAgentReplayBuffer:
    def __init__(self, max_size, state_dim, action_dim, device):
        self.max_size = max_size
        self.ptr = 0
        self.size = 0
        self.device = device
        self.s = np.zeros((max_size, state_dim), dtype=np.float32)
        self.a = np.zeros((max_size, action_dim), dtype=np.float32)
        self.r = np.zeros((max_size, 1), dtype=np.float32)
        self.s_next = np.zeros((max_size, state_dim), dtype=np.float32)
        self.done = np.zeros((max_size, 1), dtype=np.float32)

    def add(self, s, a, r, s_next, done=False):
        self.s[self.ptr] = s
        self.a[self.ptr] = a
        self.r[self.ptr, 0] = r
        self.s_next[self.ptr] = s_next
        self.done[self.ptr, 0] = float(done)
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample(self, batch_size):
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.from_numpy(self.s[idx]).to(self.device),
            torch.from_numpy(self.a[idx]).to(self.device),
            torch.from_numpy(self.r[idx]).to(self.device),
            torch.from_numpy(self.s_next[idx]).to(self.device),
            torch.from_numpy(self.done[idx]).to(self.device),
        )