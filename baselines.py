import os
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
import config as cfg
from networks import ActorNetwork, CriticNetwork


class SingleAgentController:

    def __init__(self, algo, n_agents, per_agent_state_dim, per_agent_action_dim, device,
                 lr_actor=cfg.LR_ACTOR, lr_critic=cfg.LR_CRITIC,
                 gamma=cfg.GAMMA, tau=cfg.TAU, policy_delay=cfg.POLICY_DELAY):
        assert algo in ('td3', 'ddpg')
        self.algo = algo
        self.n_agents = n_agents
        self.per_s_dim = per_agent_state_dim
        self.per_a_dim = per_agent_action_dim
        self.total_s_dim = per_agent_state_dim * n_agents
        self.total_a_dim = per_agent_action_dim * n_agents
        self.device = device
        self.gamma = gamma
        self.tau = tau
        self.policy_delay = policy_delay if algo == 'td3' else 1
        self.step_cnt = 0

        self.base_lr_actor = lr_actor
        self.base_lr_critic = lr_critic

        self.actor = ActorNetwork(self.total_s_dim, self.total_a_dim).to(device)
        self.t_actor = ActorNetwork(self.total_s_dim, self.total_a_dim).to(device)
        self.actor_opt = optim.Adam(self.actor.parameters(), lr=lr_actor)

        self.c1 = CriticNetwork(self.total_s_dim, self.total_a_dim).to(device)
        self.t_c1 = CriticNetwork(self.total_s_dim, self.total_a_dim).to(device)
        if algo == 'td3':
            self.c2 = CriticNetwork(self.total_s_dim, self.total_a_dim).to(device)
            self.t_c2 = CriticNetwork(self.total_s_dim, self.total_a_dim).to(device)
            self.c_opt = optim.Adam(list(self.c1.parameters()) + list(self.c2.parameters()), lr=lr_critic)
        else:
            self.c2 = None
            self.t_c2 = None
            self.c_opt = optim.Adam(self.c1.parameters(), lr=lr_critic)

        self._hard_update()

    def _hard_update(self):
        self.t_actor.load_state_dict(self.actor.state_dict())
        self.t_c1.load_state_dict(self.c1.state_dict())
        if self.algo == 'td3':
            self.t_c2.load_state_dict(self.c2.state_dict())

    def _soft_update(self):
        with torch.no_grad():
            for p, tp in zip(self.actor.parameters(), self.t_actor.parameters()):
                tp.data.mul_(1.0 - self.tau).add_(p.data, alpha=self.tau)
            for p, tp in zip(self.c1.parameters(), self.t_c1.parameters()):
                tp.data.mul_(1.0 - self.tau).add_(p.data, alpha=self.tau)
            if self.algo == 'td3':
                for p, tp in zip(self.c2.parameters(), self.t_c2.parameters()):
                    tp.data.mul_(1.0 - self.tau).add_(p.data, alpha=self.tau)

    @torch.no_grad()
    def select_actions(self, states_list, noise_std=0.0):
        s_flat = np.concatenate(states_list, axis=0).astype(np.float32)
        s_t = torch.from_numpy(s_flat).unsqueeze(0).to(self.device)
        a = self.actor(s_t).squeeze(0).cpu().numpy()
        if noise_std > 0.0:
            a = a + np.random.normal(0.0, noise_std, size=self.total_a_dim).astype(np.float32)
        a = np.clip(a, -0.999, 0.999)
        return a.reshape(self.n_agents, self.per_a_dim)

    def update(self, buffer, batch_size=cfg.BATCH_SIZE):
        s, a, r, s_next, done = buffer.sample(batch_size)
        r_s = r * 0.1
        not_done = 1.0 - done
        with torch.no_grad():
            na = self.t_actor(s_next)
            if self.algo == 'td3':
                noise = torch.clamp(torch.randn_like(na) * 0.03, -0.06, 0.06)
                na = torch.clamp(na + noise, -0.999, 0.999)
                q_next = torch.min(self.t_c1(s_next, na), self.t_c2(s_next, na))
            else:
                q_next = self.t_c1(s_next, na)
            y = r_s + self.gamma * not_done * q_next

        if self.algo == 'td3':
            c_loss = F.mse_loss(self.c1(s, a), y) + F.mse_loss(self.c2(s, a), y)
            params = list(self.c1.parameters()) + list(self.c2.parameters())
        else:
            c_loss = F.mse_loss(self.c1(s, a), y)
            params = list(self.c1.parameters())

        self.c_opt.zero_grad()
        c_loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 10.0)
        self.c_opt.step()

        self.step_cnt += 1
        if self.step_cnt % self.policy_delay != 0:
            return

        cur_a, pre_a = self.actor.forward_with_preact(s)
        sat_pen = 1e-2 * torch.sum(F.relu(torch.abs(pre_a) - 2.0) ** 2, dim=-1).mean()
        a_loss = -self.c1(s, cur_a).mean() + sat_pen
        self.actor_opt.zero_grad()
        a_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
        self.actor_opt.step()
        self._soft_update()

    def save(self, folder):
        os.makedirs(folder, exist_ok=True)
        torch.save(self.actor.state_dict(), os.path.join(folder, f'{self.algo}_actor.pt'))
        torch.save(self.c1.state_dict(), os.path.join(folder, f'{self.algo}_c1.pt'))

    def load(self, folder):
        self.actor.load_state_dict(torch.load(os.path.join(folder, f'{self.algo}_actor.pt'), map_location=self.device))
        self.t_actor.load_state_dict(self.actor.state_dict())

    def set_lr_scale(self, scale):
        for pg in self.actor_opt.param_groups:
            pg['lr'] = self.base_lr_actor * scale
        for pg in self.c_opt.param_groups:
            pg['lr'] = self.base_lr_critic * scale


def static_heuristic_action(env, fixed_u=8, switch_to_v2i=False, power_dbm=cfg.MAX_POWER_DBM):
    """
    非学习静态基线
    """
    n_p = env.n_platoon
    n_pm = env.size_platoon - 1
    u_idx = int(np.clip(fixed_u - 1, 0, 19))
    rb_sel = np.arange(n_p) % env.n_rb
    if switch_to_v2i:
        mode_sel = (env.v2v_demand_semantic > 0).astype(int)
    else:
        mode_sel = np.ones(n_p, dtype=int)
    power = np.full(n_p, float(power_dbm))
    v2i_len_norm = np.full(n_p, np.clip(u_idx / 20.0, 0.0, 0.999))
    v2v_len_idx = np.full((n_p, n_pm), u_idx, dtype=int)
    return rb_sel, mode_sel, power, v2i_len_norm, v2v_len_idx

