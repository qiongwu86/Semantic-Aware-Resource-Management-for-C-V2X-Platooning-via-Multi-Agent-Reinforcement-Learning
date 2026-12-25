import os
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
import config as cfg
from networks import ActorNetwork, CriticNetwork


class SMARLController:
    def __init__(self, n_agents, state_dim, action_dim, device,
                 lr_actor=cfg.LR_ACTOR, lr_critic=cfg.LR_CRITIC,
                 gamma=cfg.GAMMA, tau=cfg.TAU, policy_delay=cfg.POLICY_DELAY):
        self.n_agents = n_agents
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = device
        self.base_lr_actor = lr_actor
        self.base_lr_critic = lr_critic
        self.gamma = gamma
        self.tau = tau
        self.policy_delay = policy_delay
        self.step_cnt = 0

        self.actors = [ActorNetwork(state_dim, action_dim).to(device) for _ in range(n_agents)]
        self.target_actors = [ActorNetwork(state_dim, action_dim).to(device) for _ in range(n_agents)]
        self.local_critics = [CriticNetwork(state_dim, action_dim).to(device) for _ in range(n_agents)]
        self.target_local_critics = [CriticNetwork(state_dim, action_dim).to(device) for _ in range(n_agents)]

        self.actor_opts = [optim.Adam(a.parameters(), lr=lr_actor) for a in self.actors]
        self.local_critic_opts = [optim.Adam(c.parameters(), lr=lr_critic) for c in self.local_critics]

        global_s_dim = state_dim * n_agents
        global_a_dim = action_dim * n_agents
        self.gc1 = CriticNetwork(global_s_dim, global_a_dim).to(device)
        self.gc2 = CriticNetwork(global_s_dim, global_a_dim).to(device)
        self.t_gc1 = CriticNetwork(global_s_dim, global_a_dim).to(device)
        self.t_gc2 = CriticNetwork(global_s_dim, global_a_dim).to(device)
        self.gc_opt = optim.Adam(list(self.gc1.parameters()) + list(self.gc2.parameters()), lr=lr_critic)

        self._hard_update()

    def _hard_update(self):
        for i in range(self.n_agents):
            self.target_actors[i].load_state_dict(self.actors[i].state_dict())
            self.target_local_critics[i].load_state_dict(self.local_critics[i].state_dict())
        self.t_gc1.load_state_dict(self.gc1.state_dict())
        self.t_gc2.load_state_dict(self.gc2.state_dict())

    def _soft_update(self):
        with torch.no_grad():
            for i in range(self.n_agents):
                for p, tp in zip(self.actors[i].parameters(), self.target_actors[i].parameters()):
                    tp.data.mul_(1.0 - self.tau).add_(p.data, alpha=self.tau)
                for p, tp in zip(self.local_critics[i].parameters(), self.target_local_critics[i].parameters()):
                    tp.data.mul_(1.0 - self.tau).add_(p.data, alpha=self.tau)
            for p, tp in zip(self.gc1.parameters(), self.t_gc1.parameters()):
                tp.data.mul_(1.0 - self.tau).add_(p.data, alpha=self.tau)
            for p, tp in zip(self.gc2.parameters(), self.t_gc2.parameters()):
                tp.data.mul_(1.0 - self.tau).add_(p.data, alpha=self.tau)

    def set_lr_scale(self, scale):
        for opt in self.actor_opts:
            for pg in opt.param_groups:
                pg['lr'] = self.base_lr_actor * scale
        for opt in self.local_critic_opts:
            for pg in opt.param_groups:
                pg['lr'] = self.base_lr_critic * scale
        for pg in self.gc_opt.param_groups:
            pg['lr'] = self.base_lr_critic * scale

    @torch.no_grad()
    def select_actions(self, states_list, noise_std=0.0):
        actions = []
        for i in range(self.n_agents):
            st = torch.from_numpy(np.asarray(states_list[i], dtype=np.float32)).unsqueeze(0).to(self.device)
            a = self.actors[i](st).squeeze(0).cpu().numpy()
            if noise_std > 0.0:
                a = a + np.random.normal(0.0, noise_std, size=a.shape).astype(np.float32)
            actions.append(np.clip(a, -0.999, 0.999))
        return np.asarray(actions, dtype=np.float32)

    def update(self, buffer, batch_size=cfg.BATCH_SIZE):
        s, a, rg, rl, s_next, done = buffer.sample(batch_size)
        rg_s = rg * 0.1
        rl_s = rl * 0.1
        not_done = 1.0 - done

        B = s.shape[0]
        s_flat = s.reshape(B, -1)
        a_flat = a.reshape(B, -1)
        s_next_flat = s_next.reshape(B, -1)

        with torch.no_grad():
            next_acts = []
            for i in range(self.n_agents):
                na = self.target_actors[i](s_next[:, i, :])
                noise = torch.clamp(torch.randn_like(na) * 0.03, -0.06, 0.06)
                next_acts.append(torch.clamp(na + noise, -0.999, 0.999))
            next_a_flat = torch.cat(next_acts, dim=-1)
            q1_t = self.t_gc1(s_next_flat, next_a_flat)
            q2_t = self.t_gc2(s_next_flat, next_a_flat)
            y_g = rg_s + self.gamma * not_done * torch.min(q1_t, q2_t)

        q1 = self.gc1(s_flat, a_flat)
        q2 = self.gc2(s_flat, a_flat)
        gc_loss = F.mse_loss(q1, y_g) + F.mse_loss(q2, y_g)
        self.gc_opt.zero_grad()
        gc_loss.backward()
        torch.nn.utils.clip_grad_norm_(list(self.gc1.parameters()) + list(self.gc2.parameters()), 10.0)
        self.gc_opt.step()

        self.step_cnt += 1
        if self.step_cnt % self.policy_delay != 0:
            return

        for i in range(self.n_agents):
            with torch.no_grad():
                na_i = self.target_actors[i](s_next[:, i, :])
                noise_i = torch.clamp(torch.randn_like(na_i) * 0.03, -0.06, 0.06)
                na_i = torch.clamp(na_i + noise_i, -0.999, 0.999)
                y_l = rl_s[:, i:i + 1] + self.gamma * not_done * self.target_local_critics[i](s_next[:, i, :], na_i)
            ql = self.local_critics[i](s[:, i, :], a[:, i, :])
            lc_loss = F.mse_loss(ql, y_l)
            self.local_critic_opts[i].zero_grad()
            lc_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.local_critics[i].parameters(), 10.0)
            self.local_critic_opts[i].step()

        cur_acts, pre_acts = [], []
        for i in range(self.n_agents):
            ci, pi = self.actors[i].forward_with_preact(s[:, i, :])
            cur_acts.append(ci)
            pre_acts.append(pi)
        base_acts = [c.detach() for c in cur_acts]

        for p in self.gc1.parameters():
            p.requires_grad_(False)

        w_local = 1.0 / self.n_agents
        for i in range(self.n_agents):
            for p in self.local_critics[i].parameters():
                p.requires_grad_(False)

            joint_a = torch.cat([cur_acts[i] if j == i else base_acts[j] for j in range(self.n_agents)], dim=-1)
            loss_g = -self.gc1(s_flat, joint_a).mean()
            loss_l = -self.local_critics[i](s[:, i, :], cur_acts[i]).mean()
            sat_pen = 1e-2 * torch.sum(F.relu(torch.abs(pre_acts[i]) - 2.0) ** 2, dim=-1).mean()
            actor_loss = loss_g + w_local * loss_l + sat_pen

            self.actor_opts[i].zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actors[i].parameters(), 10.0)
            self.actor_opts[i].step()

            for p in self.local_critics[i].parameters():
                p.requires_grad_(True)

        for p in self.gc1.parameters():
            p.requires_grad_(True)

        self._soft_update()

    def save(self, folder):
        os.makedirs(folder, exist_ok=True)
        for i in range(self.n_agents):
            torch.save(self.actors[i].state_dict(), os.path.join(folder, f'actor_{i}.pt'))
            torch.save(self.local_critics[i].state_dict(), os.path.join(folder, f'local_critic_{i}.pt'))
        torch.save(self.gc1.state_dict(), os.path.join(folder, 'gc1.pt'))
        torch.save(self.gc2.state_dict(), os.path.join(folder, 'gc2.pt'))

    def load(self, folder):
        for i in range(self.n_agents):
            self.actors[i].load_state_dict(
                torch.load(os.path.join(folder, f'actor_{i}.pt'), map_location=self.device)
            )
            self.target_actors[i].load_state_dict(self.actors[i].state_dict())