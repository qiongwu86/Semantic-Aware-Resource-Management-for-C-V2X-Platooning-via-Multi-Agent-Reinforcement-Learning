import argparse
import math
import os
import random
import time
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

import config as cfg
from env import PlatoonSemanticEnv, decode_marl_actions
from buffer import MARLReplayBuffer
from networks import ActorNetwork, CriticNetwork
from smarl import SMARLController

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ITD3Controller:
    """
    Independent TD3
    """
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
        self.lc1 = [CriticNetwork(state_dim, action_dim).to(device) for _ in range(n_agents)]
        self.lc2 = [CriticNetwork(state_dim, action_dim).to(device) for _ in range(n_agents)]
        self.t_lc1 = [CriticNetwork(state_dim, action_dim).to(device) for _ in range(n_agents)]
        self.t_lc2 = [CriticNetwork(state_dim, action_dim).to(device) for _ in range(n_agents)]

        self.actor_opts = [optim.Adam(a.parameters(), lr=lr_actor) for a in self.actors]
        self.critic_opts = [
            optim.Adam(list(self.lc1[i].parameters()) + list(self.lc2[i].parameters()), lr=lr_critic)
            for i in range(n_agents)
        ]
        self._hard_update()

    def _hard_update(self):
        for i in range(self.n_agents):
            self.target_actors[i].load_state_dict(self.actors[i].state_dict())
            self.t_lc1[i].load_state_dict(self.lc1[i].state_dict())
            self.t_lc2[i].load_state_dict(self.lc2[i].state_dict())

    def _soft_update(self):
        with torch.no_grad():
            for i in range(self.n_agents):
                for p, tp in zip(self.actors[i].parameters(), self.target_actors[i].parameters()):
                    tp.data.mul_(1.0 - self.tau).add_(p.data, alpha=self.tau)
                for p, tp in zip(self.lc1[i].parameters(), self.t_lc1[i].parameters()):
                    tp.data.mul_(1.0 - self.tau).add_(p.data, alpha=self.tau)
                for p, tp in zip(self.lc2[i].parameters(), self.t_lc2[i].parameters()):
                    tp.data.mul_(1.0 - self.tau).add_(p.data, alpha=self.tau)

    def set_lr_scale(self, scale):
        for opt in self.actor_opts:
            for pg in opt.param_groups:
                pg['lr'] = self.base_lr_actor * scale
        for opt in self.critic_opts:
            for pg in opt.param_groups:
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
        s, a, _, rl, s_next, done = buffer.sample(batch_size)
        rl_s = rl * 0.1
        not_done = 1.0 - done

        for i in range(self.n_agents):
            with torch.no_grad():
                na_i = self.target_actors[i](s_next[:, i, :])
                noise = torch.clamp(torch.randn_like(na_i) * 0.03, -0.06, 0.06)
                na_i = torch.clamp(na_i + noise, -0.999, 0.999)
                q1_t = self.t_lc1[i](s_next[:, i, :], na_i)
                q2_t = self.t_lc2[i](s_next[:, i, :], na_i)
                y_l = rl_s[:, i:i + 1] + self.gamma * not_done * torch.min(q1_t, q2_t)

            q1 = self.lc1[i](s[:, i, :], a[:, i, :])
            q2 = self.lc2[i](s[:, i, :], a[:, i, :])
            c_loss = F.mse_loss(q1, y_l) + F.mse_loss(q2, y_l)
            self.critic_opts[i].zero_grad()
            c_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(self.lc1[i].parameters()) + list(self.lc2[i].parameters()), 10.0
            )
            self.critic_opts[i].step()

        self.step_cnt += 1
        if self.step_cnt % self.policy_delay != 0:
            return

        for i in range(self.n_agents):
            for p in self.lc1[i].parameters():
                p.requires_grad_(False)
            cur_a, pre_a = self.actors[i].forward_with_preact(s[:, i, :])
            sat_pen = 1e-2 * torch.sum(F.relu(torch.abs(pre_a) - 2.0) ** 2, dim=-1).mean()
            a_loss = -self.lc1[i](s[:, i, :], cur_a).mean() + sat_pen
            self.actor_opts[i].zero_grad()
            a_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actors[i].parameters(), 10.0)
            self.actor_opts[i].step()
            for p in self.lc1[i].parameters():
                p.requires_grad_(True)

        self._soft_update()

    def save(self, folder):
        os.makedirs(folder, exist_ok=True)
        for i in range(self.n_agents):
            torch.save(self.actors[i].state_dict(), os.path.join(folder, f'actor_{i}.pt'))
            torch.save(self.lc1[i].state_dict(), os.path.join(folder, f'lc1_{i}.pt'))
            torch.save(self.lc2[i].state_dict(), os.path.join(folder, f'lc2_{i}.pt'))

    def load(self, folder):
        for i in range(self.n_agents):
            self.actors[i].load_state_dict(
                torch.load(os.path.join(folder, f'actor_{i}.pt'), map_location=self.device)
            )
            self.target_actors[i].load_state_dict(self.actors[i].state_dict())


def eval_zero_noise(ctrl, n_veh, n_rb, bs_suts, alpha_p, n_ep=50, seed=2026):
    py_state = random.getstate()
    np_state = np.random.get_state()

    random.seed(seed)
    np.random.seed(seed)
    v2v_bytes = bs_suts * cfg.DEFAULT_TRANSFORM_KAPPA / 8.0
    env = PlatoonSemanticEnv(
        n_veh=n_veh, size_platoon=cfg.SIZE_PLATOON, n_rb=n_rb, gap=20.0,
        v2v_bytes=v2v_bytes, transform_kappa=cfg.DEFAULT_TRANSFORM_KAPPA,
        use_semantic=True, enforce_gth=True, alpha_p=alpha_p
    )
    rew_l, qoe_l, srs_end_l, pmw_l, umax_l, maxrb_l = [], [], [], [], [], []
    early_v2i, active_v2v = 0, 0

    for _ in range(n_ep):
        states = env.reset_episode(new_topology=True, gap=20.0)
        st_r, st_q, st_s, st_p = [], [], [], []
        for _ in range(env.n_steps):
            has_v2v = env.v2v_demand_semantic > 0.0
            raw_act = ctrl.select_actions(states, noise_std=0.0)
            rb_sel, mode_sel, power_dbm, v2i_len_norm, v2v_len_idx = decode_marl_actions(
                raw_act, env.n_rb, env.size_platoon
            )
            active_v2v += int(np.sum(has_v2v))
            early_v2i += int(np.sum((mode_sel == 0) & has_v2v))
            if np.any(has_v2v & (mode_sel == 1)):
                umax_l.append(float(np.mean(np.max(v2v_len_idx[has_v2v & (mode_sel == 1)] + 1, axis=1))))
            maxrb_l.append(float(np.max(np.bincount(rb_sel, minlength=env.n_rb))))

            states, _, g_rew, info = env.step(rb_sel, mode_sel, power_dbm, v2i_len_norm, v2v_len_idx)
            st_r.append(g_rew)
            st_q.append(info['QoE'])
            st_s.append(info['SRS'])
            st_p.append(info['P_mW'])

        rew_l.append(np.mean(st_r))
        qoe_l.append(np.mean(st_q))
        srs_end_l.append(st_s[-1])
        pmw_l.append(np.mean(st_p))

    random.setstate(py_state)
    np.random.set_state(np_state)

    return {
        'Rew': float(np.mean(rew_l)),
        'QoE': float(np.mean(qoe_l)),
        'SRS_end': float(np.mean(srs_end_l)),
        'P_mW': float(np.mean(pmw_l)),
        'EarlyV2I': (early_v2i / max(active_v2v, 1)) * 100.0,
        'u_max': float(np.mean(umax_l)) if umax_l else 0.0,
        'maxRB': float(np.mean(maxrb_l)),
    }


def run_extra_task(task_name, algo, n_veh, n_rb, bs_suts, alpha_p, fixed_gap=None,
                   n_episodes=cfg.DEFAULT_EPISODES, seed=42, out_root='results'):
    task_dir = os.path.join(out_root, task_name)
    hist_path = os.path.join(task_dir, 'train_history.npz')
    weight_dir = os.path.join(task_dir, 'weights')

    if os.path.exists(hist_path):
        print(f"[Skip completed task] {task_name}", flush=True)
        return

    os.makedirs(weight_dir, exist_ok=True)
    set_seed(seed)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    v2v_bytes = bs_suts * cfg.DEFAULT_TRANSFORM_KAPPA / 8.0
    env = PlatoonSemanticEnv(
        n_veh=n_veh, size_platoon=cfg.SIZE_PLATOON, n_rb=n_rb,
        v2v_bytes=v2v_bytes, transform_kappa=cfg.DEFAULT_TRANSFORM_KAPPA,
        use_semantic=True, enforce_gth=True, alpha_p=alpha_p
    )
    state_dim = len(env.get_state(0))
    action_dim = 4 + (env.size_platoon - 1)

    if algo == 'itd3':
        ctrl = ITD3Controller(env.n_platoon, state_dim, action_dim, device)
    else:
        ctrl = SMARLController(env.n_platoon, state_dim, action_dim, device)
    buf = MARLReplayBuffer(cfg.BUFFER_SIZE, state_dim, action_dim, env.n_platoon, device)

    hist_reward = np.zeros(n_episodes, dtype=np.float32)
    hist_qoe = np.zeros(n_episodes, dtype=np.float32)
    hist_srs_avg = np.zeros(n_episodes, dtype=np.float32)
    hist_srs_end = np.zeros(n_episodes, dtype=np.float32)
    hist_v2i = np.zeros(n_episodes, dtype=np.float32)
    hist_pmw = np.zeros(n_episodes, dtype=np.float32)

    warmup_episodes = 20
    noise_std = 0.20
    eps_dim = 0.12
    best_val_rew = -1e18
    best_ep = 0
    t0 = time.time()
    gap_desc = f"{fixed_gap:.0f}m" if fixed_gap is not None else f"{cfg.GAP_RANGE[0]:.0f}-{cfg.GAP_RANGE[1]:.0f}m"

    print("\n" + "=" * 116, flush=True)
    print(f">>> Starting extra task: {task_name} | algo={algo} | N={env.n_platoon}, K={n_rb}, B_s={bs_suts:.0f}, "
          f"gap={gap_desc} | alpha_p={alpha_p} | lr=({cfg.LR_ACTOR},{cfg.LR_CRITIC}) buf={cfg.BUFFER_SIZE}", flush=True)
    print("=" * 116, flush=True)

    for ep in range(n_episodes):
        if ep >= warmup_episodes:
            progress = (ep - warmup_episodes) / max(1, n_episodes - warmup_episodes)
            lr_scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))
            ctrl.set_lr_scale(lr_scale)

        ep_gap = float(fixed_gap) if fixed_gap is not None else float(
            np.random.uniform(cfg.GAP_RANGE[0], cfg.GAP_RANGE[1])
        )
        states = env.reset_episode(new_topology=True, gap=ep_gap)

        ep_rew, ep_qoe, ep_srs, ep_v2i, ep_pmw = [], [], [], [], []
        for t in range(env.n_steps):
            if ep < warmup_episodes:
                raw_act = np.random.uniform(-0.999, 0.999, size=(env.n_platoon, action_dim)).astype(np.float32)
            else:
                raw_act = ctrl.select_actions(states, noise_std=noise_std)
                rand_mask = np.random.rand(*raw_act.shape) < eps_dim
                if np.any(rand_mask):
                    raw_act[rand_mask] = np.random.uniform(
                        -0.999, 0.999, size=int(np.sum(rand_mask))
                    ).astype(np.float32)

            rb_sel, mode_sel, power_dbm, v2i_len_norm, v2v_len_idx = decode_marl_actions(
                raw_act, env.n_rb, env.size_platoon
            )
            next_states, l_rew, g_rew, info = env.step(rb_sel, mode_sel, power_dbm, v2i_len_norm, v2v_len_idx)
            done = (t == env.n_steps - 1)
            buf.add(np.asarray(states), raw_act, g_rew, l_rew, np.asarray(next_states), done)

            if ep >= warmup_episodes and buf.size >= 1024:
                ctrl.update(buf, batch_size=cfg.BATCH_SIZE)

            states = next_states
            ep_rew.append(g_rew)
            ep_qoe.append(info['QoE'])
            ep_srs.append(info['SRS'])
            ep_v2i.append(float(np.mean(mode_sel == 0)))
            ep_pmw.append(info['P_mW'])

        if ep >= warmup_episodes:
            noise_std = max(0.05, noise_std * 0.9985)
            eps_dim = max(0.01, eps_dim * 0.9975)

        hist_reward[ep] = float(np.mean(ep_rew))
        hist_qoe[ep] = float(np.mean(ep_qoe))
        hist_srs_avg[ep] = float(np.mean(ep_srs))
        hist_srs_end[ep] = float(ep_srs[-1])
        hist_v2i[ep] = float(np.mean(ep_v2i))
        hist_pmw[ep] = float(np.mean(ep_pmw))

        do_eval = ((ep + 1) in (20, 50) or (ep + 1) % 100 == 0 or
                   ((ep + 1) >= 500 and (ep + 1) % 50 == 0))
        if do_eval:
            v = eval_zero_noise(ctrl, n_veh, n_rb, bs_suts, alpha_p, n_ep=50, seed=2026)
            tag = ""
            if ep >= warmup_episodes and v['Rew'] > best_val_rew:
                best_val_rew = v['Rew']
                best_ep = ep + 1
                ctrl.save(weight_dir)
                tag = " *BEST*"
            print(f"  [{task_name}] Ep {ep + 1:4d}/{n_episodes} | ValRew={v['Rew']:6.2f} | "
                  f"QoE={v['QoE']:5.3f} | SRS_end={v['SRS_end']:6.4f} | P={v['P_mW']:6.1f}mW | "
                  f"EarlyV2I={v['EarlyV2I']:4.1f}% | u_max={v['u_max']:4.2f} | maxRB={v['maxRB']:4.2f} | "
                  f"耗时={time.time() - t0:6.1f}s{tag}", flush=True)

    if best_ep == 0:
        ctrl.save(weight_dir)
    np.savez(
        hist_path,
        rewards=hist_reward, qoe=hist_qoe, srs_avg=hist_srs_avg, srs_end=hist_srs_end,
        v2i_ratio=hist_v2i, power_mw=hist_pmw, best_ep=best_ep, best_val_rew=best_val_rew,
    )
    print(f">>> Finished task {task_name}，total time {time.time() - t0:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['itd3', 'pareto_n4', 'pareto_n6', 'all'], default='all')
    parser.add_argument('--out_root', type=str, default='results')
    args = parser.parse_args()

    if torch.cuda.is_available():
        print(f"Detected GPU: {torch.cuda.get_device_name(0)} (CUDA {torch.version.cuda})", flush=True)

    groups = {
        'itd3': [
            ('itd3_N6_K2_B6000',       'itd3',  30, 2, 6000.0,  5.0, 20.0),
        ],
        'pareto_n4': [
            ('smarl_N4_K4_B1600_ap0',  'smarl', 20, 4, 1600.0,  0.0, None),
            ('smarl_N4_K4_B1600_ap1',  'smarl', 20, 4, 1600.0,  1.0, None),
            ('smarl_N4_K4_B1600_ap10', 'smarl', 20, 4, 1600.0, 10.0, None),
        ],
        'pareto_n6': [
            ('smarl_N6_K2_B6000_ap0',  'smarl', 30, 2, 6000.0,  0.0, 20.0),
            ('smarl_N6_K2_B6000_ap10', 'smarl', 30, 2, 6000.0, 10.0, 20.0),
        ],
    }

    tasks = groups['itd3'] + groups['pareto_n4'] + groups['pareto_n6'] if args.mode == 'all' else groups[args.mode]
    t_all = time.time()
    for t in tasks:
        run_extra_task(*t, out_root=args.out_root)
    print(f"\n====== Extra experiments [{args.mode}] completed！total time {(time.time() - t_all) / 60.0:.1f} min ======", flush=True)


if __name__ == '__main__':
    main()