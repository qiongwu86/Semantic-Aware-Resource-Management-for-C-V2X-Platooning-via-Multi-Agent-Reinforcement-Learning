import argparse
import math
import os
import random
import time
import numpy as np
import torch

import config as cfg
from env import PlatoonSemanticEnv, decode_marl_actions
from buffer import MARLReplayBuffer, SingleAgentReplayBuffer
from smarl import SMARLController
from baselines import SingleAgentController

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def eval_zero_noise(ctrl, n_veh, n_rb, bs_suts, use_semantic,
                    override_power=None, override_mode=None, n_ep=50, seed=2026):
    py_state = random.getstate()
    np_state = np.random.get_state()

    random.seed(seed)
    np.random.seed(seed)
    v2v_bytes = bs_suts * cfg.DEFAULT_TRANSFORM_KAPPA / 8.0
    env = PlatoonSemanticEnv(
        n_veh=n_veh, size_platoon=cfg.SIZE_PLATOON, n_rb=n_rb, gap=20.0,
        v2v_bytes=v2v_bytes, transform_kappa=cfg.DEFAULT_TRANSFORM_KAPPA,
        use_semantic=use_semantic, enforce_gth=True, alpha_p=cfg.ALPHA_P
    )
    n_p = env.n_platoon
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
            if override_power is not None:
                power_dbm = np.full(n_p, float(override_power))
            if override_mode is not None:
                mode_sel = np.full(n_p, int(override_mode), dtype=int)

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


def run_task(task_name, algo, n_veh, n_rb, bs_suts, use_semantic=True,
             override_power=None, override_mode=None, fixed_gap=None,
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
        use_semantic=use_semantic, enforce_gth=True, alpha_p=cfg.ALPHA_P
    )
    state_dim = len(env.get_state(0))
    action_dim = 4 + (env.size_platoon - 1)

    if algo == 'smarl':
        ctrl = SMARLController(env.n_platoon, state_dim, action_dim, device)
        buf = MARLReplayBuffer(cfg.BUFFER_SIZE, state_dim, action_dim, env.n_platoon, device)
    else:
        ctrl = SingleAgentController(algo, env.n_platoon, state_dim, action_dim, device)
        buf = SingleAgentReplayBuffer(cfg.BUFFER_SIZE, state_dim * env.n_platoon,
                                      action_dim * env.n_platoon, device)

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
    print(f">>> Starting task: {task_name} | algo={algo} | N={env.n_platoon}, K={n_rb}, B_s={bs_suts:.0f}, gap={gap_desc} "
          f"| sem={use_semantic} | fix_P={override_power} | fix_M={override_mode} | "
          f"lr=({cfg.LR_ACTOR},{cfg.LR_CRITIC}) buf={cfg.BUFFER_SIZE} alpha_p={cfg.ALPHA_P}", flush=True)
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
            if override_power is not None:
                power_dbm = np.full(env.n_platoon, float(override_power))
            if override_mode is not None:
                mode_sel = np.full(env.n_platoon, int(override_mode), dtype=int)

            next_states, l_rew, g_rew, info = env.step(rb_sel, mode_sel, power_dbm, v2i_len_norm, v2v_len_idx)
            done = (t == env.n_steps - 1)

            if algo == 'smarl':
                buf.add(np.asarray(states), raw_act, g_rew, l_rew, np.asarray(next_states), done)
            else:
                buf.add(np.concatenate(states), raw_act.reshape(-1), g_rew, np.concatenate(next_states), done)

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
            v = eval_zero_noise(
                ctrl, n_veh, n_rb, bs_suts, use_semantic,
                override_power=override_power, override_mode=override_mode, n_ep=50, seed=2026
            )
            tag = ""
            if ep >= warmup_episodes and v['Rew'] > best_val_rew:
                best_val_rew = v['Rew']
                best_ep = ep + 1
                ctrl.save(weight_dir)
                tag = " BEST"
            print(f"  [{task_name}] Ep {ep + 1:4d}/{n_episodes} | ValRew={v['Rew']:6.2f} | "
                  f"QoE={v['QoE']:5.3f} | SRS_end={v['SRS_end']:6.4f} | P={v['P_mW']:6.1f}mW | "
                  f"EarlyV2I={v['EarlyV2I']:4.1f}% | u_max={v['u_max']:4.2f} | maxRB={v['maxRB']:4.2f} | "
                  f"Time={time.time() - t0:6.1f}s{tag}", flush=True)

    if best_ep == 0:
        ctrl.save(weight_dir)
    np.savez(
        hist_path,
        rewards=hist_reward,
        qoe=hist_qoe,
        srs_avg=hist_srs_avg,
        srs_end=hist_srs_end,
        v2i_ratio=hist_v2i,
        power_mw=hist_pmw,
        best_ep=best_ep,
        best_val_rew=best_val_rew,
    )
    print(f">>> finished task {task_name} total time {time.time() - t0:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['n6', 'n4', 'all'], default='n6')
    parser.add_argument('--episodes', type=int, default=cfg.DEFAULT_EPISODES)
    parser.add_argument('--only', type=str, default=None, help='只运行指定 task_name，例如 smarl_N6_K2_B6000')
    parser.add_argument('--out_root', type=str, default='results')
    args = parser.parse_args()

    if torch.cuda.is_available():
        print(f"Detected GPU: {torch.cuda.get_device_name(0)} (CUDA {torch.version.cuda})", flush=True)

    tasks_n6 = [
        ('smarl_N6_K2_B6000',            'smarl', 30, 2, 6000.0, True,  None, None),
        ('td3_N6_K2_B6000',              'td3',   30, 2, 6000.0, True,  None, None),
        ('ddpg_N6_K2_B6000',             'ddpg',  30, 2, 6000.0, True,  None, None),
        ('smarl_N6_K2_B6000_fixed_pmax', 'smarl', 30, 2, 6000.0, True,  cfg.MAX_POWER_DBM, None),
        ('smarl_N6_K2_B6000_fixed_v2v',  'smarl', 30, 2, 6000.0, True,  None, 1),
    ]

    tasks_n4 = [
        ('smarl_N4_K4_B1600',            'smarl', 20, 4, 1600.0, True,  None, None),
        ('td3_N4_K4_B1600',              'td3',   20, 4, 1600.0, True,  None, None),
        ('ddpg_N4_K4_B1600',             'ddpg',  20, 4, 1600.0, True,  None, None),
        ('ddpg_nosc_N4_K4_B1600',        'ddpg',  20, 4, 1600.0, False, None, None),
        ('smarl_N4_K2_B1600',            'smarl', 20, 2, 1600.0, True,  None, None),
    ]

    if args.stage == 'n6':
        tasks = tasks_n6
    elif args.stage == 'n4':
        tasks = tasks_n4
    else:
        tasks = tasks_n6 + tasks_n4

    if args.only is not None:
        tasks = [t for t in tasks if t[0] == args.only]
        assert len(tasks) == 1, f"Task not found: {args.only}"

    t_all = time.time()
    for t in tasks:
        fg = 20.0 if t[2] == 30 else None
        run_task(*t, fixed_gap=fg, n_episodes=args.episodes, seed=42, out_root=args.out_root)
    print(f"\n====== Stage [{args.stage}] completed！Total time {(time.time() - t_all) / 60.0:.1f} min ======", flush=True)


if __name__ == '__main__':
    main()