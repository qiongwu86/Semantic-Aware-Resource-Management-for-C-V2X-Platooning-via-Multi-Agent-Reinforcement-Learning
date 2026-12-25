import argparse
import json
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
from train_extra import ITD3Controller

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'


TASKS_N4 = [
    dict(base='smarl_N4_K4_B1600', algo='smarl', n_veh=20, n_rb=4, bs=1600.0, rand_gap=True),
    dict(base='td3_N4_K4_B1600',   algo='td3',   n_veh=20, n_rb=4, bs=1600.0, rand_gap=True),
    dict(base='ddpg_N4_K4_B1600',  algo='ddpg',  n_veh=20, n_rb=4, bs=1600.0, rand_gap=True),
]

TASKS_N6 = [
    dict(base='smarl_N6_K2_B6000', algo='smarl', n_veh=30, n_rb=2, bs=6000.0, rand_gap=False),
    dict(base='itd3_N6_K2_B6000',  algo='itd3',  n_veh=30, n_rb=2, bs=6000.0, rand_gap=False),
    dict(base='td3_N6_K2_B6000',   algo='td3',   n_veh=30, n_rb=2, bs=6000.0, rand_gap=False),
    dict(base='ddpg_N6_K2_B6000',  algo='ddpg',  n_veh=30, n_rb=2, bs=6000.0, rand_gap=False),
]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_controller_and_buffer(algo, n_platoon, state_dim, action_dim, device, need_buffer=True):
    if algo == 'smarl':
        ctrl = SMARLController(n_platoon, state_dim, action_dim, device)
        buf = MARLReplayBuffer(cfg.BUFFER_SIZE, state_dim, action_dim, n_platoon, device) if need_buffer else None
    elif algo == 'itd3':
        ctrl = ITD3Controller(n_platoon, state_dim, action_dim, device)
        buf = MARLReplayBuffer(cfg.BUFFER_SIZE, state_dim, action_dim, n_platoon, device) if need_buffer else None
    else:
        ctrl = SingleAgentController(algo, n_platoon, state_dim, action_dim, device)
        buf = SingleAgentReplayBuffer(
            cfg.BUFFER_SIZE, state_dim * n_platoon, action_dim * n_platoon, device
        ) if need_buffer else None
    return ctrl, buf


def task_folder_name(base_name, seed):
    return base_name if seed == 42 else f"{base_name}_s{seed}"


def has_valid_weights(weight_dir, algo):
    if not os.path.isdir(weight_dir):
        return False
    if algo in ('smarl', 'itd3'):
        return os.path.exists(os.path.join(weight_dir, 'actor_0.pt'))
    return os.path.exists(os.path.join(weight_dir, f'{algo}_actor.pt'))


def is_task_done(task_dir, algo):
    hist_path = os.path.join(task_dir, 'train_history.npz')
    weight_dir = os.path.join(task_dir, 'weights')
    return os.path.exists(hist_path) and has_valid_weights(weight_dir, algo)


def eval_policy(ctrl, n_veh, n_rb, bs_suts, n_ep=50, seed=2026, preserve_train_rng=True):
    if preserve_train_rng:
        py_state = random.getstate()
        np_state = np.random.get_state()
        random.seed(seed)
        np.random.seed(seed)
    else:
        set_seed(seed)

    v2v_bytes = bs_suts * cfg.DEFAULT_TRANSFORM_KAPPA / 8.0
    env = PlatoonSemanticEnv(
        n_veh=n_veh, size_platoon=cfg.SIZE_PLATOON, n_rb=n_rb, gap=20.0,
        v2v_bytes=v2v_bytes, transform_kappa=cfg.DEFAULT_TRANSFORM_KAPPA,
        alpha_p=cfg.ALPHA_P, use_semantic=True, enforce_gth=True,
        randomize_lanes=True
    )
    n_p = env.n_platoon
    rew_l, qoe_l, srs_end_l, srs_avg_l, delay_l, pmw_l, umax_l, maxrb_l = [], [], [], [], [], [], [], []
    early_v2i, active_v2v = 0, 0

    for _ in range(n_ep):
        states = env.reset_episode(
            new_topology=True, gap=20.0, v2v_bytes=v2v_bytes,
            transform_kappa=cfg.DEFAULT_TRANSFORM_KAPPA
        )
        finish_ms = np.full(n_p, env.n_steps, dtype=np.float64)
        st_r, st_q, st_s, st_p, st_rb = [], [], [], [], []

        for t in range(env.n_steps):
            has_v2v = env.v2v_demand_semantic > 0.0
            raw_act = ctrl.select_actions(states, noise_std=0.0)
            rb_sel, mode_sel, power_dbm, v2i_len_norm, v2v_len_idx = decode_marl_actions(
                raw_act, env.n_rb, env.size_platoon
            )
            active_v2v += int(np.sum(has_v2v))
            early_v2i += int(np.sum((mode_sel == 0) & has_v2v))
            if np.any(has_v2v & (mode_sel == 1)):
                umax_l.append(float(np.mean(np.max(v2v_len_idx[has_v2v & (mode_sel == 1)] + 1, axis=1))))
            st_rb.append(float(np.max(np.bincount(rb_sel, minlength=env.n_rb))))

            states, _, g_rew, info = env.step(rb_sel, mode_sel, power_dbm, v2i_len_norm, v2v_len_idx)
            for i in range(n_p):
                if finish_ms[i] == env.n_steps and info['demand_rem'][i] <= 0.0:
                    finish_ms[i] = t + 1
            st_r.append(g_rew)
            st_q.append(info['QoE'])
            st_s.append(info['SRS'])
            st_p.append(info['P_mW'])

        rew_l.append(float(np.mean(st_r)))
        qoe_l.append(float(np.mean(st_q)))
        srs_end_l.append(float(st_s[-1]))
        srs_avg_l.append(float(np.mean(st_s)))
        delay_l.append(float(np.mean(finish_ms)))
        pmw_l.append(float(np.mean(st_p)))
        maxrb_l.append(float(np.mean(st_rb)))

    if preserve_train_rng:
        random.setstate(py_state)
        np.random.set_state(np_state)

    return {
        'Rew': float(np.mean(rew_l)),
        'QoE': float(np.mean(qoe_l)),
        'SRS_end': float(np.mean(srs_end_l)),
        'SRS_avg': float(np.mean(srs_avg_l)),
        'Delay': float(np.mean(delay_l)),
        'P_mW': float(np.mean(pmw_l)),
        'EarlyV2I': (early_v2i / max(active_v2v, 1)) * 100.0,
        'u_max': float(np.mean(umax_l)) if umax_l else 0.0,
        'maxRB': float(np.mean(maxrb_l)),
    }


def train_one_seed(spec, seed, out_root='results', n_episodes=cfg.DEFAULT_EPISODES):
    algo = spec['algo']
    folder = task_folder_name(spec['base'], seed)
    task_dir = os.path.join(out_root, folder)
    if is_task_done(task_dir, algo):
        print(f"[Skip completed] {folder}", flush=True)
        return

    weight_dir = os.path.join(task_dir, 'weights')
    hist_path = os.path.join(task_dir, 'train_history.npz')
    os.makedirs(weight_dir, exist_ok=True)

    set_seed(seed)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    v2v_bytes = spec['bs'] * cfg.DEFAULT_TRANSFORM_KAPPA / 8.0

    env = PlatoonSemanticEnv(
        n_veh=spec['n_veh'], size_platoon=cfg.SIZE_PLATOON, n_rb=spec['n_rb'],
        v2v_bytes=v2v_bytes, transform_kappa=cfg.DEFAULT_TRANSFORM_KAPPA,
        alpha_p=cfg.ALPHA_P, use_semantic=True, enforce_gth=True,
        randomize_lanes=True
    )
    state_dim = len(env.get_state(0))
    action_dim = 4 + (env.size_platoon - 1)

    ctrl, buf = make_controller_and_buffer(algo, env.n_platoon, state_dim, action_dim, device, need_buffer=True)
    is_marl_buf = algo in ('smarl', 'itd3')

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

    gap_str = f"{cfg.GAP_RANGE[0]:.0f}-{cfg.GAP_RANGE[1]:.0f}m" if spec['rand_gap'] else "20m"
    print("\n" + "=" * 116, flush=True)
    print(f">>> Starting multi-seed task: {folder} | algo={algo} | N={env.n_platoon}, K={spec['n_rb']}, "
          f"B_s={spec['bs']:g}, gap={gap_str} | seed={seed} | lr=({cfg.LR_ACTOR},{cfg.LR_CRITIC}) "
          f"buf={cfg.BUFFER_SIZE} alpha_p={cfg.ALPHA_P}", flush=True)
    print("=" * 116, flush=True)

    for ep in range(n_episodes):
        if ep >= warmup_episodes:
            progress = (ep - warmup_episodes) / max(1, n_episodes - warmup_episodes)
            lr_scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))
            ctrl.set_lr_scale(lr_scale)

        ep_gap = float(np.random.uniform(cfg.GAP_RANGE[0], cfg.GAP_RANGE[1])) if spec['rand_gap'] else 20.0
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

            if is_marl_buf:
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
            v = eval_policy(
                ctrl, spec['n_veh'], spec['n_rb'], spec['bs'],
                n_ep=50, seed=2026, preserve_train_rng=True
            )
            tag = ""
            if ep >= warmup_episodes and v['Rew'] > best_val_rew:
                best_val_rew = v['Rew']
                best_ep = ep + 1
                ctrl.save(weight_dir)
                tag = " *BEST*"
            print(f"  [{folder}] Ep {ep + 1:4d}/{n_episodes} | ValRew={v['Rew']:6.2f} | "
                  f"QoE={v['QoE']:5.3f} | SRS_end={v['SRS_end']:6.4f} | P={v['P_mW']:6.1f}mW | "
                  f"EarlyV2I={v['EarlyV2I']:4.1f}% | u_max={v['u_max']:4.2f} | maxRB={v['maxRB']:4.2f} | "
                  f"Time={time.time() - t0:6.1f}s{tag}", flush=True)

    if best_ep == 0:
        ctrl.save(weight_dir)
    np.savez(
        hist_path,
        rewards=hist_reward, qoe=hist_qoe, srs_avg=hist_srs_avg, srs_end=hist_srs_end,
        v2i_ratio=hist_v2i, power_mw=hist_pmw, best_ep=best_ep, best_val_rew=best_val_rew,
        seed=seed,
    )
    print(f">>> Finished {folder}，total time {time.time() - t0:.1f}s", flush=True)


def evaluate_multiseed_2028(tasks, all_seeds=(42, 43, 44), out_root='results', test_seed=2028, n_ep=100):
    device = torch.device('cpu')
    print("\n" + "=" * 116)
    print(f"Multi-Seed Robustness Evaluation (Test={test_seed}, {n_ep}ep | seeds={list(all_seeds)} | Mean ± SD)")
    print("=" * 116)
    print(f"{'Base Task':<22} | {'Seeds':>5} | {'Rew':>15} | {'QoE':>13} | {'SRS_end':>15} | {'Delay(ms)':>13} | {'P(mW)':>13}")
    print("-" * 116)

    summary = {}
    for spec in tasks:
        per_seed = {}
        v2v_bytes = spec['bs'] * cfg.DEFAULT_TRANSFORM_KAPPA / 8.0
        env_tmp = PlatoonSemanticEnv(
            n_veh=spec['n_veh'], size_platoon=cfg.SIZE_PLATOON, n_rb=spec['n_rb'], gap=20.0,
            v2v_bytes=v2v_bytes, transform_kappa=cfg.DEFAULT_TRANSFORM_KAPPA,
            alpha_p=cfg.ALPHA_P, use_semantic=True, enforce_gth=True, randomize_lanes=True
        )
        s_dim = len(env_tmp.get_state(0))
        a_dim = 4 + (env_tmp.size_platoon - 1)

        for sd in all_seeds:
            folder = task_folder_name(spec['base'], sd)
            wdir = os.path.join(out_root, folder, 'weights')
            if not has_valid_weights(wdir, spec['algo']):
                continue
            ctrl, _ = make_controller_and_buffer(
                spec['algo'], env_tmp.n_platoon, s_dim, a_dim, device, need_buffer=False
            )
            ctrl.load(wdir)
            per_seed[str(sd)] = eval_policy(
                ctrl, spec['n_veh'], spec['n_rb'], spec['bs'],
                n_ep=n_ep, seed=test_seed, preserve_train_rng=False
            )

        if not per_seed:
            continue

        agg = {}
        for m in ('Rew', 'QoE', 'SRS_end', 'SRS_avg', 'Delay', 'P_mW', 'maxRB'):
            vals = [v[m] for v in per_seed.values()]
            agg[m] = {
                'mean': float(np.mean(vals)),
                'std': float(np.std(vals, ddof=1)) if len(vals) >= 2 else 0.0,
            }
        summary[spec['base']] = {'n_seeds': len(per_seed), 'per_seed': per_seed, 'summary': agg}

        print(f"{spec['base']:<22} | {len(per_seed):>3}/{len(all_seeds)} | "
              f"{agg['Rew']['mean']:7.3f}±{agg['Rew']['std']:6.3f} | "
              f"{agg['QoE']['mean']:6.3f}±{agg['QoE']['std']:5.3f} | "
              f"{agg['SRS_end']['mean']:7.4f}±{agg['SRS_end']['std']:6.4f} | "
              f"{agg['Delay']['mean']:6.2f}±{agg['Delay']['std']:5.2f} | "
              f"{agg['P_mW']['mean']:6.1f}±{agg['P_mW']['std']:5.1f}", flush=True)

    json_path = os.path.join(out_root, 'multiseed_eval.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump({'test_seed': test_seed, 'n_ep': n_ep, 'results': summary}, f, indent=2, ensure_ascii=False)
    print(f"\n[Saved multi-seed summary] {json_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['all', 'n4', 'n6'], default='all',
                        help='all: 全部7个算法; n4: 左图3个; n6: 右图4个')
    parser.add_argument('--seeds', type=int, nargs='+', default=[43, 44])
    parser.add_argument('--out_root', type=str, default='results')
    parser.add_argument('--eval_only', action='store_true', help='仅做 Test=2028 三种子汇总评估')
    args = parser.parse_args()

    if torch.cuda.is_available():
        print(f"Detected GPU: {torch.cuda.get_device_name(0)} (CUDA {torch.version.cuda})", flush=True)

    if args.stage == 'n4':
        tasks = TASKS_N4
    elif args.stage == 'n6':
        tasks = TASKS_N6
    else:
        tasks = TASKS_N4 + TASKS_N6

    t_all = time.time()
    if not args.eval_only:
        for sd in args.seeds:
            for spec in tasks:
                train_one_seed(spec, seed=sd, out_root=args.out_root)

    all_seeds = tuple(sorted(set([42] + list(args.seeds))))
    evaluate_multiseed_2028(TASKS_N4 + TASKS_N6, all_seeds=all_seeds, out_root=args.out_root)
    print(f"\n====== Multi-seed stage [{args.stage}] completed！total time {(time.time() - t_all) / 60.0:.1f} min ======")


if __name__ == '__main__':
    main()