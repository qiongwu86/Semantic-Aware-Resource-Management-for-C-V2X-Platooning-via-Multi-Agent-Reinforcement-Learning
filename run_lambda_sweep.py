import argparse
import json
import math
import os
import random
import time
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import config as cfg
from env import PlatoonSemanticEnv, decode_marl_actions
from buffer import MARLReplayBuffer
from smarl import SMARLController

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def lam_to_task_name(lam):
    if abs(lam - 50.0) < 1e-6:
        return 'smarl_N6_K2_B6000'
    tag = f"{int(lam)}" if float(lam).is_integer() else f"{lam:g}"
    return f"smarl_N6_K2_B6000_lam{tag}"


def eval_zero_noise(ctrl, lam, n_ep=50, seed=2026):
    py_state = random.getstate()
    np_state = np.random.get_state()

    random.seed(seed)
    np.random.seed(seed)
    v2v_bytes = 6000.0 * cfg.DEFAULT_TRANSFORM_KAPPA / 8.0
    env = PlatoonSemanticEnv(
        n_veh=30, size_platoon=cfg.SIZE_PLATOON, n_rb=2, gap=20.0,
        v2v_bytes=v2v_bytes, transform_kappa=cfg.DEFAULT_TRANSFORM_KAPPA,
        lambda_weight=lam, alpha_p=cfg.ALPHA_P,
        use_semantic=True, enforce_gth=True, randomize_lanes=True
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


def train_one_lambda(lam, out_root='results', n_episodes=cfg.DEFAULT_EPISODES, seed=42):
    task_name = lam_to_task_name(lam)
    task_dir = os.path.join(out_root, task_name)
    hist_path = os.path.join(task_dir, 'train_history.npz')
    weight_dir = os.path.join(task_dir, 'weights')

    if os.path.exists(hist_path) and os.path.exists(os.path.join(weight_dir, 'actor_0.pt')):
        print(f"[Skip completed task] {task_name} (lambda={lam:g})", flush=True)
        return

    os.makedirs(weight_dir, exist_ok=True)
    set_seed(seed)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    v2v_bytes = 6000.0 * cfg.DEFAULT_TRANSFORM_KAPPA / 8.0
    env = PlatoonSemanticEnv(
        n_veh=30, size_platoon=cfg.SIZE_PLATOON, n_rb=2, gap=20.0,
        v2v_bytes=v2v_bytes, transform_kappa=cfg.DEFAULT_TRANSFORM_KAPPA,
        lambda_weight=lam, alpha_p=cfg.ALPHA_P,
        use_semantic=True, enforce_gth=True, randomize_lanes=True
    )
    state_dim = len(env.get_state(0))
    action_dim = 4 + (env.size_platoon - 1)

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

    print("\n" + "=" * 116, flush=True)
    print(f">>> Starting lambda sweep task: {task_name} | N=6, K=2, B_s=6000, gap=20m | "
          f"lambda={lam:g}, alpha_p={cfg.ALPHA_P}", flush=True)
    print("=" * 116, flush=True)

    for ep in range(n_episodes):
        if ep >= warmup_episodes:
            progress = (ep - warmup_episodes) / max(1, n_episodes - warmup_episodes)
            lr_scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))
            ctrl.set_lr_scale(lr_scale)

        states = env.reset_episode(new_topology=True, gap=20.0)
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
            v = eval_zero_noise(ctrl, lam, n_ep=50, seed=2026)
            tag = ""
            if ep >= warmup_episodes and v['Rew'] > best_val_rew:
                best_val_rew = v['Rew']
                best_ep = ep + 1
                ctrl.save(weight_dir)
                tag = " *BEST*"
            print(f"  [{task_name}] Ep {ep + 1:4d}/{n_episodes} | ValRew={v['Rew']:6.2f} | "
                  f"QoE={v['QoE']:5.3f} | SRS_end={v['SRS_end']:6.4f} | P={v['P_mW']:6.1f}mW | "
                  f"EarlyV2I={v['EarlyV2I']:4.1f}% | u_max={v['u_max']:4.2f} | maxRB={v['maxRB']:4.2f} | "
                  f"Time={time.time() - t0:6.1f}s{tag}", flush=True)

    if best_ep == 0:
        ctrl.save(weight_dir)
    np.savez(
        hist_path,
        rewards=hist_reward, qoe=hist_qoe, srs_avg=hist_srs_avg, srs_end=hist_srs_end,
        v2i_ratio=hist_v2i, power_mw=hist_pmw, best_ep=best_ep, best_val_rew=best_val_rew,
    )
    print(f">>> Finished task {task_name}，total time {time.time() - t0:.1f}s", flush=True)


def evaluate_on_2028(lambdas, out_root='results', test_seed=2028, n_ep=100):
    device = torch.device('cpu')
    v2v_bytes = 6000.0 * cfg.DEFAULT_TRANSFORM_KAPPA / 8.0

    print("\n" + "=" * 108)
    print(f"TABLE D: Weight Factor lambda Sensitivity Evaluation (N=6, K=2, B_s=6000, alpha_p=5.0 | Test={test_seed}, {n_ep}ep)")
    print("=" * 108)
    print(f"{'lambda':>8} | {'Rew':>8} | {'QoE':>7} | {'SRS_end':>8} | {'SRS_avg':>8} | {'Delay':>6} | {'P(mW)':>6} | {'EarlyV2I':>8}")
    print("-" * 108)

    results = []
    for lam in lambdas:
        task_name = lam_to_task_name(lam)
        wdir = os.path.join(out_root, task_name, 'weights')
        if not os.path.exists(os.path.join(wdir, 'actor_0.pt')):
            print(f"{lam:8g} | [Weights not found: {wdir}]")
            continue

        set_seed(test_seed)
        env = PlatoonSemanticEnv(
            n_veh=30, size_platoon=cfg.SIZE_PLATOON, n_rb=2, gap=20.0,
            v2v_bytes=v2v_bytes, transform_kappa=cfg.DEFAULT_TRANSFORM_KAPPA,
            lambda_weight=lam, alpha_p=cfg.ALPHA_P,
            use_semantic=True, enforce_gth=True, randomize_lanes=True
        )
        n_p = env.n_platoon
        ctrl = SMARLController(n_p, len(env.get_state(0)), 4 + (env.size_platoon - 1), device)
        ctrl.load(wdir)

        rew_l, qoe_l, srs_end_l, srs_avg_l, dly_l, pmw_l = [], [], [], [], [], []
        early_v2i, active_v2v = 0, 0

        for _ in range(n_ep):
            states = env.reset_episode(
                new_topology=True, gap=20.0, v2v_bytes=v2v_bytes,
                transform_kappa=cfg.DEFAULT_TRANSFORM_KAPPA
            )
            finish_ms = np.full(n_p, env.n_steps, dtype=np.float64)
            st_r, st_q, st_s, st_p = [], [], [], []

            for t in range(env.n_steps):
                has_v2v = env.v2v_demand_semantic > 0.0
                raw_act = ctrl.select_actions(states, noise_std=0.0)
                rb_sel, mode_sel, power_dbm, v2i_len_norm, v2v_len_idx = decode_marl_actions(
                    raw_act, env.n_rb, env.size_platoon
                )
                active_v2v += int(np.sum(has_v2v))
                early_v2i += int(np.sum((mode_sel == 0) & has_v2v))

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
            dly_l.append(float(np.mean(finish_ms)))
            pmw_l.append(float(np.mean(st_p)))

        item = {
            'lambda': float(lam),
            'task': task_name,
            'Rew': float(np.mean(rew_l)),
            'QoE': float(np.mean(qoe_l)),
            'SRS_end': float(np.mean(srs_end_l)),
            'SRS_avg': float(np.mean(srs_avg_l)),
            'Delay': float(np.mean(dly_l)),
            'P_mW': float(np.mean(pmw_l)),
            'EarlyV2I_pct': (early_v2i / max(active_v2v, 1)) * 100.0,
        }
        results.append(item)
        print(f"{lam:8g} | {item['Rew']:8.3f} | {item['QoE']:7.4f} | {item['SRS_end']:8.4f} | "
              f"{item['SRS_avg']:8.4f} | {item['Delay']:6.2f} | {item['P_mW']:6.1f} | {item['EarlyV2I_pct']:7.1f}%",
              flush=True)

    json_path = os.path.join(out_root, 'lambda_eval.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump({'test_seed': test_seed, 'n_ep': n_ep, 'results': results}, f, indent=2, ensure_ascii=False)
    print(f"\n[Saved data] {json_path}")
    return results


def plot_fig10_lambda(results, out_root='results'):
    if not results:
        return
    fig_dir = os.path.join(out_root, 'figures')
    os.makedirs(fig_dir, exist_ok=True)

    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'DejaVu Serif'],
        'mathtext.fontset': 'stix',
        'font.size': 10.5,
        'axes.labelsize': 11,
        'legend.fontsize': 9.5,
        'lines.linewidth': 2.3,
        'lines.markersize': 7.0,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
    })

    x = np.arange(len(results))
    x_labels = [f"{int(r['lambda'])}" if float(r['lambda']).is_integer() else f"{r['lambda']:g}" for r in results]
    qoes = [r['QoE'] for r in results]
    srss = [r['SRS_end'] for r in results]

    fig, ax1 = plt.subplots(figsize=(5.6, 4.0))
    ax2 = ax1.twinx()

    l1 = ax1.plot(x, qoes, color='#005AB5', marker='o', linestyle='-',
                  markeredgecolor='white', markeredgewidth=0.7, label='System QoE')
    l2 = ax2.plot(x, srss, color='#D92120', marker='s', linestyle='--',
                  markeredgecolor='white', markeredgewidth=0.7, label='$\\mathrm{SRS}_{\\mathrm{end}}$')

    ax1.set_xlabel('Weight Factor $\\lambda$')
    ax1.set_ylabel('System QoE', color='#005AB5')
    ax2.set_ylabel('Deadline Delivery Rate ($\\mathrm{SRS}_{\\mathrm{end}}$)', color='#D92120')
    ax1.tick_params(axis='y', labelcolor='#005AB5')
    ax2.tick_params(axis='y', labelcolor='#D92120')
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels)
    ax1.set_ylim(min(qoes) - 0.5, max(qoes) + 0.45)
    ax2.set_ylim(-0.04, 1.06)
    ax1.grid(True, linestyle='--', alpha=0.35)

    for idx, r in enumerate(results):
        if abs(r['lambda'] - 50.0) < 1e-6:
            ax1.axvline(idx, color='#555555', linestyle=':', linewidth=1.3, alpha=0.8)
            break

    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='center right', frameon=True, framealpha=0.92)

    fig.tight_layout()
    for ext in ('pdf', 'png'):
        p = os.path.join(fig_dir, f'fig10_lambda_sensitivity.{ext}')
        fig.savefig(p, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"[Exported figure] {os.path.join(fig_dir, 'fig10_lambda_sensitivity.pdf')} / .png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--lambdas', type=float, nargs='+', default=[1, 5, 10, 20, 50, 100])
    parser.add_argument('--out_root', type=str, default='results')
    parser.add_argument('--eval_only', action='store_true', help='仅在 Test=2028 上评估并画图')
    args = parser.parse_args()

    if torch.cuda.is_available():
        print(f"Detected GPU: {torch.cuda.get_device_name(0)} (CUDA {torch.version.cuda})", flush=True)

    t_all = time.time()
    if not args.eval_only:
        for lam in args.lambdas:
            train_one_lambda(lam, out_root=args.out_root)

    res = evaluate_on_2028(args.lambdas, out_root=args.out_root, test_seed=2028, n_ep=100)
    plot_fig10_lambda(res, out_root=args.out_root)
    print(f"\n====== All lambda sweep tasks completed！total time {(time.time() - t_all) / 60.0:.1f} min ======")


if __name__ == '__main__':
    main()