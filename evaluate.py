import itertools
import json
import os
import random
import time
import numpy as np
import torch
from scipy import stats

import config as cfg
from env import PlatoonSemanticEnv, decode_marl_actions
from smarl import SMARLController
from baselines import SingleAgentController
from train_extra import ITD3Controller

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
ROOT = 'results'


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_model(task_name, algo, n_veh, n_rb, bs_suts, alpha_p, device, use_semantic=True):
    wdir = os.path.join(ROOT, task_name, 'weights')
    if not os.path.exists(wdir):
        return None
    v2v_bytes = bs_suts * cfg.DEFAULT_TRANSFORM_KAPPA / 8.0
    env_tmp = PlatoonSemanticEnv(
        n_veh=n_veh, size_platoon=cfg.SIZE_PLATOON, n_rb=n_rb,
        v2v_bytes=v2v_bytes, transform_kappa=cfg.DEFAULT_TRANSFORM_KAPPA,
        use_semantic=use_semantic, enforce_gth=True, alpha_p=alpha_p
    )
    s_dim = len(env_tmp.get_state(0))
    a_dim = 4 + (env_tmp.size_platoon - 1)
    if algo == 'smarl':
        ctrl = SMARLController(env_tmp.n_platoon, s_dim, a_dim, device)
    elif algo == 'itd3':
        ctrl = ITD3Controller(env_tmp.n_platoon, s_dim, a_dim, device)
    else:
        ctrl = SingleAgentController(algo, env_tmp.n_platoon, s_dim, a_dim, device)
    ctrl.load(wdir)
    return ctrl


def evaluate_policy(n_veh, n_rb, bs_suts=None, v2v_bytes=None, kappa=cfg.DEFAULT_TRANSFORM_KAPPA,
                    gap=20.0, alpha_p=cfg.ALPHA_P, use_semantic=True,
                    ctrl=None, rb_pattern=None,
                    fixed_u=7, fixed_v2i_l=0, fixed_p=5.0,
                    override_rb=None, override_power=None, override_mode=None,
                    n_ep=100, seed=2028):
    set_seed(seed)

    if v2v_bytes is None:
        assert bs_suts is not None
        v2v_bytes = bs_suts * kappa / 8.0

    env = PlatoonSemanticEnv(
        n_veh=n_veh, size_platoon=cfg.SIZE_PLATOON, n_rb=n_rb, gap=gap,
        v2v_bytes=v2v_bytes, transform_kappa=kappa,
        use_semantic=use_semantic, enforce_gth=True, alpha_p=alpha_p,
        randomize_lanes=True
    )
    n_p = env.n_platoon
    n_pm = env.size_platoon - 1
    u_idx = int(np.clip(fixed_u - 1, 4, 19))
    fixed_v2i_norm = np.full(n_p, (float(fixed_v2i_l) + 0.5) / 5.0)
    fixed_v2v_idx = np.full((n_p, n_pm), u_idx, dtype=int)
    fixed_power_arr = np.full(n_p, float(fixed_p))

    rew_l, qoe_l, srs_end_l, srs_avg_l, delay_l, pmw_l, maxrb_l = [], [], [], [], [], [], []
    for _ in range(n_ep):
        states = env.reset_episode(new_topology=True, gap=gap, v2v_bytes=v2v_bytes, transform_kappa=kappa)
        finish_ms = np.full(n_p, env.n_steps, dtype=np.float64)
        st_r, st_q, st_s, st_p, st_rb = [], [], [], [], []


        for t in range(env.n_steps):
            if ctrl is not None:
                raw_act = ctrl.select_actions(states, noise_std=0.0)
                rb_sel, mode_sel, power_dbm, v2i_len_norm, v2v_len_idx = decode_marl_actions(
                    raw_act, env.n_rb, env.size_platoon
                )
                if override_rb is not None:
                    rb_sel = np.asarray(override_rb, dtype=int)
                if override_power is not None:
                    power_dbm = np.full(n_p, float(override_power))
                if override_mode is not None:
                    mode_sel = np.full(n_p, int(override_mode), dtype=int)
            else:
                rb_sel = np.asarray(rb_pattern, dtype=int)
                mode_sel = (env.v2v_demand_semantic > 0.0).astype(int)
                power_dbm = fixed_power_arr
                v2i_len_norm = fixed_v2i_norm
                v2v_len_idx = fixed_v2v_idx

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

    return {
        'Rew': float(np.mean(rew_l)),
        'QoE': float(np.mean(qoe_l)),
        'SRS_end': float(np.mean(srs_end_l)),
        'SRS_avg': float(np.mean(srs_avg_l)),
        'Delay': float(np.mean(delay_l)),
        'P_mW': float(np.mean(pmw_l)),
        'maxRB': float(np.mean(maxrb_l)),
        'rew_arr': np.asarray(rew_l),
        'qoe_arr': np.asarray(qoe_l),
        'srs_arr': np.asarray(srs_end_l),
        'dly_arr': np.asarray(delay_l),
        'pmw_arr': np.asarray(pmw_l),
    }


def strip_arrays(d):
    return {k: v for k, v in d.items() if not k.endswith('_arr')}


def paired_test(a_arr, b_arr):
    diff = a_arr - b_arr
    mean = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1))
    if sd < 1e-12:
        return mean, 0.0, 1.0
    ci = 1.96 * sd / np.sqrt(len(diff))
    _, p_val = stats.ttest_1samp(diff, 0.0)
    return mean, float(ci), float(p_val)


def tune_static_on_val(n_veh, n_rb, bs_suts, rb_pattern, val_seed=2026, val_ep=50):
    best_u, best_p, best_rew = 7, 5.0, -1e18
    for u in [5, 6, 7, 8]:
        for p_dbm in [1.0, 5.0, 10.0, 15.0, 20.0, 30.0]:
            r = evaluate_policy(
                n_veh, n_rb, bs_suts=bs_suts, rb_pattern=rb_pattern,
                fixed_u=u, fixed_v2i_l=0, fixed_p=p_dbm, n_ep=val_ep, seed=val_seed
            )
            if r['Rew'] > best_rew:
                best_rew, best_u, best_p = r['Rew'], u, p_dbm
    best_l = 0
    for l_v2i in [0, 1, 2, 3, 4]:
        r = evaluate_policy(
            n_veh, n_rb, bs_suts=bs_suts, rb_pattern=rb_pattern,
            fixed_u=best_u, fixed_v2i_l=l_v2i, fixed_p=best_p, n_ep=val_ep, seed=val_seed
        )
        if r['Rew'] > best_rew:
            best_rew, best_l = r['Rew'], l_v2i
    return best_u, best_l, best_p, best_rew


def print_row(label, r):
    print(f"{label:<46} | {r['Rew']:7.3f} | {r['QoE']:6.4f} | {r['SRS_end']:7.4f} | "
          f"{r['SRS_avg']:7.4f} | {r['Delay']:6.2f} | {r['P_mW']:6.1f} | {r['maxRB']:5.2f}", flush=True)


def main():
    t0 = time.time()
    device = torch.device('cpu')
    test_seed, test_ep = 2028, 100
    val_seed, val_ep = 2026, 50
    out_data = {'meta': {'val_seed': val_seed, 'val_ep': val_ep, 'test_seed': test_seed, 'test_ep': test_ep}}

    # N=6, K=2, B_s=6000 重载主表与配对显著性检验
    print("1) Tuning static baselines on validation set Val=2026 (50 eps) (V2V u, V2I l, P)...", flush=True)
    rr_pat = [0, 1, 0, 1, 0, 1]
    rr_u, rr_l, rr_p, rr_vr = tune_static_on_val(30, 2, 6000.0, rr_pat, val_seed, val_ep)

    all_pats = []
    for comb in itertools.combinations(range(1, 6), 2):
        p = [1] * 6
        p[0] = 0
        for c in comb:
            p[c] = 0
        all_pats.append(p)
    best_pat, best_pat_r = rr_pat, -1e18
    for pat in all_pats:
        r = evaluate_policy(30, 2, bs_suts=6000.0, rb_pattern=pat,
                            fixed_u=rr_u, fixed_v2i_l=rr_l, fixed_p=rr_p, n_ep=val_ep, seed=val_seed)
        if r['Rew'] > best_pat_r:
            best_pat_r, best_pat = r['Rew'], pat
    bf_u, bf_l, bf_p, bf_vr = tune_static_on_val(30, 2, 6000.0, best_pat, val_seed, val_ep)
    bf_str = ''.join(map(str, best_pat))
    print(f"   --> Static RR (010101)   : u_v2v={rr_u}, l_v2i={rr_l}, P={rr_p:.0f}dBm (ValRew={rr_vr:.3f})")
    print(f"   --> Val-Best ({bf_str})   : u_v2v={bf_u}, l_v2i={bf_l}, P={bf_p:.0f}dBm (ValRew={bf_vr:.3f})\n", flush=True)

    print("=" * 116)
    print(f"TABLE A: Heavy Spectrum Overload Results (N=6, K=2, B_s=6000, gap=20m, alpha_p=5.0 | Test={test_seed}, {test_ep}ep)")
    print("=" * 116)
    print(f"{'Method':<46} | {'Rew':>7} | {'QoE':>6} | {'SRS_end':>7} | {'SRS_avg':>7} | {'Delay':>6} | {'P(mW)':>6} | {'maxRB':>5}")
    print("-" * 116)

    n6_models = {
        'smarl':      load_model('smarl_N6_K2_B6000',            'smarl', 30, 2, 6000.0, 5.0, device),
        'itd3':       load_model('itd3_N6_K2_B6000',             'itd3',  30, 2, 6000.0, 5.0, device),
        'td3':        load_model('td3_N6_K2_B6000',              'td3',   30, 2, 6000.0, 5.0, device),
        'ddpg':       load_model('ddpg_N6_K2_B6000',             'ddpg',  30, 2, 6000.0, 5.0, device),
        'fixed_pmax': load_model('smarl_N6_K2_B6000_fixed_pmax', 'smarl', 30, 2, 6000.0, 5.0, device),
        'fixed_v2v':  load_model('smarl_N6_K2_B6000_fixed_v2v',  'smarl', 30, 2, 6000.0, 5.0, device),
    }

    n6_res = {}
    n6_specs = [
        ('S-MARL (Proposed)',                             dict(ctrl=n6_models['smarl'])),
        ('ITD3 (Independent MARL)',                       dict(ctrl=n6_models['itd3'])),
        ('TD3 (Centralized)',                             dict(ctrl=n6_models['td3'])),
        ('DDPG (Centralized)',                            dict(ctrl=n6_models['ddpg'])),
        ('Ablation: Frozen RB (010101)',                  dict(ctrl=n6_models['smarl'], override_rb=rr_pat)),
        ('Ablation: Fixed p_max (30 dBm)',                dict(ctrl=n6_models['fixed_pmax'], override_power=30.0)),
        ('Ablation: Fixed V2V (rho=1)',                   dict(ctrl=n6_models['fixed_v2v'], override_mode=1)),
        (f'Static RR (010101, u={rr_u}, l={rr_l}, {rr_p:.0f}dBm)',     dict(rb_pattern=rr_pat, fixed_u=rr_u, fixed_v2i_l=rr_l, fixed_p=rr_p)),
        (f'Val-Best ({bf_str}, u={bf_u}, l={bf_l}, {bf_p:.0f}dBm)',    dict(rb_pattern=best_pat, fixed_u=bf_u, fixed_v2i_l=bf_l, fixed_p=bf_p)),
        (f'Ref: Static RR (max-power 30dBm, u={rr_u})',                dict(rb_pattern=rr_pat, fixed_u=rr_u, fixed_v2i_l=rr_l, fixed_p=30.0)),
    ]
    for label, kw in n6_specs:
        if 'ctrl' in kw and kw['ctrl'] is None:
            print(f"{label:<46} | [Weights not found]")
            continue
        r = evaluate_policy(30, 2, bs_suts=6000.0, alpha_p=5.0, n_ep=test_ep, seed=test_seed, **kw)
        n6_res[label] = r
        print_row(label, r)

    out_data['table_n6'] = {k: strip_arrays(v) for k, v in n6_res.items()}

    print("\n--- Paired Statistical Tests (Test=2028, 100 matched episodes: S-MARL minus baseline, 95% CI & paired t-test p) ---")
    sm_r = n6_res['S-MARL (Proposed)']
    rr_label = f'Static RR (010101, u={rr_u}, l={rr_l}, {rr_p:.0f}dBm)'
    paired_targets = [
        ('vs Static RR (fair)',    rr_label),
        ('vs ITD3',                'ITD3 (Independent MARL)'),
        ('vs Frozen RB (010101)',  'Ablation: Frozen RB (010101)'),
        ('vs Fixed p_max (30dBm)', 'Ablation: Fixed p_max (30 dBm)'),
        ('vs Fixed V2V (rho=1)',   'Ablation: Fixed V2V (rho=1)'),
    ]
    out_data['paired_tests_n6'] = {}
    for short_name, full_key in paired_targets:
        if full_key not in n6_res:
            continue
        ref = n6_res[full_key]
        ds, cis, ps = paired_test(sm_r['srs_arr'], ref['srs_arr'])
        dr, cir, pr = paired_test(sm_r['rew_arr'], ref['rew_arr'])
        dp, cip, pp = paired_test(sm_r['pmw_arr'], ref['pmw_arr'])
        print(f"  {short_name:<24} | ΔSRS={ds:+.4f}±{cis:.4f} (p={ps:.3g}) | "
              f"ΔRew={dr:+.3f}±{cir:.3f} (p={pr:.3g}) | ΔP={dp:+.1f}±{cip:.1f}mW (p={pp:.3g})")
        out_data['paired_tests_n6'][short_name] = {
            'dSRS': [ds, cis, ps], 'dRew': [dr, cir, pr], 'dP': [dp, cip, pp]
        }

    # N=4, K=4 与 N=4, K=2
    print("\n" + "=" * 116)
    print(f"TABLE B: Default Orthogonal and Lightly Overloaded Results (N=4, B_s=1600, gap=20m, alpha_p=5.0 | Test={test_seed}, {test_ep}ep)")
    print("=" * 116)
    print(f"{'Method':<46} | {'Rew':>7} | {'QoE':>6} | {'SRS_end':>7} | {'SRS_avg':>7} | {'Delay':>6} | {'P(mW)':>6} | {'maxRB':>5}")
    print("-" * 116)

    n4_u4, n4_l4, n4_p4, _ = tune_static_on_val(20, 4, 1600.0, [0, 1, 2, 3], val_seed, val_ep)
    n4_u2, n4_l2, n4_p2, _ = tune_static_on_val(20, 2, 1600.0, [0, 1, 0, 1], val_seed, val_ep)

    n4_models = {
        'smarl_k4': load_model('smarl_N4_K4_B1600',     'smarl', 20, 4, 1600.0, 5.0, device),
        'td3_k4':   load_model('td3_N4_K4_B1600',       'td3',   20, 4, 1600.0, 5.0, device),
        'ddpg_k4':  load_model('ddpg_N4_K4_B1600',      'ddpg',  20, 4, 1600.0, 5.0, device),
        'nosc_k4':  load_model('ddpg_nosc_N4_K4_B1600', 'ddpg',  20, 4, 1600.0, 5.0, device, use_semantic=False),
        'smarl_k2': load_model('smarl_N4_K2_B1600',     'smarl', 20, 2, 1600.0, 5.0, device),
    }

    n4_specs = [
        ('K=4 | S-MARL (Proposed)',                              20, 4, True,  dict(ctrl=n4_models['smarl_k4'])),
        ('K=4 | TD3 (Centralized)',                              20, 4, True,  dict(ctrl=n4_models['td3_k4'])),
        ('K=4 | DDPG (Centralized)',                             20, 4, True,  dict(ctrl=n4_models['ddpg_k4'])),
        ('K=4 | DDPG_NO_SC (3GPP Bit-Level)',                    20, 4, False, dict(ctrl=n4_models['nosc_k4'])),
        (f'K=4 | Fixed 1-to-1 (u={n4_u4}, l={n4_l4}, {n4_p4:.0f}dBm)', 20, 4, True,  dict(rb_pattern=[0, 1, 2, 3], fixed_u=n4_u4, fixed_v2i_l=n4_l4, fixed_p=n4_p4)),
        ('K=2 | S-MARL (Mild Overload)',                         20, 2, True,  dict(ctrl=n4_models['smarl_k2'])),
        (f'K=2 | Static RR (0101, u={n4_u2}, l={n4_l2}, {n4_p2:.0f}dBm)', 20, 2, True, dict(rb_pattern=[0, 1, 0, 1], fixed_u=n4_u2, fixed_v2i_l=n4_l2, fixed_p=n4_p2)),
    ]
    out_data['table_n4'] = {}
    for label, nv, nr, use_sem, kw in n4_specs:
        if 'ctrl' in kw and kw['ctrl'] is None:
            print(f"{label:<46} | [Weights not found]")
            continue
        r = evaluate_policy(nv, nr, bs_suts=1600.0, alpha_p=5.0, use_semantic=use_sem, n_ep=test_ep, seed=test_seed, **kw)
        out_data['table_n4'][label] = strip_arrays(r)
        print_row(label, r)

    # alpha_p Pareto
    print("\n" + "=" * 116)
    print(f"TABLE C: Power-Performance Pareto Trade-off (Test={test_seed}, {test_ep}ep)")
    print("=" * 116)
    print(f"{'Setting':<46} | {'Rew':>7} | {'QoE':>6} | {'SRS_end':>7} | {'SRS_avg':>7} | {'Delay':>6} | {'P(mW)':>6} | {'maxRB':>5}")
    print("-" * 116)

    out_data['pareto_n4'] = {}
    for ap, tname in [(0.0, 'smarl_N4_K4_B1600_ap0'), (1.0, 'smarl_N4_K4_B1600_ap1'),
                      (5.0, 'smarl_N4_K4_B1600'),     (10.0, 'smarl_N4_K4_B1600_ap10')]:
        m = load_model(tname, 'smarl', 20, 4, 1600.0, ap, device)
        r = evaluate_policy(20, 4, bs_suts=1600.0, alpha_p=ap, ctrl=m, n_ep=test_ep, seed=test_seed)
        lbl = f'N=4, K=4 | S-MARL (alpha_p={ap:g})'
        out_data['pareto_n4'][f'smarl_ap{ap:g}'] = strip_arrays(r)
        print_row(lbl, r)

    out_data['pareto_n4_static'] = {}
    for p_dbm in [1.0, 5.0, 10.0, 15.0, 20.0, 30.0]:
        r = evaluate_policy(20, 4, bs_suts=1600.0, alpha_p=5.0, rb_pattern=[0, 1, 2, 3],
                            fixed_u=n4_u4, fixed_v2i_l=n4_l4, fixed_p=p_dbm, n_ep=test_ep, seed=test_seed)
        out_data['pareto_n4_static'][f'p{p_dbm:g}'] = strip_arrays(r)

    print("-" * 116)
    out_data['pareto_n6'] = {}
    for ap, tname in [(0.0, 'smarl_N6_K2_B6000_ap0'), (5.0, 'smarl_N6_K2_B6000'),
                      (10.0, 'smarl_N6_K2_B6000_ap10')]:
        m = load_model(tname, 'smarl', 30, 2, 6000.0, ap, device)
        r = evaluate_policy(30, 2, bs_suts=6000.0, alpha_p=ap, ctrl=m, n_ep=test_ep, seed=test_seed)
        lbl = f'N=6, K=2 | S-MARL (alpha_p={ap:g})'
        out_data['pareto_n6'][f'smarl_ap{ap:g}'] = strip_arrays(r)
        print_row(lbl, r)

    out_data['pareto_n6_static'] = {}
    for p_dbm in [1.0, 5.0, 10.0, 15.0, 20.0, 30.0]:
        r = evaluate_policy(30, 2, bs_suts=6000.0, alpha_p=5.0, rb_pattern=rr_pat,
                            fixed_u=rr_u, fixed_v2i_l=rr_l, fixed_p=p_dbm, n_ep=test_ep, seed=test_seed)
        out_data['pareto_n6_static'][f'p{p_dbm:g}'] = strip_arrays(r)

    # 画图保存JSON
    print("\n" + "=" * 116)
    print(f"2) Running parameter sweeps for plotting (Gap / Demand / Kappa | Test={test_seed}, {test_ep}ep)...", flush=True)
    print("=" * 116)

    n4_eval_list = [
        ('S-MARL',     20, 4, True,  n4_models['smarl_k4']),
        ('TD3',        20, 4, True,  n4_models['td3_k4']),
        ('DDPG',       20, 4, True,  n4_models['ddpg_k4']),
        ('DDPG_NO_SC', 20, 4, False, n4_models['nosc_k4']),
    ]

    # Gap = 5..35m
    gaps = [5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0]
    for bs_tag, bs_val in [('B1600', 1600.0), ('B3000', 3000.0)]:
        sweep_gap = {name: [] for name, *_ in n4_eval_list}
        for g in gaps:
            for name, nv, nr, use_sem, m in n4_eval_list:
                r = evaluate_policy(nv, nr, bs_suts=bs_val, gap=g, alpha_p=5.0,
                                    use_semantic=use_sem, ctrl=m, n_ep=test_ep, seed=test_seed)
                sweep_gap[name].append(strip_arrays(r))
        out_data[f'sweep_gap_{bs_tag}'] = {'gaps': gaps, 'results': sweep_gap}
        print(f"  [Gap 5..35m | {bs_tag}] S-MARL QoE={[round(x['QoE'],3) for x in sweep_gap['S-MARL']]} | "
              f"SRS={[round(x['SRS_end'],3) for x in sweep_gap['S-MARL']]}", flush=True)
        print(f"  [Gap 5..35m | {bs_tag}] NO_SC  QoE={[round(x['QoE'],3) for x in sweep_gap['DDPG_NO_SC']]} | "
              f"SRS={[round(x['SRS_end'],3) for x in sweep_gap['DDPG_NO_SC']]}", flush=True)

    # Demand B_s = 1..6 ksuts
    demands = [1000.0, 2000.0, 3000.0, 4000.0, 5000.0, 6000.0]
    dem_models = n4_eval_list + [('S-MARL_K2', 20, 2, True, n4_models['smarl_k2'])]
    sweep_dem = {name: [] for name, *_ in dem_models}
    for d in demands:
        for name, nv, nr, use_sem, m in dem_models:
            r = evaluate_policy(nv, nr, bs_suts=d, gap=20.0, alpha_p=5.0,
                                use_semantic=use_sem, ctrl=m, n_ep=test_ep, seed=test_seed)
            sweep_dem[name].append(strip_arrays(r))
    out_data['sweep_demand'] = {'demands': demands, 'results': sweep_dem}
    print(f"  [Demand 1..6k] S-MARL(K4) SRS={[round(x['SRS_end'],3) for x in sweep_dem['S-MARL']]} | "
          f"Delay={[round(x['Delay'],1) for x in sweep_dem['S-MARL']]}", flush=True)
    print(f"  [Demand 1..6k] NO_SC (K4) SRS={[round(x['SRS_end'],3) for x in sweep_dem['DDPG_NO_SC']]} | "
          f"Delay={[round(x['Delay'],1) for x in sweep_dem['DDPG_NO_SC']]}", flush=True)

    # kappa = 5..30
    kappas = [5.0, 10.0, 15.0, 20.0, 25.0, 30.0]
    sweep_kap = {name: [] for name, *_ in n4_eval_list}
    for kp in kappas:
        for name, nv, nr, use_sem, m in n4_eval_list:
            r = evaluate_policy(nv, nr, v2v_bytes=6000.0, kappa=kp, gap=20.0, alpha_p=5.0,
                                use_semantic=use_sem, ctrl=m, n_ep=test_ep, seed=test_seed)
            sweep_kap[name].append(strip_arrays(r))
    out_data['sweep_kappa'] = {'kappas': kappas, 'v2v_bytes': 6000.0, 'results': sweep_kap}
    print(f"  [Kappa 5..30]  S-MARL SRS={[round(x['SRS_end'],3) for x in sweep_kap['S-MARL']]} | "
          f"QoE={[round(x['QoE'],3) for x in sweep_kap['S-MARL']]}", flush=True)
    print(f"  [Kappa 5..30]  NO_SC  SRS={[round(x['SRS_end'],3) for x in sweep_kap['DDPG_NO_SC']]} | "
          f"QoE={[round(x['QoE'],3) for x in sweep_kap['DDPG_NO_SC']]}", flush=True)

    json_path = os.path.join(ROOT, 'eval_results.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(out_data, f, indent=2, ensure_ascii=False)

    print(f"\n====== All Test=2028 final evaluations completed! Results saved to {json_path}, total time {(time.time() - t0)/60.0:.1f} min ======")


if __name__ == '__main__':
    main()