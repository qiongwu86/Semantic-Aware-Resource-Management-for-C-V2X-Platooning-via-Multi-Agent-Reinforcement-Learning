import json
import os
import random
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import config as cfg
from env import PlatoonSemanticEnv, decode_marl_actions
from smarl import SMARLController
from baselines import SingleAgentController

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
ROOT = 'results'
FIG_DIR = os.path.join(ROOT, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'font.size': 11,
    'axes.labelsize': 11.5,
    'axes.titlesize': 11.5,
    'legend.fontsize': 10.2,
    'xtick.labelsize': 10.5,
    'ytick.labelsize': 10.5,
    'axes.linewidth': 1.0,
    'axes.unicode_minus': False,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

LINE_STYLE = {
    'DDPG_NO_SC': dict(color='#77AC30', marker='d', mfc='none', ms=7.8, mew=1.4, lw=1.9, label='DDPG_NO_SC'),
    'DDPG':       dict(color='#D95319', marker='*', mfc='#D95319', ms=8.5, mew=1.0, lw=1.9, label='DDPG'),
    'TD3':        dict(color='#EDB120', marker='^', mfc='none', ms=7.6, mew=1.4, lw=1.9, label='TD3'),
    'S-MARL':     dict(color='#0072BD', marker='o', mfc='none', ms=7.6, mew=1.5, lw=2.0, label='S-MARL'),
}

TRAIN_STYLE = {
    'DDPG':   dict(color='#9ECAE1', lw=1.5, zorder=2, label='DDPG'),
    'TD3':    dict(color='#FB9A99', lw=1.6, zorder=3, label='TD3'),
    'ITD3':   dict(color='#807DBA', lw=1.7, zorder=4, label='ITD3'),
    'S-MARL': dict(color='#E31A1C', lw=2.0, zorder=5, label='S-MARL'),
}


def save_fig(fig, stem):
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        path = os.path.join(FIG_DIR, f'{stem}.{ext}')
        fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  [已导出] {stem}.pdf / .png")


def moving_avg(arr, win=5):
    arr = np.asarray(arr, dtype=np.float64)
    if win <= 1:
        return arr
    out = np.empty_like(arr)
    for i in range(len(arr)):
        lo = max(0, i - win + 1)
        out[i] = np.mean(arr[lo:i + 1])
    return out


def load_seed_rewards(base_task, suffixes=('', '_s43', '_s44')):
    curves = []
    for suf in suffixes:
        p = os.path.join(ROOT, f'{base_task}{suf}', 'train_history.npz')
        if os.path.exists(p):
            curves.append(np.load(p)['rewards'].astype(np.float64))
    return curves


def find_key(d, prefix):
    for k in d.keys():
        if k.startswith(prefix):
            return k
    return None


def get_dense_kappa_data(base_data):
    cache_path = os.path.join(ROOT, 'kappa_dense.json')
    if os.path.exists(cache_path):
        with open(cache_path, 'r', encoding='utf-8') as f:
            return json.load(f)

    print("  [自动补测] 正在 Test=2028 上补测 kappa = 6, 7, 8...", flush=True)
    device = torch.device('cpu')
    extra_kappas = [6.0, 7.0, 8.0]
    v2v_bytes = float(base_data['sweep_kappa']['v2v_bytes'])

    model_specs = [
        ('S-MARL',     'smarl_N4_K4_B1600',     'smarl', True),
        ('TD3',        'td3_N4_K4_B1600',       'td3',   True),
        ('DDPG',       'ddpg_N4_K4_B1600',      'ddpg',  True),
        ('DDPG_NO_SC', 'ddpg_nosc_N4_K4_B1600', 'ddpg',  False),
    ]

    ctrls = {}
    for name, folder, algo, use_sem in model_specs:
        env_tmp = PlatoonSemanticEnv(
            n_veh=20, size_platoon=cfg.SIZE_PLATOON, n_rb=4,
            v2v_bytes=1600.0 * cfg.DEFAULT_TRANSFORM_KAPPA / 8.0,
            transform_kappa=cfg.DEFAULT_TRANSFORM_KAPPA,
            use_semantic=use_sem, enforce_gth=True, alpha_p=cfg.ALPHA_P
        )
        s_dim = len(env_tmp.get_state(0))
        a_dim = 4 + (env_tmp.size_platoon - 1)
        if algo == 'smarl':
            ctrl = SMARLController(env_tmp.n_platoon, s_dim, a_dim, device)
        else:
            ctrl = SingleAgentController(algo, env_tmp.n_platoon, s_dim, a_dim, device)
        ctrl.load(os.path.join(ROOT, folder, 'weights'))
        ctrls[name] = (ctrl, use_sem)

    old_kappas = list(base_data['sweep_kappa']['kappas'])
    merged_map = {name: {float(k): pt for k, pt in zip(old_kappas, base_data['sweep_kappa']['results'][name])}
                  for name, *_ in model_specs}

    for kp in extra_kappas:
        for name, (ctrl, use_sem) in ctrls.items():
            random.seed(2028)
            np.random.seed(2028)
            torch.manual_seed(2028)
            env = PlatoonSemanticEnv(
                n_veh=20, size_platoon=cfg.SIZE_PLATOON, n_rb=4, gap=20.0,
                v2v_bytes=v2v_bytes, transform_kappa=kp,
                use_semantic=use_sem, enforce_gth=True, alpha_p=cfg.ALPHA_P,
                randomize_lanes=True
            )
            qoe_l, srs_end_l = [], []
            for _ in range(100):
                states = env.reset_episode(new_topology=True, gap=20.0, v2v_bytes=v2v_bytes, transform_kappa=kp)
                st_q, st_s = [], []
                for _ in range(env.n_steps):
                    raw_act = ctrl.select_actions(states, noise_std=0.0)
                    rb_sel, mode_sel, power_dbm, v2i_len_norm, v2v_len_idx = decode_marl_actions(
                        raw_act, env.n_rb, env.size_platoon
                    )
                    states, _, _, info = env.step(rb_sel, mode_sel, power_dbm, v2i_len_norm, v2v_len_idx)
                    st_q.append(info['QoE'])
                    st_s.append(info['SRS'])
                qoe_l.append(float(np.mean(st_q)))
                srs_end_l.append(float(st_s[-1]))
            merged_map[name][kp] = {'QoE': float(np.mean(qoe_l)), 'SRS_end': float(np.mean(srs_end_l))}

    all_kappas = sorted(set(old_kappas + extra_kappas))
    dense = {
        'kappas': all_kappas,
        'v2v_bytes': v2v_bytes,
        'results': {name: [merged_map[name][k] for k in all_kappas] for name, *_ in model_specs},
    }
    with open(cache_path, 'w', encoding='utf-8') as f:
        json.dump(dense, f, indent=2, ensure_ascii=False)
    print(f"  [已缓存] {cache_path}", flush=True)
    return dense



# Fig. 2
def plot_fig2_training():
    panels = [
        ('fig2_training_n4_k4', [
            ('DDPG',   'ddpg_N4_K4_B1600'),
            ('TD3',    'td3_N4_K4_B1600'),
            ('S-MARL', 'smarl_N4_K4_B1600'),
        ]),
        ('fig2_training_n6_k2', [
            ('DDPG',   'ddpg_N6_K2_B6000'),
            ('TD3',    'td3_N6_K2_B6000'),
            ('ITD3',   'itd3_N6_K2_B6000'),
            ('S-MARL', 'smarl_N6_K2_B6000'),
        ]),
    ]

    for stem, items in panels:
        fig, ax = plt.subplots(figsize=(5.5, 4.1))
        handles = []
        for name, folder in items:
            curves = load_seed_rewards(folder)
            if not curves:
                continue
            min_len = min(len(c) for c in curves)
            ep = np.arange(1, min_len + 1)
            mat = np.stack([moving_avg(c[:min_len], win=5) for c in curves], axis=0)
            mean_c = np.mean(mat, axis=0)
            std_c = np.std(mat, axis=0, ddof=1) if len(curves) >= 2 else np.zeros_like(mean_c)

            st = TRAIN_STYLE[name]
            line, = ax.plot(ep, mean_c, color=st['color'], linewidth=st['lw'],
                            zorder=st['zorder'], label=st['label'])
            ax.fill_between(ep, mean_c - std_c, mean_c + std_c,
                            color=st['color'], alpha=0.22, linewidth=0, zorder=st['zorder'] - 1)
            handles.append(line)

        handles.append(Patch(facecolor='#D9D9D9', edgecolor='none', label=r'$\pm$ Standard Deviation'))
        ax.set_xlabel('Episode')
        ax.set_ylabel('Reward')
        ax.set_xlim(0, 1000)
        ax.set_xticks([0, 200, 400, 600, 800, 1000])
        ax.grid(True, linestyle='--', color='#D3D3D3', alpha=0.75, linewidth=0.7)
        leg = ax.legend(handles=handles, loc='lower right', frameon=True,
                        fancybox=False, framealpha=1.0, edgecolor='black')
        leg.get_frame().set_linewidth(0.8)

        save_fig(fig, stem)



# Fig. 3 ~ Fig. 9
def plot_classic_sweep(x_vals, results_dict, metric, xlabel, ylabel, stem,
                       xticks=None, ylim=None, legend_loc='best', legend_ncol=1):
    fig, ax = plt.subplots(figsize=(5.5, 4.1))
    order = ['DDPG_NO_SC', 'DDPG', 'TD3', 'S-MARL']

    for k in order:
        if k not in results_dict:
            continue
        y_vals = [pt[metric] for pt in results_dict[k]]
        st = LINE_STYLE[k]
        ax.plot(x_vals, y_vals, color=st['color'], marker=st['marker'],
                markerfacecolor=st['mfc'], markersize=st['ms'],
                markeredgewidth=st['mew'], linewidth=st['lw'],
                linestyle='-', label=st['label'])

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xticks(xticks if xticks is not None else x_vals)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.grid(True, linestyle='-', color='#DCDCDC', linewidth=0.75)
    leg = ax.legend(loc=legend_loc, ncol=legend_ncol, frameon=True,
                    framealpha=0.92, edgecolor='#CCCCCC',
                    columnspacing=1.2, handletextpad=0.5)
    leg.get_frame().set_linewidth(0.8)
    save_fig(fig, stem)



# Fig. 10
def plot_fig10_lambda():
    lam_path = os.path.join(ROOT, 'lambda_eval.json')
    if not os.path.exists(lam_path):
        print(f"  [跳过] 未找到 {lam_path}")
        return
    with open(lam_path, 'r', encoding='utf-8') as f:
        results = json.load(f)['results']

    x = np.arange(len(results))
    x_labels = [f"{int(r['lambda'])}" if float(r['lambda']).is_integer() else f"{r['lambda']:g}" for r in results]
    qoes = [r['QoE'] for r in results]
    srss = [r['SRS_end'] for r in results]

    fig, ax1 = plt.subplots(figsize=(5.6, 4.1))
    ax2 = ax1.twinx()

    l1 = ax1.plot(x, qoes, color='#0072BD', marker='o', markerfacecolor='none',
                  markersize=7.6, markeredgewidth=1.5, linewidth=2.0, linestyle='-', label='QoE')
    l2 = ax2.plot(x, srss, color='#D95319', marker='*', markerfacecolor='#D95319',
                  markersize=8.8, markeredgewidth=1.0, linewidth=2.0, linestyle='-', label='SRS')

    ax1.set_xlabel(r'Weight factor $\lambda$')
    ax1.set_ylabel('QoE')
    ax2.set_ylabel('SRS')
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels)
    ax1.set_ylim(3.3, 4.6)
    ax2.set_ylim(0.0, 1.05)
    ax1.grid(True, linestyle='-', color='#DCDCDC', linewidth=0.75)
    ax2.grid(False)

    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    leg = ax1.legend(lines, labels, loc='lower center', frameon=True, framealpha=0.92, edgecolor='#CCCCCC')
    leg.get_frame().set_linewidth(0.8)
    save_fig(fig, 'fig10_lambda_sensitivity')


# Fig. 11
def plot_fig11_pareto(data):
    p_keys = ['p1', 'p5', 'p10', 'p15', 'p20', 'p30']

    fig, ax = plt.subplots(figsize=(5.5, 4.1))
    st4 = data['pareto_n4_static']
    sx = [st4[k]['P_mW'] for k in p_keys]
    sy = [st4[k]['QoE'] for k in p_keys]
    ax.plot(sx, sy, color='#666666', marker='s', markerfacecolor='none',
            markersize=6.8, markeredgewidth=1.4, linestyle='--', linewidth=1.8,
            label='Fixed 1-to-1')

    ap4_keys = [('smarl_ap10', r'$\alpha_p=10$', (6, -12)),
                ('smarl_ap5',  r'$\alpha_p=5$',  (7, -11)),
                ('smarl_ap1',  r'$\alpha_p=1$',  (-16, 9)),
                ('smarl_ap0',  r'$\alpha_p=0$',  (-38, -14))]
    mx = [data['pareto_n4'][k]['P_mW'] for k, _, _ in ap4_keys]
    my = [data['pareto_n4'][k]['QoE'] for k, _, _ in ap4_keys]
    ax.plot(mx, my, color='#0072BD', marker='o', markerfacecolor='none',
            markersize=7.6, markeredgewidth=1.6, linestyle='-', linewidth=2.0,
            label='S-MARL')
    for (k, txt, ofs) in ap4_keys:
        pt = data['pareto_n4'][k]
        ax.annotate(txt, (pt['P_mW'], pt['QoE']), xytext=ofs, textcoords='offset points',
                    fontsize=9.2, color='#0072BD')

    all_y4 = sy + my
    ax.set_xscale('log')
    ax.set_xlabel('Transmit power (mW)')
    ax.set_ylabel('QoE')
    ax.set_ylim(min(all_y4) - 0.10, max(all_y4) + 0.12)
    ax.grid(True, linestyle='-', color='#DCDCDC', linewidth=0.75)
    leg = ax.legend(loc='lower right', frameon=True, framealpha=0.92, edgecolor='#CCCCCC')
    leg.get_frame().set_linewidth(0.8)
    save_fig(fig, 'fig11_pareto_n4_k4')

    fig, ax = plt.subplots(figsize=(5.5, 4.1))
    st6 = data['pareto_n6_static']
    sx6 = [st6[k]['P_mW'] for k in p_keys]
    sy6 = [st6[k]['SRS_end'] for k in p_keys]
    ax.plot(sx6, sy6, color='#666666', marker='s', markerfacecolor='none',
            markersize=6.8, markeredgewidth=1.4, linestyle='--', linewidth=1.8,
            label='Static RR')

    ap6_keys = [('smarl_ap10', r'$\alpha_p=10$', (-42, -12)),
                ('smarl_ap5',  r'$\alpha_p=5$',  (8, 4)),
                ('smarl_ap0',  r'$\alpha_p=0$',  (-42, -13))]
    mx6 = [data['pareto_n6'][k]['P_mW'] for k, _, _ in ap6_keys]
    my6 = [data['pareto_n6'][k]['SRS_end'] for k, _, _ in ap6_keys]
    ax.plot(mx6, my6, color='#0072BD', marker='o', markerfacecolor='none',
            markersize=7.6, markeredgewidth=1.6, linestyle='-', linewidth=2.0,
            label='S-MARL')
    for (k, txt, ofs) in ap6_keys:
        pt = data['pareto_n6'][k]
        ax.annotate(txt, (pt['P_mW'], pt['SRS_end']), xytext=ofs, textcoords='offset points',
                    fontsize=9.2, color='#0072BD')

    all_y6 = sy6 + my6
    itd3_k = find_key(data['table_n6'], 'ITD3')
    if itd3_k:
        it = data['table_n6'][itd3_k]
        all_y6.append(it['SRS_end'])
        ax.plot([it['P_mW']], [it['SRS_end']], color='#7E2F8E', marker='D',
                markerfacecolor='none', markersize=7.5, markeredgewidth=1.6,
                linestyle='none', zorder=5, label='ITD3')
        ax.annotate(f"ITD3 ({it['P_mW']:.1f} mW)", (it['P_mW'], it['SRS_end']),
                    xytext=(-44, -20), textcoords='offset points',
                    fontsize=9.0, color='#7E2F8E')

    ax.set_xscale('log')
    ax.set_xlabel('Transmit power (mW)')
    ax.set_ylabel('SRS')
    ax.set_ylim(min(all_y6) - 0.05, max(all_y6) + 0.04)
    ax.grid(True, linestyle='-', color='#DCDCDC', linewidth=0.75)
    leg = ax.legend(loc='lower left', frameon=True, framealpha=0.92, edgecolor='#CCCCCC')
    leg.get_frame().set_linewidth(0.8)
    save_fig(fig, 'fig11_pareto_n6_k2')


def main():
    json_path = os.path.join(ROOT, 'eval_results.json')
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    print("=== 开始导出矢量图 (Fig. 2 ~ Fig. 11) ===", flush=True)

    plot_fig2_training()

    gaps = data['sweep_gap_B3000']['gaps']
    g_res = data['sweep_gap_B3000']['results']
    plot_classic_sweep(gaps, g_res, 'QoE', 'Intra-platoon Gap (m)', 'QoE',
                       'fig3_gap_qoe', ylim=(1.4, 3.65),
                       legend_loc='lower center', legend_ncol=2)
    plot_classic_sweep(gaps, g_res, 'SRS_end', 'Intra-platoon Gap (m)', 'SRS',
                       'fig4_gap_srs', ylim=(0.1, 1.06), legend_loc='lower left')

    dems_k = [d / 1000.0 for d in data['sweep_demand']['demands']]
    d_res = data['sweep_demand']['results']
    plot_classic_sweep(dems_k, d_res, 'QoE', 'Semantic demand size (ksuts)', 'QoE',
                       'fig5_demand_qoe', ylim=(1.35, 3.75),
                       legend_loc='lower center', legend_ncol=2)
    plot_classic_sweep(dems_k, d_res, 'SRS_end', 'Semantic demand size (ksuts)', 'SRS',
                       'fig6_demand_srs', ylim=(-0.05, 1.06), legend_loc='lower left')
    plot_classic_sweep(dems_k, d_res, 'Delay', 'Semantic demand size (ksuts)', 'Delay (ms)',
                       'fig9_demand_delay', ylim=(0, 108), legend_loc='lower right')

    dense_kap = get_dense_kappa_data(data)
    k_vals = dense_kap['kappas']
    k_res = dense_kap['results']
    k_ticks = [5, 10, 15, 20, 25, 30]
    plot_classic_sweep(k_vals, k_res, 'QoE', r'Transform factor $\kappa$', 'QoE',
                       'fig7_kappa_qoe', xticks=k_ticks, ylim=(1.6, 3.75), legend_loc='best')
    plot_classic_sweep(k_vals, k_res, 'SRS_end', r'Transform factor $\kappa$', 'SRS',
                       'fig8_kappa_srs', xticks=k_ticks, ylim=(-0.05, 1.06), legend_loc='lower right')

    plot_fig10_lambda()
    plot_fig11_pareto(data)

    print(f"\n====== 全部 10 张图 (Fig. 2 ~ Fig. 11) 已导出至: {os.path.abspath(FIG_DIR)} ======")


if __name__ == '__main__':
    main()