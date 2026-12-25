import math
import numpy as np
import scipy.io
import config as cfg


class V2VChannels:
    def __init__(self):
        self.h_bs = 1.5
        self.h_ms = 1.5
        self.fc = 2.0  # GHz
        self.decorrelation_distance = 10.0
        self.shadow_std = 3.0

    def get_path_loss(self, pos_a, pos_b):
        d1 = abs(pos_a[0] - pos_b[0])
        d2 = abs(pos_a[1] - pos_b[1])
        d = math.hypot(d1, d2) + 0.001
        d_bp = 4.0 * (self.h_bs - 1.0) * (self.h_ms - 1.0) * self.fc * 1e9 / 3e8

        def pl_los(dist):
            if dist <= 3.0:
                return 22.7 * np.log10(3.0) + 41.0 + 20.0 * np.log10(self.fc / 5.0)
            if dist < d_bp:
                return 22.7 * np.log10(dist) + 41.0 + 20.0 * np.log10(self.fc / 5.0)
            return (40.0 * np.log10(dist) + 9.45
                    - 17.3 * np.log10(self.h_bs) - 17.3 * np.log10(self.h_ms)
                    + 2.7 * np.log10(self.fc / 5.0))

        def pl_nlos(da, db):
            n_j = max(2.8 - 0.0024 * db, 1.84)
            return pl_los(da) + 20.0 - 12.5 * n_j + 10.0 * n_j * np.log10(db) + 3.0 * np.log10(self.fc / 5.0)

        if min(d1, d2) < 7.0:
            return pl_los(d)
        return min(pl_nlos(d1, d2), pl_nlos(d2, d1))

    def get_shadowing(self, delta_distance, shadowing):
        decay = np.exp(-delta_distance / self.decorrelation_distance)
        return decay * shadowing + math.sqrt(1.0 - decay ** 2) * np.random.normal(0.0, self.shadow_std)


class V2IChannels:
    def __init__(self):
        self.h_bs = 25.0
        self.h_ms = 1.5
        self.decorrelation_distance = 50.0
        self.bs_position = [750.0 / 2.0, 1299.0 / 2.0]
        self.shadow_std = 8.0

    def get_path_loss(self, pos_a):
        d1 = abs(pos_a[0] - self.bs_position[0])
        d2 = abs(pos_a[1] - self.bs_position[1])
        dist_2d = math.hypot(d1, d2)
        dist_3d = math.sqrt(dist_2d ** 2 + (self.h_bs - self.h_ms) ** 2) / 1000.0
        return 128.1 + 37.6 * np.log10(dist_3d)

    def get_shadowing(self, delta_distance, shadowing):
        n_veh = len(shadowing)
        decay = np.exp(-delta_distance / self.decorrelation_distance)
        return decay * shadowing + np.sqrt(1.0 - decay ** 2) * np.random.normal(0.0, self.shadow_std, n_veh)


class Vehicle:
    def __init__(self, start_position, start_direction, velocity):
        self.position = list(start_position)
        self.direction = start_direction
        self.velocity = velocity


def decode_marl_actions(raw_actions, n_rb, size_platoon):
    n_pm = size_platoon - 1
    rb_sel = np.clip(np.floor(((raw_actions[:, 0] + 1.0) / 2.0) * n_rb), 0, n_rb - 1).astype(int)
    mode_sel = np.clip(np.floor(((raw_actions[:, 1] + 1.0) / 2.0) * 2.0), 0, 1).astype(int)
    power_dbm = np.round(np.clip(((raw_actions[:, 2] + 1.0) / 2.0) * cfg.MAX_POWER_DBM,
                                 cfg.MIN_POWER_DBM, cfg.MAX_POWER_DBM))
    v2i_len_norm = np.clip((raw_actions[:, 3] + 1.0) / 2.0, 0.0, 0.999)
    rate_norm = np.clip((raw_actions[:, 4:4 + n_pm] + 1.0) / 2.0, 0.0, 1.0)
    inv_u = (1.0 / 20.0) + rate_norm * (1.0 / 5.0 - 1.0 / 20.0)
    v2v_len_idx = np.clip(np.round(1.0 / inv_u) - 1, 4, 19).astype(int)
    return rb_sel, mode_sel, power_dbm, v2i_len_norm, v2v_len_idx


class PlatoonSemanticEnv:
    def __init__(self, n_veh=cfg.N_VEH, size_platoon=cfg.SIZE_PLATOON, n_rb=cfg.DEFAULT_N_RB,
                 gap=cfg.DEFAULT_GAP, v2v_bytes=cfg.DEFAULT_V2V_BYTES,
                 transform_kappa=cfg.DEFAULT_TRANSFORM_KAPPA,
                 lambda_weight=cfg.LAMBDA_WEIGHT, alpha_p=cfg.ALPHA_P, use_semantic=True, enforce_gth=True, randomize_lanes=True):
        self.up_lanes = [i / 2.0 for i in [3.5 / 2, 3.5 / 2 + 3.5, 250 + 3.5 / 2, 250 + 3.5 + 3.5 / 2, 500 + 3.5 / 2, 500 + 3.5 + 3.5 / 2]]
        self.down_lanes = [i / 2.0 for i in [250 - 3.5 - 3.5 / 2, 250 - 3.5 / 2, 500 - 3.5 - 3.5 / 2, 500 - 3.5 / 2, 750 - 3.5 - 3.5 / 2, 750 - 3.5 / 2]]
        self.left_lanes = [i / 2.0 for i in [3.5 / 2, 3.5 / 2 + 3.5, 433 + 3.5 / 2, 433 + 3.5 + 3.5 / 2, 866 + 3.5 / 2, 866 + 3.5 + 3.5 / 2]]
        self.right_lanes = [i / 2.0 for i in [433 - 3.5 - 3.5 / 2, 433 - 3.5 / 2, 866 - 3.5 - 3.5 / 2, 866 - 3.5 / 2, 1299 - 3.5 - 3.5 / 2, 1299 - 3.5 / 2]]
        self.width = 750.0 / 2.0
        self.height = 1298.0 / 2.0

        self.n_veh = n_veh
        self.size_platoon = size_platoon
        self.n_platoon = n_veh // size_platoon
        self.n_rb = n_rb
        self.gap = float(gap)
        self.change_direction_prob = 0.4

        self.sig2_db = -114.0
        self.sig2 = 10.0 ** (self.sig2_db / 10.0)
        self.bs_ant_gain = 8.0
        self.bs_noise_figure = 5.0
        self.veh_ant_gain = 3.0
        self.veh_noise_figure = 9.0

        self.time_fast = cfg.TIME_FAST
        self.time_slow = cfg.TIME_SLOW
        self.n_steps = cfg.N_STEPS_PER_EPISODE
        self.bandwidth = cfg.BANDWIDTH

        self.v2v_bytes = float(v2v_bytes)
        self.transform_kappa = float(transform_kappa)
        self.v2v_demand_size_semantic = (self.v2v_bytes * 8.0) / self.transform_kappa
        self.lambda_weight = float(lambda_weight)
        self.use_semantic = use_semantic
        self.enforce_gth = enforce_gth
        self.g_th = cfg.G_TH

        self.v2v_ch = V2VChannels()
        self.v2i_ch = V2IChannels()

        self.single_table = scipy.io.loadmat('my_sem_table.mat')['sem_table']
        self.bi_table = scipy.io.loadmat('VQA_table.mat')['VQA_table']
        self.symbol_text = [2, 4, 6, 8, 10]
        self.symbol_image = [394, 788, 1576, 2364, 3152]
        self.sinr_grid = np.array([-10.0, -5.0, 0.0, 5.0, 10.0, 15.0, 20.0])

        self.vehicles = []
        self.v2v_demand_semantic = np.full(self.n_platoon, self.v2v_demand_size_semantic, dtype=np.float64)
        self.active_links = np.ones(self.n_platoon, dtype=bool)
        self.v2v_completed = np.zeros(self.n_platoon, dtype=bool)
        self.alpha_p = float(alpha_p)
        self.cur_step = 0
        self.interference_per_rb_db = np.full((self.n_platoon, self.n_rb), self.sig2_db, dtype=np.float64)
        self.prev_rb = np.zeros((self.n_platoon, self.n_rb), dtype=np.float32)
        self.randomize_lanes = randomize_lanes
        self.reset_topology_and_channels()


    def set_traffic_params(self, gap=None, v2v_bytes=None, transform_kappa=None):
        if gap is not None:
            self.gap = float(gap)
        if v2v_bytes is not None:
            self.v2v_bytes = float(v2v_bytes)
        if transform_kappa is not None:
            self.transform_kappa = float(transform_kappa)
        self.v2v_demand_size_semantic = (self.v2v_bytes * 8.0) / self.transform_kappa

    def _add_platoon(self, start_pos, direction, velocity):
        for i in range(self.size_platoon):
            offset = i * self.gap
            if direction == 'u':
                pos = [start_pos[0], start_pos[1] - offset]
            elif direction == 'd':
                pos = [start_pos[0], start_pos[1] + offset]
            elif direction == 'l':
                pos = [start_pos[0] + offset, start_pos[1]]
            else:
                pos = [start_pos[0] - offset, start_pos[1]]
            self.vehicles.append(Vehicle(pos, direction, velocity))

    def reset_topology_and_channels(self):
        self.vehicles = []
        perm = np.random.permutation(self.n_platoon) if self.randomize_lanes else np.arange(self.n_platoon)
        for i in range(self.n_platoon):
            slot = int(perm[i])
            ind = 2 if slot < 4 else 4
            vel = np.random.randint(10, 15)
            mod = slot % 4
            if mod == 0:
                self._add_platoon([self.down_lanes[ind], np.random.randint(0, int(self.height))], 'd', vel)
            elif mod == 1:
                self._add_platoon([self.up_lanes[ind], np.random.randint(0, int(self.height))], 'u', vel)
            elif mod == 2:
                self._add_platoon([np.random.randint(0, int(self.width)), self.left_lanes[ind]], 'l', vel)
            else:
                self._add_platoon([np.random.randint(0, int(self.width)), self.right_lanes[ind]], 'r', vel)

        self.v2v_shadowing = np.random.normal(0.0, 3.0, [self.n_veh, self.n_veh])
        self.v2i_shadowing = np.random.normal(0.0, 8.0, self.n_veh)
        self.delta_distance = np.asarray([v.velocity * self.time_slow for v in self.vehicles])
        self.renew_slow_channels()
        self.renew_fast_fading()

    def renew_positions(self):
        for i in range(self.n_veh):
            delta = self.vehicles[i].velocity * self.time_slow
            changed = False
            d = self.vehicles[i].direction
            pos = self.vehicles[i].position

            if d == 'u':
                if i % self.size_platoon == 0:
                    for lane in self.left_lanes:
                        if pos[1] <= lane <= pos[1] + delta and np.random.rand() < self.change_direction_prob:
                            self.vehicles[i].position = [pos[0] - (delta - (lane - pos[1])), lane]
                            self.vehicles[i].direction = 'l'
                            changed = True
                            break
                    if not changed:
                        for lane in self.right_lanes:
                            if pos[1] <= lane <= pos[1] + delta and np.random.rand() < self.change_direction_prob:
                                self.vehicles[i].position = [pos[0] + (delta + (lane - pos[1])), lane]
                                self.vehicles[i].direction = 'r'
                                changed = True
                                break
                    if not changed:
                        self.vehicles[i].position[1] += delta
                else:
                    leader = self.vehicles[(i // self.size_platoon) * self.size_platoon]
                    if d == leader.direction:
                        self.vehicles[i].position[1] += delta
                    else:
                        self.vehicles[i].direction = leader.direction
                        sign = -1.0 if leader.direction == 'r' else 1.0
                        self.vehicles[i].position = [leader.position[0] + sign * (i % self.size_platoon) * self.gap, leader.position[1]]

            elif d == 'd':
                if i % self.size_platoon == 0:
                    for lane in self.left_lanes:
                        if pos[1] >= lane >= pos[1] - delta and np.random.rand() < self.change_direction_prob:
                            self.vehicles[i].position = [pos[0] - (delta - (pos[1] - lane)), lane]
                            self.vehicles[i].direction = 'l'
                            changed = True
                            break
                    if not changed:
                        for lane in self.right_lanes:
                            if pos[1] >= lane >= pos[1] - delta and np.random.rand() < self.change_direction_prob:
                                self.vehicles[i].position = [pos[0] + (delta + (pos[1] - lane)), lane]
                                self.vehicles[i].direction = 'r'
                                changed = True
                                break
                    if not changed:
                        self.vehicles[i].position[1] -= delta
                else:
                    leader = self.vehicles[(i // self.size_platoon) * self.size_platoon]
                    if d == leader.direction:
                        self.vehicles[i].position[1] -= delta
                    else:
                        self.vehicles[i].direction = leader.direction
                        sign = -1.0 if leader.direction == 'r' else 1.0
                        self.vehicles[i].position = [leader.position[0] + sign * (i % self.size_platoon) * self.gap, leader.position[1]]

            elif d == 'r':
                if i % self.size_platoon == 0:
                    for lane in self.up_lanes:
                        if pos[0] <= lane <= pos[0] + delta and np.random.rand() < self.change_direction_prob:
                            self.vehicles[i].position = [lane, pos[1] + (delta - (lane - pos[0]))]
                            self.vehicles[i].direction = 'u'
                            changed = True
                            break
                    if not changed:
                        for lane in self.down_lanes:
                            if pos[0] <= lane <= pos[0] + delta and np.random.rand() < self.change_direction_prob:
                                self.vehicles[i].position = [lane, pos[1] - (delta - (lane - pos[0]))]
                                self.vehicles[i].direction = 'd'
                                changed = True
                                break
                    if not changed:
                        self.vehicles[i].position[0] += delta
                else:
                    leader = self.vehicles[(i // self.size_platoon) * self.size_platoon]
                    if d == leader.direction:
                        self.vehicles[i].position[0] += delta
                    else:
                        self.vehicles[i].direction = leader.direction
                        sign = -1.0 if leader.direction == 'u' else 1.0
                        self.vehicles[i].position = [leader.position[0], leader.position[1] + sign * (i % self.size_platoon) * self.gap]

            elif d == 'l':
                if i % self.size_platoon == 0:
                    for lane in self.up_lanes:
                        if pos[0] >= lane >= pos[0] - delta and np.random.rand() < self.change_direction_prob:
                            self.vehicles[i].position = [lane, pos[1] + (delta - (pos[0] - lane))]
                            self.vehicles[i].direction = 'u'
                            changed = True
                            break
                    if not changed:
                        for lane in self.down_lanes:
                            if pos[0] >= lane >= pos[0] - delta and np.random.rand() < self.change_direction_prob:
                                self.vehicles[i].position = [lane, pos[1] - (delta - (pos[0] - lane))]
                                self.vehicles[i].direction = 'd'
                                changed = True
                                break
                    if not changed:
                        self.vehicles[i].position[0] -= delta
                else:
                    leader = self.vehicles[(i // self.size_platoon) * self.size_platoon]
                    if d == leader.direction:
                        self.vehicles[i].position[0] -= delta
                    else:
                        self.vehicles[i].direction = leader.direction
                        sign = -1.0 if leader.direction == 'u' else 1.0
                        self.vehicles[i].position = [leader.position[0], leader.position[1] + sign * (i % self.size_platoon) * self.gap]

            if i % self.size_platoon == 0:
                p = self.vehicles[i].position
                if p[0] < 0 or p[1] < 0 or p[0] > self.width or p[1] > self.height:
                    cur_d = self.vehicles[i].direction
                    if cur_d == 'u':
                        self.vehicles[i].direction = 'r'
                        self.vehicles[i].position = [p[0], self.right_lanes[-1]]
                    elif cur_d == 'd':
                        self.vehicles[i].direction = 'l'
                        self.vehicles[i].position = [p[0], self.left_lanes[0]]
                    elif cur_d == 'l':
                        self.vehicles[i].direction = 'u'
                        self.vehicles[i].position = [self.up_lanes[0], p[1]]
                    elif cur_d == 'r':
                        self.vehicles[i].direction = 'd'
                        self.vehicles[i].position = [self.down_lanes[-1], p[1]]

    def renew_slow_channels(self):
        v2v_pl = np.zeros((self.n_veh, self.n_veh)) + 50.0 * np.identity(self.n_veh)
        v2i_pl = np.zeros(self.n_veh)
        for i in range(self.n_veh):
            for j in range(i + 1, self.n_veh):
                self.v2v_shadowing[j, i] = self.v2v_shadowing[i, j] = self.v2v_ch.get_shadowing(
                    self.delta_distance[i] + self.delta_distance[j], self.v2v_shadowing[i, j]
                )
                v2v_pl[j, i] = v2v_pl[i, j] = self.v2v_ch.get_path_loss(
                    self.vehicles[i].position, self.vehicles[j].position
                )
        self.v2v_channels_abs = v2v_pl + self.v2v_shadowing

        self.v2i_shadowing = self.v2i_ch.get_shadowing(self.delta_distance, self.v2i_shadowing)
        for i in range(self.n_veh):
            v2i_pl[i] = self.v2i_ch.get_path_loss(self.vehicles[i].position)
        self.v2i_channels_abs = v2i_pl + self.v2i_shadowing

    def renew_fast_fading(self):
        ray_v2v = np.abs(
            np.random.normal(0.0, 1.0, (self.n_veh, self.n_veh, self.n_rb)) +
            1j * np.random.normal(0.0, 1.0, (self.n_veh, self.n_veh, self.n_rb))
        ) / math.sqrt(2.0)
        self.v2v_fast = self.v2v_channels_abs[:, :, None] - 20.0 * np.log10(np.maximum(ray_v2v, 1e-12))

        ray_v2i = np.abs(
            np.random.normal(0.0, 1.0, (self.n_veh, self.n_rb)) +
            1j * np.random.normal(0.0, 1.0, (self.n_veh, self.n_rb))
        ) / math.sqrt(2.0)
        self.v2i_fast = self.v2i_channels_abs[:, None] - 20.0 * np.log10(np.maximum(ray_v2i, 1e-12))

    def reset_episode(self, alpha_p=None, new_topology=False, gap=None, v2v_bytes=None, transform_kappa=None):
        self.set_traffic_params(gap=gap, v2v_bytes=v2v_bytes, transform_kappa=transform_kappa)
        if new_topology:
            self.reset_topology_and_channels()
        self.v2v_demand_semantic = np.full(self.n_platoon, self.v2v_demand_size_semantic, dtype=np.float64)
        self.active_links = np.ones(self.n_platoon, dtype=bool)
        self.v2v_completed = np.zeros(self.n_platoon, dtype=bool)
        if alpha_p is not None:
            self.alpha_p = float(alpha_p)
        self.cur_step = 0
        self.interference_per_rb_db = np.full((self.n_platoon, self.n_rb), self.sig2_db, dtype=np.float64)
        self.prev_rb = np.zeros((self.n_platoon, self.n_rb), dtype=np.float32)
        return self.get_all_states()

    def get_state(self, idx):
        pl_idx = idx * self.size_platoon
        pm_indices = pl_idx + 1 + np.arange(self.size_platoon - 1)

        v2i_abs = (self.v2i_channels_abs[pl_idx] - 60.0) / 60.0
        v2v_abs = (self.v2v_channels_abs[pl_idx, pm_indices] - 60.0) / 60.0
        v2i_fast = (self.v2i_fast[pl_idx, :] - self.v2i_channels_abs[pl_idx] + 10.0) / 35.0
        v2v_fast = (self.v2v_fast[pl_idx, pm_indices, :] - self.v2v_channels_abs[pl_idx, pm_indices][:, None] + 10.0) / 35.0
        inter_norm = (-self.interference_per_rb_db[idx, :] - 60.0) / 60.0
        load_rem = np.asarray([self.v2v_demand_semantic[idx] / self.v2v_demand_size_semantic])
        active_flag = np.asarray([1.0 if self.v2v_demand_semantic[idx] > 0.0 else 0.0])
        time_rem = np.asarray([max(0.0, (self.n_steps - self.cur_step) / self.n_steps)])

        return np.concatenate((
            np.reshape(v2i_abs, -1),
            np.reshape(v2i_fast, -1),
            np.reshape(v2v_abs, -1),
            np.reshape(v2v_fast, -1),
            np.reshape(inter_norm, -1),
            load_rem,
            active_flag,
            time_rem,
            self.prev_rb[idx]
        ), axis=0).astype(np.float32)

    def get_all_states(self):
        return [self.get_state(i) for i in range(self.n_platoon)]

    def _sinr_to_idx(self, sinr_db_arr):
        diff = np.abs(sinr_db_arr[..., None] - self.sinr_grid)
        return np.argmin(diff, axis=-1)

    def step(self, rb_sel, mode_sel, power_dbm, v2i_len_norm, v2v_len_idx):
        n_p = self.n_platoon
        n_pm = self.size_platoon - 1

        v2v_has_data = self.v2v_demand_semantic > 0.0

        v2i_sig = np.zeros(n_p)
        v2i_int = np.zeros(n_p)
        v2v_sig = np.zeros((n_p, n_pm))
        v2v_int = np.zeros((n_p, n_pm))

        # 物理层信号与同频干扰
        for j in range(n_p):
            rb_j = rb_sel[j]
            pl_j = j * self.size_platoon
            if mode_sel[j] == 0:  # V2I
                v2i_sig[j] = 10.0 ** ((power_dbm[j] - self.v2i_fast[pl_j, rb_j]
                                       + self.veh_ant_gain + self.bs_ant_gain - self.bs_noise_figure) / 10.0)
                for k in range(n_p):
                    if k != j and rb_sel[k] == rb_j and (mode_sel[k] == 0 or v2v_has_data[k]):
                        pl_k = k * self.size_platoon
                        v2i_int[j] += 10.0 ** ((power_dbm[k] - self.v2i_fast[pl_k, rb_j]
                                                + self.veh_ant_gain + self.bs_ant_gain - self.bs_noise_figure) / 10.0)
            elif v2v_has_data[j]:  # V2V 且队列非空
                for l in range(n_pm):
                    rx_veh = pl_j + (l + 1)
                    v2v_sig[j, l] = 10.0 ** ((power_dbm[j] - self.v2v_fast[pl_j, rx_veh, rb_j]
                                              + 2.0 * self.veh_ant_gain - self.veh_noise_figure) / 10.0)
                    for k in range(n_p):
                        if k != j and rb_sel[k] == rb_j and (mode_sel[k] == 0 or v2v_has_data[k]):
                            pl_k = k * self.size_platoon
                            v2v_int[j, l] += 10.0 ** ((power_dbm[k] - self.v2v_fast[pl_k, rx_veh, rb_j]
                                                       + 2.0 * self.veh_ant_gain - self.veh_noise_figure) / 10.0)

        for j in range(n_p):
            pl_j = j * self.size_platoon
            for rb in range(self.n_rb):
                inter_lin = 0.0
                for k in range(n_p):
                    if k != j and rb_sel[k] == rb and (mode_sel[k] == 0 or v2v_has_data[k]):
                        pl_k = k * self.size_platoon
                        inter_lin += 10.0 ** ((power_dbm[k] - self.v2v_fast[pl_k, pl_j, rb]
                                               + 2.0 * self.veh_ant_gain - self.veh_noise_figure) / 10.0)
                self.interference_per_rb_db[j, rb] = 10.0 * np.log10(inter_lin + self.sig2)

        v2i_sinr_lin = np.maximum(v2i_sig / (v2i_int + self.sig2), 1e-12)
        v2v_sinr_lin = np.maximum(v2v_sig / (v2v_int + self.sig2), 1e-12)
        v2i_sinr_db = np.clip(10.0 * np.log10(v2i_sinr_lin), -10.0, 20.0)
        v2v_sinr_db = np.clip(10.0 * np.log10(v2v_sinr_lin), -10.0, 20.0)

        # 随机QoE偏好参数
        w = cfg.QOE_WEIGHT_W
        phi_s = 50.0 + 20.0 * np.random.rand(n_p)
        beta_s = np.random.normal(0.2, 0.05, n_p)
        phi_img = 80.0 + 20.0 * np.random.rand(n_p)
        beta_img = np.random.normal(0.1, 0.02, n_p)
        si = 0.30 + 0.20 * np.random.rand(n_p)
        lamda = np.random.normal(5.0, 0.5, n_p)

        qoe = np.zeros(n_p)
        eff_v2v_rate_sem = np.zeros((n_p, n_pm))
        gth_pass_cnt = 0
        gth_total_cnt = 0

        if self.use_semantic:
            v2i_sinr_idx = self._sinr_to_idx(v2i_sinr_db)
            v2v_sinr_idx = self._sinr_to_idx(v2v_sinr_db)

            # V2V 语义传输
            for i in range(n_p):
                if mode_sel[i] == 1 and v2v_has_data[i]:
                    qoe_sum = 0.0
                    for j in range(n_pm):
                        sim = self.single_table[v2v_len_idx[i, j], v2v_sinr_idx[i, j]]
                        rate = 4.0 / ((v2v_len_idx[i, j] + 1.0) / self.bandwidth)  # suts/s
                        score_r = 1.0 / (1.0 + np.exp(beta_s[i] * (phi_s[i] - rate / 1000.0)))
                        score_a = 1.0 / (1.0 + np.exp(lamda[i] * (si[i] - sim)))
                        qoe_sum += w * score_r + (1.0 - w) * score_a

                        # 约束 (22h)
                        gth_total_cnt += 1
                        if self.enforce_gth:
                            dec_rel = 1.0 / (1.0 + np.exp(20.0 * (0.25 - sim)))
                            eff_v2v_rate_sem[i, j] = rate * dec_rel
                            if sim >= 0.25:
                                gth_pass_cnt += 1
                        else:
                            eff_v2v_rate_sem[i, j] = rate
                            gth_pass_cnt += 1
                    qoe[i] = qoe_sum / n_pm

            # V2I语义传输
            v2i_agents = np.where(mode_sel == 0)[0]
            n_v2i = len(v2i_agents)
            pair_count = (n_v2i // 2) * 2
            for p_idx in range(0, pair_count, 2):
                a0, a1 = v2i_agents[p_idx], v2i_agents[p_idx + 1]
                l0 = int(np.clip(v2i_len_norm[a0] * 5, 0, 4))
                l1 = int(np.clip(v2i_len_norm[a1] * 5, 0, 4))
                sim_mm = self.bi_table[l0, l1][v2i_sinr_idx[a0], v2i_sinr_idx[a1]]

                r0 = 2.0 / (self.symbol_text[l0] / self.bandwidth)
                r1 = (4.0 * 197.0) / (self.symbol_image[l1] / self.bandwidth)
                qoe[a0] = (w / (1.0 + np.exp(beta_s[a0] * (phi_s[a0] - r0 / 1000.0))) +
                           (1.0 - w) / (1.0 + np.exp(lamda[a0] * (si[a0] - sim_mm))))
                qoe[a1] = (w / (1.0 + np.exp(beta_img[a1] * (phi_img[a1] - r1 / 1000.0))) +
                           (1.0 - w) / (1.0 + np.exp(lamda[a1] * (si[a1] - sim_mm))))

            if n_v2i % 2 == 1:
                a_last = v2i_agents[-1]
                l_last = int(np.clip(4 + np.floor(v2i_len_norm[a_last] * 16.0), 4, 19))
                sim_sm = self.single_table[l_last, v2i_sinr_idx[a_last]]
                r_last = 4.0 / ((l_last + 1.0) / self.bandwidth)
                qoe[a_last] = (w / (1.0 + np.exp(beta_s[a_last] * (phi_s[a_last] - r_last / 1000.0))) +
                               (1.0 - w) / (1.0 + np.exp(lamda[a_last] * (si[a_last] - sim_sm))))
        else:
            for i in range(n_p):
                if mode_sel[i] == 1:
                    if v2v_has_data[i]:
                        qoe_sum = 0.0
                        for j in range(n_pm):
                            se_v2v = min(0.6 * np.log2(1.0 + v2v_sinr_lin[i, j]), 4.4)
                            bit_rate = self.bandwidth * se_v2v
                            equiv_sem_rate = bit_rate / self.transform_kappa
                            eff_v2v_rate_sem[i, j] = equiv_sem_rate
                            score_r = 1.0 / (1.0 + np.exp(beta_s[i] * (phi_s[i] - equiv_sem_rate / 1000.0)))
                            score_a = 1.0 / (1.0 + np.exp(lamda[i] * (si[i] - 1.0)))
                            qoe_sum += w * score_r + (1.0 - w) * score_a
                        qoe[i] = qoe_sum / n_pm
                else:
                    se_v2i = min(0.6 * np.log2(1.0 + v2i_sinr_lin[i]), 4.4)
                    bit_rate = self.bandwidth * se_v2i
                    equiv_sem_rate = bit_rate / self.transform_kappa
                    score_r = 1.0 / (1.0 + np.exp(beta_s[i] * (phi_s[i] - equiv_sem_rate / 1000.0)))
                    score_a = 1.0 / (1.0 + np.exp(lamda[i] * (si[i] - 1.0)))
                    qoe[i] = w * score_r + (1.0 - w) * score_a

        # 更新剩余语义负载与奖励
        intra_delivered = (eff_v2v_rate_sem * self.time_fast).min(axis=1)
        self.v2v_demand_semantic = np.maximum(0.0, self.v2v_demand_semantic - intra_delivered)
        self.active_links = self.v2v_demand_semantic > 0.0
        v2v_success = 1.0 - float(np.mean(self.active_links))

        # 实际发射功耗
        tx_active = (mode_sel == 0) | v2v_has_data
        tx_power_w = np.where(tx_active, (10.0 ** (power_dbm / 10.0)) / 1000.0, 0.0)
        p_max_w = (10.0 ** (cfg.MAX_POWER_DBM / 10.0)) / 1000.0

        local_rewards = (-self.lambda_weight * (self.v2v_demand_semantic / self.v2v_demand_size_semantic)
                         + cfg.QOE_REWARD_SCALE * qoe
                         - self.alpha_p * (tx_power_w / p_max_w))

        just_finished = (~self.v2v_completed) & (self.v2v_demand_semantic <= 0.0)
        self.v2v_completed |= just_finished
        local_rewards = local_rewards + self.lambda_weight * just_finished.astype(np.float64)
        if self.cur_step == self.n_steps - 1:
            local_rewards = local_rewards - self.lambda_weight * (~self.v2v_completed).astype(np.float64)

        global_reward = float(np.mean(local_rewards))

        self.cur_step += 1
        self.renew_fast_fading()
        self.prev_rb = np.zeros((self.n_platoon, self.n_rb), dtype=np.float32)
        self.prev_rb[np.arange(n_p), rb_sel] = 1.0
        next_states = self.get_all_states()

        info = {
            'QoE': float(np.sum(qoe)),
            'SRS': v2v_success,
            'demand_rem': self.v2v_demand_semantic.copy(),
            'gth_pass_rate': (gth_pass_cnt / gth_total_cnt) if gth_total_cnt > 0 else 1.0,
            'P_mW': float(np.mean(tx_power_w) * 1000.0),
        }
        return next_states, local_rewards, global_reward, info