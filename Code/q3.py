"""
2019 CUMCM A题 第三问：双喷油嘴 + 减压阀 完整仿真
=================================================
单文件独立运行。包含:
  Q3a: 双喷油嘴 (ω=0.054866, Δt=45ms)
  Q3b: 双喷油嘴 + 减压阀 (ω=0.0782, Δt=46ms, P_th=100.8)
输出: result_q3a.xlsx, result_q3b.xlsx
"""

import os
import re
import time as time_module

import numpy as np
import openpyxl
from numba import njit
from scipy.interpolate import CubicSpline, PchipInterpolator

BASE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Data")
OUTPUT_DIR = os.path.join(os.path.dirname(BASE_DIR), "outputs", "q3")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Section 1: 全局物理参数


# 几何参数 (mm)
D_TUBE = 10.0
V_TUBE = np.pi * (D_TUBE / 2) ** 2 * 500.0
D_VALVE_A = 1.4
A_VALVE = np.pi * (D_VALVE_A / 2) ** 2
D_PLUNGER = 5.0
S_P = np.pi * (D_PLUNGER / 2) ** 2
V0_CAV = 20.0
A_HOLE = np.pi * (1.4 / 2) ** 2

# 针阀参数
D_NEEDLE = 2.5
SIN9 = np.sin(np.deg2rad(9.0))
COS9 = np.cos(np.deg2rad(9.0))
TAU_INJ_END = 2.45

# 流量参数
C = 0.85
P_REF = 100.0
RHO_REF = 0.850
P_LOW = 0.5

# 凸轮参数
PHI0 = 3.0 * np.pi / 2.0

# 仿真参数
DT_BASE = 0.0001
DT_MIN = 0.00001
T_TOTAL_FINAL = 20000.0
T_STEADY_START = 2000.0
RECORD_INTERVAL = 10.0
TAU_SUCTION = 1.0

# Q3 特有参数
S_D = A_VALVE
P_TH_DELTA = 0.5
J_MEAN_PENALTY = 0.5

# Section 2: 附件数据加载


def load_cam_profile(filepath):
    wb = openpyxl.load_workbook(filepath, read_only=True)
    ws = wb.active
    theta_list, r_list = [], []
    for row in ws.iter_rows(min_row=2, max_row=ws.max_row, values_only=True):
        if row[0] is not None and row[1] is not None:
            theta_list.append(float(row[0]))
            r_list.append(float(row[1]))
    wb.close()
    theta_raw = np.array(theta_list)
    r_raw = np.array(r_list)
    theta_ext = np.append(theta_raw, 2.0 * np.pi)
    r_ext = np.append(r_raw, r_raw[0])
    r_spline = CubicSpline(theta_ext, r_ext, bc_type="periodic")
    print(f"  凸轮: {len(theta_raw)}点, r∈[{r_raw.min():.4f}, {r_raw.max():.4f}]mm")
    return theta_ext, r_ext, r_spline


def load_needle_valve_data(filepath):
    wb = openpyxl.load_workbook(filepath, read_only=True)
    ws = wb.active
    t_list, h_list = [], []
    markers = []
    for row in ws.iter_rows(min_row=2, max_row=ws.max_row, values_only=True):
        if row[0] is not None and row[1] is not None:
            try:
                t_list.append(float(row[0]))
                h_list.append(float(row[1]))
            except (ValueError, TypeError):
                s = str(row[0])
                nums = re.findall(r"[\d.]+", s)
                if len(nums) >= 2:
                    markers.append((float(nums[0]), float(nums[1]), float(row[1])))
        if len(row) >= 5 and row[3] is not None and row[4] is not None:
            try:
                t_list.append(float(row[3]))
                h_list.append(float(row[4]))
            except (ValueError, TypeError):
                s = str(row[3])
                nums = re.findall(r"[\d.]+", s)
                if len(nums) >= 2:
                    markers.append((float(nums[0]), float(nums[1]), float(row[4])))
    wb.close()
    for t_start, t_end, h_val in markers:
        t_list.extend([t_start, t_end])
        h_list.extend([h_val, h_val])
    order = np.argsort(t_list)
    t_raw = np.array([t_list[i] for i in order])
    h_raw = np.array([h_list[i] for i in order])
    _, unique_idx = np.unique(t_raw, return_index=True)
    t_raw = t_raw[unique_idx]
    h_raw = h_raw[unique_idx]
    h_pchip = PchipInterpolator(t_raw, h_raw)
    print(
        f"  针阀: {len(t_raw)}点, t∈[{t_raw[0]:.2f},{t_raw[-1]:.2f}]ms, h_max={h_raw.max():.2f}mm"
    )
    return t_raw, h_raw, h_pchip


def load_elastic_modulus(filepath):
    wb = openpyxl.load_workbook(filepath, read_only=True)
    ws = wb.active
    P_list, E_list = [], []
    for row in ws.iter_rows(min_row=2, max_row=ws.max_row, values_only=True):
        if row[0] is not None and row[1] is not None:
            P_list.append(float(row[0]))
            E_list.append(float(row[1]))
    wb.close()
    P_data = np.array(P_list)
    E_data = np.array(E_list)
    print(f"  弹性模量: {len(P_data)}点, P∈[{P_data[0]:.1f},{P_data[-1]:.1f}]MPa")
    return P_data, E_data


# Section 3: 燃油物性


def build_rho_p_mapping(P_data, E_data, grid_step=0.01):
    n = len(P_data)
    idx_100 = np.argmin(np.abs(P_data - P_REF))
    rho_coarse = np.zeros(n)
    rho_coarse[idx_100] = RHO_REF
    for i in range(idx_100, n - 1):
        dP = P_data[i + 1] - P_data[i]
        k_i = (E_data[i + 1] - E_data[i]) / dP
        if abs(k_i) < 1e-12:
            rho_coarse[i + 1] = rho_coarse[i] * np.exp(dP / E_data[i])
        else:
            rho_coarse[i + 1] = rho_coarse[i] * (E_data[i + 1] / E_data[i]) ** (1.0 / k_i)
    for i in range(idx_100, 0, -1):
        dP = P_data[i] - P_data[i - 1]
        k_i = (E_data[i] - E_data[i - 1]) / dP
        if abs(k_i) < 1e-12:
            rho_coarse[i - 1] = rho_coarse[i] * np.exp(-dP / E_data[i])
        else:
            rho_coarse[i - 1] = rho_coarse[i] / (E_data[i] / E_data[i - 1]) ** (1.0 / k_i)
    P_fine = np.arange(0.0, P_data[-1] + grid_step / 2, grid_step)
    rho_fine = np.interp(P_fine, P_data, rho_coarse)
    rho_low = float(np.interp(P_LOW, P_fine, rho_fine))
    print(f"  燃料: P网格{len(P_fine)}点, rho(100)={RHO_REF:.4f}, rho(0.5)={rho_low:.4f}")
    return P_fine, rho_fine, rho_low


# Section 4: 预计算


def build_injector_table(t_raw, h_raw, h_pchip):
    n = int(100.0 / 0.001) + 1
    t_fine = np.linspace(0.0, 100.0, n)
    a_fine = np.zeros(n)
    for i, tau in enumerate(t_fine):
        if tau >= TAU_INJ_END:
            a_fine[i] = 0.0
        else:
            h = float(h_pchip(tau))
            if h <= 0.0:
                a_fine[i] = 0.0
            else:
                A_seat = np.pi * h * SIN9 * (D_NEEDLE + h * SIN9 * COS9)
                a_fine[i] = min(A_seat, A_HOLE)
    inv_dt = 1.0 / 0.001
    print(f"  喷油器: {n}点, A_eff_max={a_fine.max():.4f}mm^2")
    return t_fine, a_fine, inv_dt


def precompute_cam_lift(r_spline, n_phi=360000):
    t0 = time_module.time()
    n_coarse = 3600
    n_fine = 36000
    phi_grid = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    dphi = phi_grid[1] - phi_grid[0]
    inv_dphi = 1.0 / dphi
    alpha_coarse = np.linspace(0.0, 2.0 * np.pi, n_coarse, endpoint=False)
    alpha_fine = np.linspace(0.0, 2.0 * np.pi, n_fine, endpoint=False)
    r_coarse = r_spline(alpha_coarse)
    sin_a_c = np.sin(alpha_coarse)
    cos_a_c = np.cos(alpha_coarse)
    r_fine_all = r_spline(alpha_fine)
    window_half = 0.0175
    y_cam = np.zeros(n_phi)
    for i, phi in enumerate(phi_grid):
        cos_phi = np.cos(phi)
        sin_phi = np.sin(phi)
        y_coarse = r_coarse * (sin_a_c * cos_phi + cos_a_c * sin_phi)
        idx_best = np.argmax(y_coarse)
        alpha_best_coarse = alpha_coarse[idx_best]
        diff = np.abs(alpha_fine - alpha_best_coarse)
        diff = np.minimum(diff, 2.0 * np.pi - diff)
        mask = diff <= window_half
        if np.sum(mask) == 0:
            y_cam[i] = np.max(r_fine_all * np.sin(alpha_fine + phi))
        else:
            y_cam[i] = np.max(r_fine_all[mask] * np.sin(alpha_fine[mask] + phi))
        if (i + 1) % 60000 == 0:
            pct = (i + 1) / n_phi * 100
            eta = (time_module.time() - t0) / (i + 1) * (n_phi - i - 1)
            print(f"    凸轮预计算: {pct:.0f}% ({i + 1}/{n_phi}), 剩余约{eta:.0f}s")
    y_max = np.max(y_cam)
    dy_cam = np.zeros(n_phi)
    dy_cam[1:-1] = (y_cam[2:] - y_cam[:-2]) / (2.0 * dphi)
    dy_cam[0] = (y_cam[1] - y_cam[-1]) / (2.0 * dphi)
    dy_cam[-1] = (y_cam[0] - y_cam[-2]) / (2.0 * dphi)
    elapsed = time_module.time() - t0
    print(f"  凸轮预计算: {n_phi}点, y_max={y_max:.4f}mm, 耗时{elapsed:.1f}s")
    return phi_grid, y_cam, dy_cam, y_max, inv_dphi


def save_precomputed(
    phi_grid, y_cam, dy_cam, y_max, inv_dphi, t_inj, a_inj, inv_dt_inj, cam_path, inj_path
):
    np.savez_compressed(
        cam_path,
        phi_grid=phi_grid,
        y_cam=y_cam,
        dy_cam=dy_cam,
        y_max=np.array([y_max]),
        inv_dphi=np.array([inv_dphi]),
    )
    np.savez_compressed(inj_path, t_inj=t_inj, a_inj=a_inj, inv_dt_inj=np.array([inv_dt_inj]))
    print(
        f"  缓存已保存: cam={os.path.getsize(cam_path) / 1024:.0f}KB, inj={os.path.getsize(inj_path) / 1024:.0f}KB"
    )


def load_precomputed(cam_path, inj_path):
    cam = np.load(cam_path)
    inj = np.load(inj_path)
    return (
        cam["phi_grid"],
        cam["y_cam"],
        cam["dy_cam"],
        float(cam["y_max"][0]),
        float(cam["inv_dphi"][0]),
        inj["t_inj"],
        inj["a_inj"],
        float(inj["inv_dt_inj"][0]),
    )


# Section 5: Numba JIT 仿真引擎


@njit(cache=True, inline="always")
def fast_interp_uniform(x, x0, dx_inv, y_arr):
    idx = int((x - x0) * dx_inv)
    n = len(y_arr)
    if idx < 0:
        idx = 0
    if idx >= n - 1:
        idx = n - 2
    frac = (x - x0) * dx_inv - idx
    return y_arr[idx] + frac * (y_arr[idx + 1] - y_arr[idx])


@njit(cache=True, inline="always")
def rho_to_P(rho, rho_grid, P_grid):
    return np.interp(rho, rho_grid, P_grid)


@njit(cache=True, inline="always")
def P_to_rho(P, P_grid, rho_grid, dP_inv, n_grid):
    P_min = P_grid[0]
    P_max = P_grid[-1]
    if P <= P_min:
        return rho_grid[0]
    if P >= P_max:
        return rho_grid[-1]
    idx = int((P - P_min) * dP_inv)
    if idx >= n_grid - 1:
        idx = n_grid - 2
    frac = (P - P_grid[idx]) * dP_inv
    return rho_grid[idx] + frac * (rho_grid[idx + 1] - rho_grid[idx])


@njit(cache=True, inline="always")
def get_cam_state(phi, phi_grid, y_cam, dy_cam, y_max, inv_dphi, S_p, V0):
    two_pi = 2.0 * np.pi
    phi = phi - two_pi * np.floor(phi / two_pi)
    y = fast_interp_uniform(phi, 0.0, inv_dphi, y_cam)
    dy = fast_interp_uniform(phi, 0.0, inv_dphi, dy_cam)
    s = y_max - y
    if s < 0.0:
        s = 0.0
    V_cav = V0 + S_p * s
    dV_dphi = -S_p * dy
    return s, dy, V_cav, dV_dphi


@njit(cache=True, inline="always")
def get_effective_area(tau, t_inj, a_inj, inv_dt_inj):
    if tau >= 2.45:
        return 0.0
    return fast_interp_uniform(tau, 0.0, inv_dt_inj, a_inj)


@njit(cache=True, inline="always")
def calc_q_out(tau, P_tube, rho_tube, t_inj, a_inj, inv_dt_inj, C):
    A_eff = get_effective_area(tau, t_inj, a_inj, inv_dt_inj)
    if A_eff <= 0.0 or P_tube <= 0.0:
        return 0.0
    return C * A_eff * np.sqrt(2.0 * P_tube / rho_tube)


@njit(cache=True, inline="always")
def safe_mod_100(t_val):
    return t_val - 100.0 * np.floor(t_val / 100.0)


@njit(cache=True)
def rhs_q3(
    t,
    rho_cav,
    rho_tube,
    omega,
    delta_t,
    phi0,
    phi_grid,
    y_cam,
    dy_cam,
    y_max,
    inv_dphi,
    S_p,
    V0,
    P_fine,
    rho_fine,
    dP_inv,
    n_P_grid,
    rho_low,
    tau_suction,
    V_tube,
    C,
    A_valve,
    t_inj,
    a_inj,
    inv_dt_inj,
    has_relief,
    P_th,
    P_th_delta,
    P_low,
    S_D,
    relief_open,
):
    phi = phi0 + omega * t
    s, dy_dphi, V_cav, dV_dphi = get_cam_state(
        phi, phi_grid, y_cam, dy_cam, y_max, inv_dphi, S_p, V0
    )
    dV_cav_dt = dV_dphi * omega
    P_cav = rho_to_P(rho_cav, rho_fine, P_fine)
    P_tube = rho_to_P(rho_tube, rho_fine, P_fine)

    Q_in = 0.0
    valve_open = False
    drho_cav_dt = 0.0

    if dV_cav_dt > 0.0:
        drho_cav_dt = (rho_low - rho_cav) / tau_suction
    else:
        if P_cav > P_tube:
            valve_open = True
            delta_P = P_cav - P_tube
            if delta_P > 0.0 and rho_cav > 0.0:
                Q_in = C * A_valve * np.sqrt(2.0 * delta_P / rho_cav)
            Q_in_max = S_p * abs(dy_dphi) * omega
            if Q_in > Q_in_max:
                Q_in = Q_in_max
            drho_cav_dt = -rho_cav / V_cav * (Q_in + dV_cav_dt)
        else:
            drho_cav_dt = -rho_cav / V_cav * dV_cav_dt

    tau1 = safe_mod_100(t)
    Q_out1 = calc_q_out(tau1, P_tube, rho_tube, t_inj, a_inj, inv_dt_inj, C)
    t2 = t - delta_t
    tau2 = safe_mod_100(t2)
    Q_out2 = calc_q_out(tau2, P_tube, rho_tube, t_inj, a_inj, inv_dt_inj, C)

    Q_relief = 0.0
    relief_open_new = relief_open
    if has_relief:
        if relief_open:
            if P_tube < P_th - P_th_delta:
                relief_open_new = False
            else:
                relief_open_new = True
        else:
            if P_tube > P_th:
                relief_open_new = True
            else:
                relief_open_new = False
        if relief_open_new and P_tube > P_low and rho_tube > 0.0:
            Q_relief = C * S_D * np.sqrt(2.0 * (P_tube - P_low) / rho_tube)

    Q_out_total = Q_out1 + Q_out2 + Q_relief
    drho_tube_dt = (rho_cav * Q_in - rho_tube * Q_out_total) / V_tube

    return (
        drho_cav_dt,
        drho_tube_dt,
        Q_in,
        Q_out1,
        Q_out2,
        Q_relief,
        P_cav,
        P_tube,
        valve_open,
        dV_cav_dt,
        relief_open_new,
    )


@njit(cache=True)
def rk4_step_q3(
    t,
    rho_cav,
    rho_tube,
    dt,
    omega,
    delta_t,
    phi0,
    phi_grid,
    y_cam,
    dy_cam,
    y_max,
    inv_dphi,
    S_p,
    V0,
    P_fine,
    rho_fine,
    dP_inv,
    n_P_grid,
    rho_low,
    tau_suction,
    V_tube,
    C,
    A_valve,
    t_inj,
    a_inj,
    inv_dt_inj,
    has_relief,
    P_th,
    P_th_delta,
    P_low,
    S_D,
    relief_open,
):
    r = rhs_q3(
        t,
        rho_cav,
        rho_tube,
        omega,
        delta_t,
        phi0,
        phi_grid,
        y_cam,
        dy_cam,
        y_max,
        inv_dphi,
        S_p,
        V0,
        P_fine,
        rho_fine,
        dP_inv,
        n_P_grid,
        rho_low,
        tau_suction,
        V_tube,
        C,
        A_valve,
        t_inj,
        a_inj,
        inv_dt_inj,
        has_relief,
        P_th,
        P_th_delta,
        P_low,
        S_D,
        relief_open,
    )
    k1_cav, k1_tube = r[0], r[1]
    Q_in1, Q_out1_1, Q_out2_1, Q_relief1 = r[2], r[3], r[4], r[5]
    relief_new1 = r[10]

    rc2 = rho_cav + 0.5 * dt * k1_cav
    rt2 = rho_tube + 0.5 * dt * k1_tube
    r = rhs_q3(
        t + 0.5 * dt,
        rc2,
        rt2,
        omega,
        delta_t,
        phi0,
        phi_grid,
        y_cam,
        dy_cam,
        y_max,
        inv_dphi,
        S_p,
        V0,
        P_fine,
        rho_fine,
        dP_inv,
        n_P_grid,
        rho_low,
        tau_suction,
        V_tube,
        C,
        A_valve,
        t_inj,
        a_inj,
        inv_dt_inj,
        has_relief,
        P_th,
        P_th_delta,
        P_low,
        S_D,
        relief_open,
    )
    k2_cav, k2_tube = r[0], r[1]

    rc3 = rho_cav + 0.5 * dt * k2_cav
    rt3 = rho_tube + 0.5 * dt * k2_tube
    r = rhs_q3(
        t + 0.5 * dt,
        rc3,
        rt3,
        omega,
        delta_t,
        phi0,
        phi_grid,
        y_cam,
        dy_cam,
        y_max,
        inv_dphi,
        S_p,
        V0,
        P_fine,
        rho_fine,
        dP_inv,
        n_P_grid,
        rho_low,
        tau_suction,
        V_tube,
        C,
        A_valve,
        t_inj,
        a_inj,
        inv_dt_inj,
        has_relief,
        P_th,
        P_th_delta,
        P_low,
        S_D,
        relief_open,
    )
    k3_cav, k3_tube = r[0], r[1]

    rc4 = rho_cav + dt * k3_cav
    rt4 = rho_tube + dt * k3_tube
    r = rhs_q3(
        t + dt,
        rc4,
        rt4,
        omega,
        delta_t,
        phi0,
        phi_grid,
        y_cam,
        dy_cam,
        y_max,
        inv_dphi,
        S_p,
        V0,
        P_fine,
        rho_fine,
        dP_inv,
        n_P_grid,
        rho_low,
        tau_suction,
        V_tube,
        C,
        A_valve,
        t_inj,
        a_inj,
        inv_dt_inj,
        has_relief,
        P_th,
        P_th_delta,
        P_low,
        S_D,
        relief_open,
    )
    k4_cav, k4_tube = r[0], r[1]

    rho_cav_new = rho_cav + (dt / 6.0) * (k1_cav + 2.0 * k2_cav + 2.0 * k3_cav + k4_cav)
    rho_tube_new = rho_tube + (dt / 6.0) * (k1_tube + 2.0 * k2_tube + 2.0 * k3_tube + k4_tube)

    if rho_cav_new < rho_fine[0] * 0.5:
        rho_cav_new = rho_fine[0] * 0.5
    if rho_tube_new < rho_fine[0] * 0.5:
        rho_tube_new = rho_fine[0] * 0.5

    return (rho_cav_new, rho_tube_new, Q_in1, Q_out1_1, Q_out2_1, Q_relief1, relief_new1)


@njit(cache=True)
def simulate_q3(
    omega,
    delta_t,
    phi0,
    dt_base,
    dt_min,
    T_total,
    record_interval,
    phi_grid,
    y_cam,
    dy_cam,
    y_max,
    inv_dphi,
    S_p,
    V0,
    P_fine,
    rho_fine,
    dP_inv,
    n_P_grid,
    rho_low,
    tau_suction,
    V_tube,
    C,
    A_valve,
    t_inj,
    a_inj,
    inv_dt_inj,
    T_steady_start,
    target_P,
    use_rk4,
    has_relief,
    P_th,
    P_th_delta,
    P_low,
    S_D,
    J_mean_penalty,
    record_timeseries,
):
    t = 0.0
    rho_cav = rho_low
    rho_tube = P_to_rho(target_P, P_fine, rho_fine, dP_inv, n_P_grid)
    relief_open = False

    if record_timeseries:
        n_outputs = int(T_total / record_interval) + 1
        t_record = np.zeros(n_outputs)
        P_record = np.zeros(n_outputs)
        m_in_rec = np.zeros(n_outputs)
        m_out1_rec = np.zeros(n_outputs)
        m_out2_rec = np.zeros(n_outputs)
        t_record[0] = 0.0
        P_record[0] = target_P
        next_record_time = record_interval
    else:
        t_record = np.zeros(1)
        P_record = np.zeros(1)
        m_in_rec = np.zeros(1)
        m_out1_rec = np.zeros(1)
        m_out2_rec = np.zeros(1)
        next_record_time = T_total + 1.0

    m_in_total = 0.0
    m_out1_total = 0.0
    m_out2_total = 0.0
    Q_relief_cum = 0.0
    sum_sq = 0.0
    sum_P = 0.0
    count_rms = 0
    dp_refine = 5.0
    n_sub = 5

    while t < T_total:
        dt = dt_base
        did_refine = False

        if use_rk4:
            (rc_new, rt_new, Q_in_rk, Q_out1_rk, Q_out2_rk, Q_relief_rk, relief_new) = rk4_step_q3(
                t,
                rho_cav,
                rho_tube,
                dt,
                omega,
                delta_t,
                phi0,
                phi_grid,
                y_cam,
                dy_cam,
                y_max,
                inv_dphi,
                S_p,
                V0,
                P_fine,
                rho_fine,
                dP_inv,
                n_P_grid,
                rho_low,
                tau_suction,
                V_tube,
                C,
                A_valve,
                t_inj,
                a_inj,
                inv_dt_inj,
                has_relief,
                P_th,
                P_th_delta,
                P_low,
                S_D,
                relief_open,
            )
            P_tube_new = rho_to_P(rt_new, rho_fine, P_fine)
            dP_tube = abs(P_tube_new - rho_to_P(rho_tube, rho_fine, P_fine))

            if dP_tube > dp_refine and dt > dt_min:
                did_refine = True
                dt_sub = dt / n_sub
                for _ in range(n_sub):
                    (
                        rho_cav,
                        rho_tube,
                        Q_in_sub,
                        Q_out1_sub,
                        Q_out2_sub,
                        Q_relief_sub,
                        relief_open,
                    ) = rk4_step_q3(
                        t,
                        rho_cav,
                        rho_tube,
                        dt_sub,
                        omega,
                        delta_t,
                        phi0,
                        phi_grid,
                        y_cam,
                        dy_cam,
                        y_max,
                        inv_dphi,
                        S_p,
                        V0,
                        P_fine,
                        rho_fine,
                        dP_inv,
                        n_P_grid,
                        rho_low,
                        tau_suction,
                        V_tube,
                        C,
                        A_valve,
                        t_inj,
                        a_inj,
                        inv_dt_inj,
                        has_relief,
                        P_th,
                        P_th_delta,
                        P_low,
                        S_D,
                        relief_open,
                    )
                    m_in_total += rho_cav * Q_in_sub * dt_sub
                    m_out1_total += rho_tube * Q_out1_sub * dt_sub
                    m_out2_total += rho_tube * Q_out2_sub * dt_sub
                    Q_relief_cum += rho_tube * Q_relief_sub * dt_sub
                    t += dt_sub
                    if record_timeseries and t >= next_record_time - 1e-12:
                        idx_out = int(next_record_time / record_interval)
                        if idx_out < len(t_record):
                            t_record[idx_out] = next_record_time
                            P_record[idx_out] = rho_to_P(rho_tube, rho_fine, P_fine)
                            m_in_rec[idx_out] = m_in_total
                            m_out1_rec[idx_out] = m_out1_total
                            m_out2_rec[idx_out] = m_out2_total
                        next_record_time += record_interval
            else:
                m_in_total += rho_cav * Q_in_rk * dt
                m_out1_total += rho_tube * Q_out1_rk * dt
                m_out2_total += rho_tube * Q_out2_rk * dt
                Q_relief_cum += rho_tube * Q_relief_rk * dt
                t += dt
                rho_cav = rc_new
                rho_tube = rt_new
                relief_open = relief_new

            P_tube = rho_to_P(rho_tube, rho_fine, P_fine)

        else:
            (rc_new, rt_new, Q_in_e, Q_out1_e, Q_out2_e, Q_relief_e, relief_new) = rk4_step_q3(
                t,
                rho_cav,
                rho_tube,
                dt,
                omega,
                delta_t,
                phi0,
                phi_grid,
                y_cam,
                dy_cam,
                y_max,
                inv_dphi,
                S_p,
                V0,
                P_fine,
                rho_fine,
                dP_inv,
                n_P_grid,
                rho_low,
                tau_suction,
                V_tube,
                C,
                A_valve,
                t_inj,
                a_inj,
                inv_dt_inj,
                has_relief,
                P_th,
                P_th_delta,
                P_low,
                S_D,
                relief_open,
            )
            m_in_total += rho_cav * Q_in_e * dt
            m_out1_total += rho_tube * Q_out1_e * dt
            m_out2_total += rho_tube * Q_out2_e * dt
            Q_relief_cum += rho_tube * Q_relief_e * dt
            t += dt
            rho_cav = rc_new
            rho_tube = rt_new
            relief_open = relief_new
            P_tube = rho_to_P(rho_tube, rho_fine, P_fine)

        if record_timeseries and not did_refine and t >= next_record_time - 1e-12:
            idx_out = int(next_record_time / record_interval)
            if idx_out < len(t_record):
                t_record[idx_out] = next_record_time
                P_record[idx_out] = P_tube
                m_in_rec[idx_out] = m_in_total
                m_out1_rec[idx_out] = m_out1_total
                m_out2_rec[idx_out] = m_out2_total
            next_record_time += record_interval

        if t >= T_steady_start:
            sum_sq += (P_tube - target_P) ** 2
            sum_P += P_tube
            count_rms += 1

    rms = np.sqrt(sum_sq / max(count_rms, 1))
    P_mean_steady = sum_P / max(count_rms, 1)
    J = rms + J_mean_penalty * abs(P_mean_steady - target_P)

    return (
        t_record,
        P_record,
        m_in_rec,
        m_out1_rec,
        m_out2_rec,
        m_in_total,
        m_out1_total,
        m_out2_total,
        Q_relief_cum,
        rms,
        J,
        P_mean_steady,
    )


def simulate_full(
    omega,
    delta_t,
    phi0,
    dt_base,
    dt_min,
    T_total,
    record_interval,
    phi_grid,
    y_cam,
    dy_cam,
    y_max,
    inv_dphi,
    S_p,
    V0,
    P_fine,
    rho_fine,
    dP_inv,
    n_P_grid,
    rho_low,
    tau_suction,
    V_tube,
    C,
    A_valve,
    t_inj,
    a_inj,
    inv_dt_inj,
    T_steady_start,
    target_P,
    use_rk4,
    has_relief,
    P_th,
    P_th_delta,
    P_low,
    S_D,
    J_mean_penalty,
):
    return simulate_q3(
        omega,
        delta_t,
        phi0,
        dt_base,
        dt_min,
        T_total,
        record_interval,
        phi_grid,
        y_cam,
        dy_cam,
        y_max,
        inv_dphi,
        S_p,
        V0,
        P_fine,
        rho_fine,
        dP_inv,
        n_P_grid,
        rho_low,
        tau_suction,
        V_tube,
        C,
        A_valve,
        t_inj,
        a_inj,
        inv_dt_inj,
        T_steady_start,
        target_P,
        use_rk4,
        has_relief,
        P_th,
        P_th_delta,
        P_low,
        S_D,
        J_mean_penalty,
        True,
    )


# Section 6: 导出


def export_xlsx(t_record, P_record, filepath, sheet_name):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = sheet_name
    ws.cell(row=1, column=1, value=None)
    ws.cell(row=1, column=2, value="高压油管压力值(MPa)")
    for i, (ti, p) in enumerate(zip(t_record, P_record)):
        ws.cell(row=i + 2, column=1, value=f"{int(ti)} ms")
        ws.cell(row=i + 2, column=2, value=round(float(p), 4))
    wb.save(filepath)
    print(f"  已导出: {filepath}")


# Section 7: 主程序


def main():
    t_start = time_module.time()
    print("=" * 60)
    print("2019 CUMCM A题 第三问: 双喷油嘴 + 减压阀 仿真")
    print(f"Q3a: omega=0.054866, delta_t=45ms (无减压阀)")
    print(f"Q3b: omega=0.0782, delta_t=46ms, P_th=100.8 (有减压阀)")
    print(f"RK4, dt={DT_BASE}ms, T={T_TOTAL_FINAL}ms")
    print("=" * 60)

    # ---- 加载数据 ----
    print("\n[1/5] 加载附件数据...")
    r_spline = load_cam_profile(os.path.join(BASE_DIR, "附件1-凸轮边缘曲线.xlsx"))[2]
    t_raw, h_raw, h_pchip = load_needle_valve_data(
        os.path.join(BASE_DIR, "附件2-针阀运动曲线.xlsx")
    )
    P_data, E_data = load_elastic_modulus(os.path.join(BASE_DIR, "附件3-弹性模量与压力.xlsx"))

    # ---- 燃料物性 ----
    print("\n[2/5] 构建燃料物性...")
    P_fine, rho_fine, rho_low = build_rho_p_mapping(P_data, E_data)
    dP_inv = 1.0 / (P_fine[1] - P_fine[0])
    n_P_grid = len(P_fine)

    # ---- 预计算 ----
    print("\n[3/5] 预计算...")
    cam_cache = os.path.join(OUTPUT_DIR, "cam_lookup.npz")
    inj_cache = os.path.join(OUTPUT_DIR, "injector_table.npz")
    if os.path.exists(cam_cache) and os.path.exists(inj_cache):
        (phi_grid, y_cam, dy_cam, y_max, inv_dphi, t_inj, a_inj, inv_dt_inj) = load_precomputed(
            cam_cache, inj_cache
        )
    else:
        phi_grid, y_cam, dy_cam, y_max, inv_dphi = precompute_cam_lift(r_spline)
        t_inj, a_inj, inv_dt_inj = build_injector_table(t_raw, h_raw, h_pchip)
        save_precomputed(
            phi_grid, y_cam, dy_cam, y_max, inv_dphi, t_inj, a_inj, inv_dt_inj, cam_cache, inj_cache
        )

    # ---- JIT 预热 ----
    print("\n[4/5] 预热 Numba JIT (100ms 短仿真)...")
    t0 = time_module.time()
    simulate_full(
        0.050,
        50.0,
        PHI0,
        DT_BASE,
        DT_MIN,
        100.0,
        RECORD_INTERVAL,
        phi_grid,
        y_cam,
        dy_cam,
        y_max,
        inv_dphi,
        S_P,
        V0_CAV,
        P_fine,
        rho_fine,
        dP_inv,
        n_P_grid,
        rho_low,
        TAU_SUCTION,
        V_TUBE,
        C,
        A_VALVE,
        t_inj,
        a_inj,
        inv_dt_inj,
        2000.0,
        P_REF,
        False,
        True,
        101.0,
        P_TH_DELTA,
        P_LOW,
        S_D,
        J_MEAN_PENALTY,
    )
    print(f"  JIT预热完成, 耗时 {time_module.time() - t0:.1f}s")

    # ---- 主仿真 ----
    print("\n[5/5] 主仿真...")

    # Q3a: 双喷油嘴, 无减压阀
    omega_3a = 0.054866
    delta_t_3a = 45.0
    print(f"\n  === Q3a: omega={omega_3a}, delta_t={delta_t_3a}ms (无减压阀) ===")
    t0 = time_module.time()
    (t3a, P3a, _, _, _, m_in, m_out1, m_out2, Q_relief, rms, J, P_mean) = simulate_full(
        omega_3a,
        delta_t_3a,
        PHI0,
        DT_BASE,
        DT_MIN,
        T_TOTAL_FINAL,
        RECORD_INTERVAL,
        phi_grid,
        y_cam,
        dy_cam,
        y_max,
        inv_dphi,
        S_P,
        V0_CAV,
        P_fine,
        rho_fine,
        dP_inv,
        n_P_grid,
        rho_low,
        TAU_SUCTION,
        V_TUBE,
        C,
        A_VALVE,
        t_inj,
        a_inj,
        inv_dt_inj,
        T_STEADY_START,
        P_REF,
        True,
        False,
        0.0,
        P_TH_DELTA,
        P_LOW,
        S_D,
        J_MEAN_PENALTY,
    )
    elapsed = time_module.time() - t0

    mask = t3a >= T_STEADY_START
    P_s = P3a[mask]
    print(f"    耗时: {elapsed:.1f}s")
    print(f"    P_mean={np.mean(P_s):.2f}, P_max={np.max(P_s):.2f}, P_min={np.min(P_s):.2f}")
    print(
        f"    波动={np.max(P_s) - np.min(P_s):.2f}, RMS={np.sqrt(np.mean((P_s - 100) ** 2)):.4f}, J={J:.4f}"
    )

    export_xlsx(t3a, P3a, os.path.join(OUTPUT_DIR, "result_q3a.xlsx"), "3a")

    # Q3b: 双喷油嘴 + 减压阀
    omega_3b = 0.0782
    delta_t_3b = 46.0
    P_th_3b = 100.8
    print(f"\n  === Q3b: omega={omega_3b}, delta_t={delta_t_3b}ms, P_th={P_th_3b} ===")
    t0 = time_module.time()
    (t3b, P3b, _, _, _, m_in_b, m_out1_b, m_out2_b, Q_relief_b, rms_b, J_b, P_mean_b) = (
        simulate_full(
            omega_3b,
            delta_t_3b,
            PHI0,
            DT_BASE,
            DT_MIN,
            T_TOTAL_FINAL,
            RECORD_INTERVAL,
            phi_grid,
            y_cam,
            dy_cam,
            y_max,
            inv_dphi,
            S_P,
            V0_CAV,
            P_fine,
            rho_fine,
            dP_inv,
            n_P_grid,
            rho_low,
            TAU_SUCTION,
            V_TUBE,
            C,
            A_VALVE,
            t_inj,
            a_inj,
            inv_dt_inj,
            T_STEADY_START,
            P_REF,
            True,
            True,
            P_th_3b,
            P_TH_DELTA,
            P_LOW,
            S_D,
            J_MEAN_PENALTY,
        )
    )
    elapsed = time_module.time() - t0

    mask = t3b >= T_STEADY_START
    P_s = P3b[mask]
    eta = Q_relief_b / (m_out1_b + m_out2_b) if (m_out1_b + m_out2_b) > 0 else 0
    print(f"    耗时: {elapsed:.1f}s")
    print(f"    P_mean={np.mean(P_s):.2f}, P_max={np.max(P_s):.2f}, P_min={np.min(P_s):.2f}")
    print(
        f"    波动={np.max(P_s) - np.min(P_s):.2f}, RMS={np.sqrt(np.mean((P_s - 100) ** 2)):.4f}, J={J_b:.4f}"
    )
    print(f"    eta={eta:.4%}, Q_relief={Q_relief_b:.2f}mg")

    export_xlsx(t3b, P3b, os.path.join(OUTPUT_DIR, "result_q3b.xlsx"), "3b")

    # ---- 汇总 ----
    print(f"\n{'=' * 60}")
    print(f"全部完成! 总耗时: {time_module.time() - t_start:.1f}s")
    print(f"")
    print(f"  Q3a (无减压阀):")
    print(f"    omega={omega_3a:.6f}, delta_t={delta_t_3a:.0f}ms")
    print(
        f"    RMS={np.sqrt(np.mean(((P3a[P3a != 0])[(t3a[P3a != 0] >= T_STEADY_START)] - 100) ** 2)):.4f}"
    )
    print(f"")
    print(f"  Q3b (有减压阀):")
    print(f"    omega={omega_3b:.4f}, delta_t={delta_t_3b:.0f}ms, P_th={P_th_3b:.1f}")
    print(
        f"    RMS={np.sqrt(np.mean(((P3b[P3b != 0])[(t3b[P3b != 0] >= T_STEADY_START)] - 100) ** 2)):.4f}"
    )
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
