"""
2019 CUMCM A题 第二问：凸轮角速度相位鲁棒优化
==============================================
单文件完整实现。包含：数据加载、燃料物性、凸轮预计算、
Numba JIT 仿真引擎、多进程并行优化、相位鲁棒搜索、验证。
"""

import multiprocessing as mp
import os
import re
import time as time_module
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import openpyxl
from numba import njit
from scipy.interpolate import CubicSpline, PchipInterpolator

# 第1部分：全局物理参数与配置


# 几何参数 (mm)
L_TUBE = 500.0
D_TUBE = 10.0
V_TUBE = np.pi * (D_TUBE / 2) ** 2 * L_TUBE

D_VALVE_A = 1.4
A_VALVE = np.pi * (D_VALVE_A / 2) ** 2

D_PLUNGER = 5.0
S_P = np.pi * (D_PLUNGER / 2) ** 2
V0_CAV = 20.0

D_HOLE = 1.4
A_HOLE = np.pi * (D_HOLE / 2) ** 2

# 针阀参数
D_NEEDLE = 2.5
ALPHA_SEAT = 9.0
SIN9 = np.sin(np.deg2rad(9.0))
COS9 = np.cos(np.deg2rad(9.0))
TAU_INJ_END = 2.45

# 流量参数
C = 0.85

# 燃油物性参考点
P_REF = 100.0
RHO_REF = 0.850
P_LOW = 0.5

# 凸轮参数
PHI0 = 3.0 * np.pi / 2.0
N_PHI_GRID = 360000
N_ALPHA_COARSE = 3600
N_ALPHA_FINE = 36000
THETA_MAX = 6.27

# 仿真参数
DT_BASE = 0.0001
DT_MIN = 0.00001
T_TOTAL_SEARCH = 5000.0
T_TOTAL_FINAL = 20000.0
T_STEADY_START = 2000.0
RECORD_INTERVAL = 10.0
INJECTION_PERIOD = 100.0
DT_INJ_TABLE = 0.001
TAU_SUCTION = 1.0

# 自适应细化
DP_REFINE_THRESHOLD = 5.0
N_SUB_STEPS = 5

# 优化搜索参数
OMEGA_COARSE_START = 0.020
OMEGA_COARSE_END = 0.040
OMEGA_COARSE_STEP = 0.002
OMEGA_FINE_STEP = 0.0002
OMEGA_FINE_HALF_WINDOW = 0.003

# 并行计算
N_WORKERS = max(1, min(8, mp.cpu_count() - 2))

# 相位鲁棒优化
N_PHASE_SAMPLES = 8
PHASE_ROBUST_TOP_N = 5

# 第2部分：数据加载


def load_cam_profile(filepath):
    """加载附件1：凸轮边缘曲线"""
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
    print(
        f"  凸轮数据加载: {len(theta_raw)} 点, "
        f"θ∈[{theta_raw[0]:.2f}, {theta_raw[-1]:.2f}] rad, "
        f"r∈[{r_raw.min():.4f}, {r_raw.max():.4f}] mm"
    )
    return theta_ext, r_ext, r_spline


def load_needle_valve_data(filepath):
    """加载附件2：针阀升程曲线（5列格式：上升段+下降段+区间标记）"""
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
        f"  针阀数据加载: {len(t_raw)} 点, "
        f"t∈[{t_raw[0]:.2f}, {t_raw[-1]:.2f}] ms, "
        f"h_max={h_raw.max():.2f} mm"
    )
    return t_raw, h_raw, h_pchip


def load_elastic_modulus(filepath):
    """加载附件3：弹性模量与压力关系"""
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
    print(
        f"  弹性模量数据加载: {len(P_data)} 点, "
        f"P∈[{P_data[0]:.1f}, {P_data[-1]:.1f}] MPa, "
        f"E∈[{E_data[0]:.1f}, {E_data[-1]:.1f}] MPa"
    )
    return P_data, E_data


# 第3部分：燃料物性 — ρ(P) 双向映射


def build_rho_p_mapping(P_data, E_data, grid_step=0.01):
    """基于附件3 E(P) 数据构建细网格密度-压力映射。dρ/ρ = dP/E(P)"""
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
    print(f"  燃料物性映射: P 细网格 {len(P_fine)} 点 (步长 {grid_step} MPa)")
    print(f"    rho(100 MPa) = {RHO_REF:.4f} mg/mm^3")
    print(f"    rho(0.5 MPa) = {rho_low:.4f} mg/mm^3 (低压密度)")
    print(f"    rho_max ~ {rho_fine[-1]:.4f} mg/mm^3 (P={P_fine[-1]:.1f} MPa)")
    return P_fine, rho_fine, rho_low


# 第4部分：预计算 — 喷油器表 + 凸轮运动学


def build_injector_table(t_raw, h_raw, h_pchip):
    """预计算喷油器有效流通面积 A_eff(τ) 均匀查表"""
    n = int(INJECTION_PERIOD / DT_INJ_TABLE) + 1
    t_fine = np.linspace(0.0, INJECTION_PERIOD, n)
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
    inv_dt = 1.0 / DT_INJ_TABLE
    print(f"  喷油器面积表: {n} 点 (步长 {DT_INJ_TABLE} ms)")
    print(f"    A_eff_max = {a_fine.max():.4f} mm^2")
    return t_fine, a_fine, inv_dt


def precompute_cam_lift(r_spline, n_phi=N_PHI_GRID, n_coarse=N_ALPHA_COARSE, n_fine=N_ALPHA_FINE):
    """预计算凸轮推杆位置 y_cam(φ)=max_α r(α)·sin(α+φ) 及导数"""
    t0 = time_module.time()
    phi_grid = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    dphi = phi_grid[1] - phi_grid[0]
    inv_dphi = 1.0 / dphi

    alpha_coarse = np.linspace(0.0, 2.0 * np.pi, n_coarse, endpoint=False)
    alpha_fine = np.linspace(0.0, 2.0 * np.pi, n_fine, endpoint=False)

    r_coarse = r_spline(alpha_coarse)
    sin_a_c = np.sin(alpha_coarse)
    cos_a_c = np.cos(alpha_coarse)
    r_fine_all = r_spline(alpha_fine)

    window_half = 0.0175  # ~1°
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
            y_full = r_fine_all * np.sin(alpha_fine + phi)
            y_cam[i] = np.max(y_full)
        else:
            alpha_local = alpha_fine[mask]
            r_local = r_fine_all[mask]
            y_local = r_local * np.sin(alpha_local + phi)
            y_cam[i] = np.max(y_local)

        if (i + 1) % 60000 == 0:
            pct = (i + 1) / n_phi * 100
            elapsed = time_module.time() - t0
            eta = elapsed / (i + 1) * (n_phi - i - 1)
            print(f"    凸轮预计算: {pct:.0f}% ({i + 1}/{n_phi}), 剩余约 {eta:.0f}s")

    y_max = np.max(y_cam)
    dy_cam = np.zeros(n_phi)
    dy_cam[1:-1] = (y_cam[2:] - y_cam[:-2]) / (2.0 * dphi)
    dy_cam[0] = (y_cam[1] - y_cam[-1]) / (2.0 * dphi)
    dy_cam[-1] = (y_cam[0] - y_cam[-2]) / (2.0 * dphi)

    elapsed = time_module.time() - t0
    print(f"  凸轮预计算完成: {n_phi} 点, 耗时 {elapsed:.1f}s")
    print(f"    y_cam ∈ [{y_cam.min():.4f}, {y_cam.max():.4f}] mm, y_max = {y_max:.4f} mm")
    return phi_grid, y_cam, dy_cam, y_max, inv_dphi


def save_precomputed(
    phi_grid,
    y_cam,
    dy_cam,
    y_max,
    inv_dphi,
    t_inj,
    a_inj,
    inv_dt_inj,
    cam_path="cam_lookup.npz",
    inj_path="injector_table.npz",
):
    np.savez_compressed(
        cam_path,
        phi_grid=phi_grid,
        y_cam=y_cam,
        dy_cam=dy_cam,
        y_max=np.array([y_max]),
        inv_dphi=np.array([inv_dphi]),
    )
    print(f"  凸轮查表已保存: {cam_path} ({os.path.getsize(cam_path) / 1024 / 1024:.1f} MB)")
    np.savez_compressed(inj_path, t_inj=t_inj, a_inj=a_inj, inv_dt_inj=np.array([inv_dt_inj]))
    print(f"  喷油器表已保存: {inj_path} ({os.path.getsize(inj_path) / 1024 / 1024:.1f} MB)")


def load_precomputed(cam_path="cam_lookup.npz", inj_path="injector_table.npz"):
    cam = np.load(cam_path)
    phi_grid = cam["phi_grid"]
    y_cam = cam["y_cam"]
    dy_cam = cam["dy_cam"]
    y_max = float(cam["y_max"][0])
    inv_dphi = float(cam["inv_dphi"][0])
    inj = np.load(inj_path)
    t_inj = inj["t_inj"]
    a_inj = inj["a_inj"]
    inv_dt_inj = float(inj["inv_dt_inj"][0])
    print(f"  凸轮查表已加载: {len(phi_grid)} 点, y_max={y_max:.4f} mm")
    print(f"  喷油器表已加载: {len(t_inj)} 点")
    return (phi_grid, y_cam, dy_cam, y_max, inv_dphi, t_inj, a_inj, inv_dt_inj)


# 第5部分：Numba JIT 核心仿真引擎


@njit(cache=False, inline="always")
def fast_interp_uniform(x, x0, dx_inv, y_arr):
    """均匀网格线性插值，O(1)"""
    idx = int((x - x0) * dx_inv)
    n = len(y_arr)
    if idx < 0:
        idx = 0
    if idx >= n - 1:
        idx = n - 2
    frac = (x - x0) * dx_inv - idx
    return y_arr[idx] + frac * (y_arr[idx + 1] - y_arr[idx])


@njit(cache=False, inline="always")
def rho_to_P(rho, rho_grid, P_grid):
    """密度 → 压力"""
    return np.interp(rho, rho_grid, P_grid)


@njit(cache=False, inline="always")
def P_to_rho(P, P_grid, rho_grid, dP_inv, n_grid):
    """压力 → 密度，O(1)"""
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


@njit(cache=False, inline="always")
def get_cam_state(phi, phi_grid, y_cam, dy_cam, y_max, inv_dphi, S_p, V0):
    """凸轮状态查询：位移、体积及变化率"""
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


@njit(cache=False, inline="always")
def get_effective_area(tau, t_inj, a_inj, inv_dt_inj):
    """喷油有效流通面积"""
    if tau >= 2.45:
        return 0.0
    return fast_interp_uniform(tau, 0.0, inv_dt_inj, a_inj)


@njit(cache=False, inline="always")
def calc_q_out(tau, P_tube, rho_tube, t_inj, a_inj, inv_dt_inj, C):
    """喷油体积流量 (mm^3/ms)"""
    A_eff = get_effective_area(tau, t_inj, a_inj, inv_dt_inj)
    if A_eff <= 0.0 or P_tube <= 0.0:
        return 0.0
    return C * A_eff * np.sqrt(2.0 * P_tube / rho_tube)


@njit(cache=False)
def rhs_full(
    t,
    rho_cav,
    rho_tube,
    omega,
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
):
    """双腔耦合系统右端函数。返回 (dρ_cav/dt, dρ_tube/dt, Q_in, Q_out, P_cav, P_tube, valve_open, dV_cav/dt)"""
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

    tau = t % 100.0
    Q_out = calc_q_out(tau, P_tube, rho_tube, t_inj, a_inj, inv_dt_inj, C)
    drho_tube_dt = (rho_cav * Q_in - rho_tube * Q_out) / V_tube

    return drho_cav_dt, drho_tube_dt, Q_in, Q_out, P_cav, P_tube, valve_open, dV_cav_dt


@njit(cache=False)
def euler_step(
    t,
    rho_cav,
    rho_tube,
    dt,
    omega,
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
):
    """Euler 单步推进"""
    drho_cav, drho_tube, Q_in, Q_out, P_cav, P_tube, valve_open, _ = rhs_full(
        t,
        rho_cav,
        rho_tube,
        omega,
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
    )
    rho_cav_new = rho_cav + drho_cav * dt
    rho_tube_new = rho_tube + drho_tube * dt
    if rho_cav_new < rho_fine[0] * 0.5:
        rho_cav_new = rho_fine[0] * 0.5
    if rho_tube_new < rho_fine[0] * 0.5:
        rho_tube_new = rho_fine[0] * 0.5
    return rho_cav_new, rho_tube_new, Q_in, Q_out, P_cav, P_tube, valve_open


@njit(cache=False)
def rk4_step(
    t,
    rho_cav,
    rho_tube,
    dt,
    omega,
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
):
    """RK4 单步推进"""

    def _pack_2(r):
        return r[0], r[1]

    def _pack_diag(r):
        return r[2], r[3], r[4], r[5], r[6], r[7]

    d1 = rhs_full(
        t,
        rho_cav,
        rho_tube,
        omega,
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
    )
    k1_cav, k1_tube = _pack_2(d1)
    Q_in_k1, Q_out_k1, P_cav_k1, P_tube_k1, valve_open_k1, dV_dt_k1 = _pack_diag(d1)

    rc2 = rho_cav + 0.5 * dt * k1_cav
    rt2 = rho_tube + 0.5 * dt * k1_tube
    d2 = rhs_full(
        t + 0.5 * dt,
        rc2,
        rt2,
        omega,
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
    )
    k2_cav, k2_tube = _pack_2(d2)

    rc3 = rho_cav + 0.5 * dt * k2_cav
    rt3 = rho_tube + 0.5 * dt * k2_tube
    d3 = rhs_full(
        t + 0.5 * dt,
        rc3,
        rt3,
        omega,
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
    )
    k3_cav, k3_tube = _pack_2(d3)

    rc4 = rho_cav + dt * k3_cav
    rt4 = rho_tube + dt * k3_tube
    d4 = rhs_full(
        t + dt,
        rc4,
        rt4,
        omega,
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
    )
    k4_cav, k4_tube = _pack_2(d4)

    rho_cav_new = rho_cav + (dt / 6.0) * (k1_cav + 2.0 * k2_cav + 2.0 * k3_cav + k4_cav)
    rho_tube_new = rho_tube + (dt / 6.0) * (k1_tube + 2.0 * k2_tube + 2.0 * k3_tube + k4_tube)
    if rho_cav_new < rho_fine[0] * 0.5:
        rho_cav_new = rho_fine[0] * 0.5
    if rho_tube_new < rho_fine[0] * 0.5:
        rho_tube_new = rho_fine[0] * 0.5
    return (
        rho_cav_new,
        rho_tube_new,
        Q_in_k1,
        Q_out_k1,
        P_cav_k1,
        P_tube_k1,
        valve_open_k1,
        dV_dt_k1,
    )


@njit(cache=False)
def simulate_full(
    omega,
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
):
    """完整仿真，返回时间序列 (t_record, P_record, m_in_total, m_out_total, rms)"""
    t = 0.0
    rho_cav = rho_low
    rho_tube = P_to_rho(target_P, P_fine, rho_fine, dP_inv, n_P_grid)

    n_outputs = int(T_total / record_interval) + 1
    t_record = np.zeros(n_outputs)
    P_record = np.zeros(n_outputs)
    t_record[0] = 0.0
    P_record[0] = target_P

    m_in_total = 0.0
    m_out_total = 0.0
    sum_sq = 0.0
    count_rms = 0
    next_record_time = record_interval
    dp_refine = 5.0
    n_sub = 5

    while t < T_total:
        dt = dt_base
        did_refine = False

        if use_rk4:
            rho_cav_new, rho_tube_new, Q_in_rk, Q_out_rk, _, _, _, _ = rk4_step(
                t,
                rho_cav,
                rho_tube,
                dt,
                omega,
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
            )
            P_tube_new = rho_to_P(rho_tube_new, rho_fine, P_fine)
            dP_tube = abs(P_tube_new - rho_to_P(rho_tube, rho_fine, P_fine))
            if dP_tube > dp_refine and dt > dt_min:
                did_refine = True
                dt_sub = dt / n_sub
                for _ in range(n_sub):
                    rho_cav, rho_tube, Q_in_sub, Q_out_sub, _, _, _, _ = rk4_step(
                        t,
                        rho_cav,
                        rho_tube,
                        dt_sub,
                        omega,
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
                    )
                    m_in_total += rho_cav * Q_in_sub * dt_sub
                    m_out_total += rho_tube * Q_out_sub * dt_sub
                    t += dt_sub
                    if t >= next_record_time - 1e-12:
                        idx_out = int(next_record_time / record_interval)
                        if idx_out < len(t_record):
                            t_record[idx_out] = next_record_time
                            P_record[idx_out] = rho_to_P(rho_tube, rho_fine, P_fine)
                        next_record_time += record_interval
            else:
                m_in_total += rho_cav * Q_in_rk * dt
                m_out_total += rho_tube * Q_out_rk * dt
                t += dt
                rho_cav = rho_cav_new
                rho_tube = rho_tube_new
        else:
            rho_cav_new, rho_tube_new, Q_in, Q_out, _, _, _ = euler_step(
                t,
                rho_cav,
                rho_tube,
                dt,
                omega,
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
            )
            P_tube_new = rho_to_P(rho_tube_new, rho_fine, P_fine)
            dP_tube = abs(P_tube_new - rho_to_P(rho_tube, rho_fine, P_fine))
            if dP_tube > dp_refine and dt > dt_min:
                did_refine = True
                dt_sub = dt / n_sub
                for _ in range(n_sub):
                    rho_cav, rho_tube, Q_in_sub, Q_out_sub, _, _, _ = euler_step(
                        t,
                        rho_cav,
                        rho_tube,
                        dt_sub,
                        omega,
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
                    )
                    m_in_total += rho_cav * Q_in_sub * dt_sub
                    m_out_total += rho_tube * Q_out_sub * dt_sub
                    t += dt_sub
                    if t >= next_record_time - 1e-12:
                        idx_out = int(next_record_time / record_interval)
                        if idx_out < len(t_record):
                            t_record[idx_out] = next_record_time
                            P_record[idx_out] = rho_to_P(rho_tube, rho_fine, P_fine)
                        next_record_time += record_interval
            else:
                m_in_total += rho_cav * Q_in * dt
                m_out_total += rho_tube * Q_out * dt
                t += dt
                rho_cav = rho_cav_new
                rho_tube = rho_tube_new

        P_tube = rho_to_P(rho_tube, rho_fine, P_fine)
        if not did_refine and t >= next_record_time - 1e-12:
            idx_out = int(next_record_time / record_interval)
            if idx_out < len(t_record):
                t_record[idx_out] = next_record_time
                P_record[idx_out] = P_tube
            next_record_time += record_interval
        if t >= T_steady_start:
            sum_sq += (P_tube - target_P) ** 2
            count_rms += 1

    rms = np.sqrt(sum_sq / max(count_rms, 1))
    return t_record, P_record, m_in_total, m_out_total, rms


@njit(cache=False)
def simulate_score(
    omega,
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
):
    """快速评分仿真，只返回 RMS 和质量累计"""
    t = 0.0
    rho_cav = rho_low
    rho_tube = P_to_rho(target_P, P_fine, rho_fine, dP_inv, n_P_grid)

    m_in_total = 0.0
    m_out_total = 0.0
    sum_sq = 0.0
    count_rms = 0
    dp_refine = 5.0
    n_sub = 5

    while t < T_total:
        dt = dt_base

        if use_rk4:
            rho_cav_new, rho_tube_new, Q_in_rk, Q_out_rk, _, _, _, _ = rk4_step(
                t,
                rho_cav,
                rho_tube,
                dt,
                omega,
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
            )
            P_tube_next = rho_to_P(rho_tube_new, rho_fine, P_fine)
            dP_tube = abs(P_tube_next - rho_to_P(rho_tube, rho_fine, P_fine))
            if dP_tube > dp_refine and dt > dt_min:
                dt_sub = dt / n_sub
                for _ in range(n_sub):
                    rho_cav, rho_tube, Q_in_sub, Q_out_sub, _, _, _, _ = rk4_step(
                        t,
                        rho_cav,
                        rho_tube,
                        dt_sub,
                        omega,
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
                    )
                    m_in_total += rho_cav * Q_in_sub * dt_sub
                    m_out_total += rho_tube * Q_out_sub * dt_sub
                    t += dt_sub
            else:
                m_in_total += rho_cav * Q_in_rk * dt
                m_out_total += rho_tube * Q_out_rk * dt
                t += dt
                rho_cav = rho_cav_new
                rho_tube = rho_tube_new
        else:
            rho_cav_new, rho_tube_new, Q_in, Q_out, _, _, _ = euler_step(
                t,
                rho_cav,
                rho_tube,
                dt,
                omega,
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
            )
            P_tube_next = rho_to_P(rho_tube_new, rho_fine, P_fine)
            dP_tube = abs(P_tube_next - rho_to_P(rho_tube, rho_fine, P_fine))
            if dP_tube > dp_refine and dt > dt_min:
                dt_sub = dt / n_sub
                for _ in range(n_sub):
                    rho_cav, rho_tube, Q_in_sub, Q_out_sub, _, _, _ = euler_step(
                        t,
                        rho_cav,
                        rho_tube,
                        dt_sub,
                        omega,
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
                    )
                    m_in_total += rho_cav * Q_in_sub * dt_sub
                    m_out_total += rho_tube * Q_out_sub * dt_sub
                    t += dt_sub
            else:
                m_in_total += rho_cav * Q_in * dt
                m_out_total += rho_tube * Q_out * dt
                t += dt
                rho_cav = rho_cav_new
                rho_tube = rho_tube_new

        P_tube = rho_to_P(rho_tube, rho_fine, P_fine)
        if t >= T_steady_start:
            sum_sq += (P_tube - target_P) ** 2
            count_rms += 1

    rms = np.sqrt(sum_sq / max(count_rms, 1))
    return rms, m_in_total, m_out_total


# 第6部分：并行优化搜索 + 相位鲁棒


_PARAMS = {}


def init_worker(
    phi_grid,
    y_cam,
    dy_cam,
    y_max,
    inv_dphi,
    P_fine,
    rho_fine,
    dP_inv,
    n_P_grid,
    rho_low,
    t_inj,
    a_inj,
    inv_dt_inj,
):
    global _PARAMS
    _PARAMS = {
        "phi_grid": phi_grid,
        "y_cam": y_cam,
        "dy_cam": dy_cam,
        "y_max": y_max,
        "inv_dphi": inv_dphi,
        "P_fine": P_fine,
        "rho_fine": rho_fine,
        "dP_inv": dP_inv,
        "n_P_grid": n_P_grid,
        "rho_low": rho_low,
        "t_inj": t_inj,
        "a_inj": a_inj,
        "inv_dt_inj": inv_dt_inj,
    }


def evaluate_one_omega(omega):
    params = _PARAMS
    rms, m_in, m_out = simulate_score(
        omega,
        PHI0,
        DT_BASE,
        DT_MIN,
        T_TOTAL_SEARCH,
        RECORD_INTERVAL,
        params["phi_grid"],
        params["y_cam"],
        params["dy_cam"],
        params["y_max"],
        params["inv_dphi"],
        S_P,
        V0_CAV,
        params["P_fine"],
        params["rho_fine"],
        params["dP_inv"],
        params["n_P_grid"],
        params["rho_low"],
        TAU_SUCTION,
        V_TUBE,
        C,
        A_VALVE,
        params["t_inj"],
        params["a_inj"],
        params["inv_dt_inj"],
        T_STEADY_START,
        P_REF,
        use_rk4=False,
    )
    return rms, m_in, m_out


def parallel_search(omega_values, label):
    n = len(omega_values)
    print(
        f"  {label}: {omega_values[0]:.5f}~{omega_values[-1]:.5f} rad/ms, "
        f"步长={omega_values[1] - omega_values[0]:.5f}, 共{n}点"
    )
    print(f"  (仿真参数: T={T_TOTAL_SEARCH}ms, dt={DT_BASE}ms, Euler, {N_WORKERS}核并行)")
    t0 = time_module.time()
    scores = np.zeros(n)
    completed = 0
    with ProcessPoolExecutor(
        max_workers=N_WORKERS,
        initializer=init_worker,
        initargs=(
            _PARAMS["phi_grid"],
            _PARAMS["y_cam"],
            _PARAMS["dy_cam"],
            _PARAMS["y_max"],
            _PARAMS["inv_dphi"],
            _PARAMS["P_fine"],
            _PARAMS["rho_fine"],
            _PARAMS["dP_inv"],
            _PARAMS["n_P_grid"],
            _PARAMS["rho_low"],
            _PARAMS["t_inj"],
            _PARAMS["a_inj"],
            _PARAMS["inv_dt_inj"],
        ),
    ) as executor:
        futures = {executor.submit(evaluate_one_omega, w): i for i, w in enumerate(omega_values)}
        for future in as_completed(futures):
            rms, m_in, m_out = future.result()
            idx = futures[future]
            scores[idx] = rms
            w_val = omega_values[idx]
            completed += 1
            if completed % 5 == 0 or completed == n:
                elapsed = time_module.time() - t0
                rate = completed / elapsed if elapsed > 0 else 0
                eta = (n - completed) / rate if rate > 0 else 0
                print(
                    f"    [{completed}/{n}] {elapsed:.0f}s, "
                    f"~{rate:.1f}点/秒, ETA~{eta:.0f}s, "
                    f"当前 omega={w_val:.5f}, RMS={rms:.4f}"
                )
    best_idx = np.argmin(scores)
    elapsed = time_module.time() - t0
    print(
        f"  >>> 最优: omega={omega_values[best_idx]:.5f}, "
        f"RMS={scores[best_idx]:.4f}, 耗时 {elapsed:.1f}s"
    )
    return omega_values, scores


def evaluate_one_omega_phase_robust(omega):
    params = _PARAMS
    phi0_values = np.linspace(0, 2 * np.pi, N_PHASE_SAMPLES, endpoint=False)
    rms_values = np.zeros(N_PHASE_SAMPLES)
    for i, phi0_test in enumerate(phi0_values):
        rms, _, _ = simulate_score(
            omega,
            phi0_test,
            DT_BASE,
            DT_MIN,
            T_TOTAL_SEARCH,
            RECORD_INTERVAL,
            params["phi_grid"],
            params["y_cam"],
            params["dy_cam"],
            params["y_max"],
            params["inv_dphi"],
            S_P,
            V0_CAV,
            params["P_fine"],
            params["rho_fine"],
            params["dP_inv"],
            params["n_P_grid"],
            params["rho_low"],
            TAU_SUCTION,
            V_TUBE,
            C,
            A_VALVE,
            params["t_inj"],
            params["a_inj"],
            params["inv_dt_inj"],
            T_STEADY_START,
            P_REF,
            use_rk4=False,
        )
        rms_values[i] = rms
    return float(np.max(rms_values)), float(np.mean(rms_values)), rms_values


def phase_robust_search(candidate_omegas, candidate_scores):
    global _PARAMS
    n_candidates = min(PHASE_ROBUST_TOP_N, len(candidate_omegas))
    top_indices = np.argsort(candidate_scores)[:n_candidates]
    top_omegas = candidate_omegas[top_indices]

    print(f"\n[Phase Robust] 对 top-{n_candidates} 候选 ω 评估 {N_PHASE_SAMPLES} 相位鲁棒性...")
    print(f"  候选 ω: {[f'{w:.6f}' for w in top_omegas]}")

    results = {}
    for idx, w in enumerate(top_omegas):
        print(f"  [{idx + 1}/{n_candidates}] 评估 ω={w:.6f}...")
        worst_rms, mean_rms, rms_arr = evaluate_one_omega_phase_robust(w)
        variation = (np.max(rms_arr) - np.min(rms_arr)) / np.mean(rms_arr) * 100
        results[w] = (worst_rms, mean_rms, variation, rms_arr)
        print(
            f"    worst={worst_rms:.4f}, mean={mean_rms:.4f}, "
            f"variation={variation:.1f}%, range=[{np.min(rms_arr):.4f}, {np.max(rms_arr):.4f}]"
        )

    best_w = min(results, key=lambda w: results[w][0])
    best_worst, best_mean, best_var, best_rms_arr = results[best_w]

    print(f"\n  >>> 相位鲁棒最优: ω={best_w:.6f}")
    print(f"      worst_rms={best_worst:.4f}, mean_rms={best_mean:.4f}, variation={best_var:.1f}%")
    for phi_deg, rms_val in zip(np.linspace(0, 360, N_PHASE_SAMPLES, endpoint=False), best_rms_arr):
        print(f"      φ0={phi_deg:.0f}°: RMS={rms_val:.4f}")
    return best_w, best_worst, best_mean, best_var, best_rms_arr


def three_level_search_robust():
    global _PARAMS
    print("=" * 60)
    print("三级搜索最优凸轮角速度 (相位鲁棒)")
    print("=" * 60)

    print("\n[Level 1] 粗搜索 (单相位)")
    omega_coarse = np.arange(
        OMEGA_COARSE_START, OMEGA_COARSE_END + OMEGA_COARSE_STEP / 2, OMEGA_COARSE_STEP
    )
    omega_vals_1, scores_1 = parallel_search(omega_coarse, "粗搜索")
    idx_best_1 = np.argmin(scores_1)
    w_best_1 = omega_vals_1[idx_best_1]

    print(f"\n[Level 2] 细搜索 (在 {w_best_1:.5f} +/- {OMEGA_FINE_HALF_WINDOW} 内, 单相位)")
    w_start = w_best_1 - OMEGA_FINE_HALF_WINDOW
    w_end = w_best_1 + OMEGA_FINE_HALF_WINDOW
    omega_fine = np.arange(w_start, w_end + OMEGA_FINE_STEP / 2, OMEGA_FINE_STEP)
    omega_vals_2, scores_2 = parallel_search(omega_fine, "细搜索")

    print(f"\n[Level 3] 相位鲁棒精筛 ({N_PHASE_SAMPLES} 相位)")
    omega_opt, worst_rms, mean_rms, variation, rms_arr = phase_robust_search(omega_vals_2, scores_2)

    print(f"\n{'=' * 60}")
    print(f"最优凸轮角速度 (相位鲁棒):")
    print(f"  omega* = {omega_opt:.6f} rad/ms")
    print(f"         = {omega_opt * 1000:.4f} rad/s")
    print(f"         = {omega_opt * 1000 / (2 * np.pi) * 60:.2f} rpm")
    print(f"  worst_RMS = {worst_rms:.4f} MPa (最差相位)")
    print(f"  mean_RMS  = {mean_rms:.4f} MPa (8相位平均)")
    print(f"  phase_variation = {variation:.1f}%")
    print(f"{'=' * 60}")
    return omega_opt, worst_rms, omega_vals_1, scores_1, omega_vals_2, scores_2


def setup_params(
    phi_grid,
    y_cam,
    dy_cam,
    y_max,
    inv_dphi,
    P_fine,
    rho_fine,
    dP_inv,
    n_P_grid,
    rho_low,
    t_inj,
    a_inj,
    inv_dt_inj,
):
    global _PARAMS
    _PARAMS = {
        "phi_grid": phi_grid,
        "y_cam": y_cam,
        "dy_cam": dy_cam,
        "y_max": y_max,
        "inv_dphi": inv_dphi,
        "P_fine": P_fine,
        "rho_fine": rho_fine,
        "dP_inv": dP_inv,
        "n_P_grid": n_P_grid,
        "rho_low": rho_low,
        "t_inj": t_inj,
        "a_inj": a_inj,
        "inv_dt_inj": inv_dt_inj,
    }


# 第7部分：验证模块


# 第8部分：导出


def export_to_xlsx(t_record, P_record, filepath):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "第二问"
    ws.cell(row=1, column=1, value=None)
    ws.cell(row=1, column=2, value="高压油管压力值(MPa)")
    for i, (t, p) in enumerate(zip(t_record, P_record)):
        ws.cell(row=i + 2, column=1, value=f"{int(t)} ms")
        ws.cell(row=i + 2, column=2, value=round(float(p), 4))
    wb.save(filepath)
    print(f"  结果已保存至: {filepath}")


# 第9部分：主入口


def main():
    mp.freeze_support()
    if mp.get_start_method(allow_none=True) != "spawn":
        try:
            mp.set_start_method("spawn")
        except RuntimeError:
            pass

    t_start = time_module.time()
    BASE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Data")
    OUTPUT_DIR = os.path.join(os.path.dirname(BASE_DIR), "outputs", "q2")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 60)
    print("2019 CUMCM A题 第二问：凸轮角速度相位鲁棒优化")
    print(f"仿真参数: dt={DT_BASE}ms, T_search={T_TOTAL_SEARCH}ms, {N_WORKERS}核并行")
    print("=" * 60)

    # --- Step 1: 加载数据 ---
    print("\n[Step 1/7] 加载附件数据...")
    theta, r, r_spline = load_cam_profile(os.path.join(BASE_DIR, "附件1-凸轮边缘曲线.xlsx"))
    t_raw, h_raw, h_pchip = load_needle_valve_data(
        os.path.join(BASE_DIR, "附件2-针阀运动曲线.xlsx")
    )
    P_data, E_data = load_elastic_modulus(os.path.join(BASE_DIR, "附件3-弹性模量与压力.xlsx"))

    # --- Step 2: 燃料物性 ---
    print("\n[Step 2/7] 构建燃料物性映射...")
    P_fine, rho_fine, rho_low = build_rho_p_mapping(P_data, E_data)
    dP_inv = 1.0 / (P_fine[1] - P_fine[0])
    n_P_grid = len(P_fine)

    # --- Step 3: 预计算或加载缓存 ---
    print("\n[Step 3/7] 预计算凸轮运动学与喷油器表...")
    cam_cache = os.path.join(OUTPUT_DIR, "cam_lookup.npz")
    inj_cache = os.path.join(OUTPUT_DIR, "injector_table.npz")
    if os.path.exists(cam_cache) and os.path.exists(inj_cache):
        (phi_grid, y_cam, dy_cam, y_max, inv_dphi, t_inj, a_inj, inv_dt_inj) = load_precomputed(
            cam_cache, inj_cache
        )
    else:
        print("  未找到缓存，重新计算...")
        phi_grid, y_cam, dy_cam, y_max, inv_dphi = precompute_cam_lift(r_spline)
        t_inj, a_inj, inv_dt_inj = build_injector_table(t_raw, h_raw, h_pchip)
        save_precomputed(
            phi_grid, y_cam, dy_cam, y_max, inv_dphi, t_inj, a_inj, inv_dt_inj, cam_cache, inj_cache
        )

    # --- Step 4: 初始化优化模块 ---
    print("\n[Step 4/7] 初始化优化模块...")
    setup_params(
        phi_grid,
        y_cam,
        dy_cam,
        y_max,
        inv_dphi,
        P_fine,
        rho_fine,
        dP_inv,
        n_P_grid,
        rho_low,
        t_inj,
        a_inj,
        inv_dt_inj,
    )

    # --- Step 5: JIT 预热 ---
    print("\n[Step 5/7] 预热 Numba JIT 编译...")
    print("  运行短仿真 (100ms) 触发 JIT 编译...")
    t0 = time_module.time()
    _, _, _ = simulate_score(
        0.030,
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
        use_rk4=False,
    )
    print(f"  JIT 预热完成，耗时 {time_module.time() - t0:.1f}s")

    # --- Step 6: 搜索最优 ω ---
    print("\n[Step 6/7] 搜索最优 omega...")
    omega_opt, rms_opt, w1, s1, w2, s2 = three_level_search_robust()

    # --- Step 8: 最终仿真与输出 ---
    print("\n[Step 7/7] 最终仿真 (RK4, 20000ms)...")
    print(f"  使用最优 omega = {omega_opt:.6f} rad/ms")
    t0 = time_module.time()
    t_rec, P_rec, m_in, m_out, rms_final = simulate_full(
        omega_opt,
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
        use_rk4=True,
    )
    print(f"  最终仿真完成，耗时 {time_module.time() - t0:.1f}s")

    mask_steady = t_rec >= T_STEADY_START
    P_steady = P_rec[mask_steady]
    if len(P_steady) > 0:
        print(f"\n  稳态统计 ({T_STEADY_START:.0f}~{T_TOTAL_FINAL:.0f} ms):")
        print(f"    平均压力:  {np.mean(P_steady):.2f} MPa")
        print(f"    压力最大值: {np.max(P_steady):.2f} MPa")
        print(f"    压力最小值: {np.min(P_steady):.2f} MPa")
        print(f"    波动范围:   {np.max(P_steady) - np.min(P_steady):.2f} MPa")
        print(f"    RMS 偏差:  {np.sqrt(np.mean((P_steady - 100) ** 2)):.4f} MPa")
        print(f"    标准差:     {np.std(P_steady):.4f} MPa")

    output_path = os.path.join(OUTPUT_DIR, "result2.xlsx")
    export_to_xlsx(t_rec, P_rec, output_path)

    elapsed = time_module.time() - t_start
    print(f"\n{'=' * 60}")
    print(f"全部完成! 总耗时: {elapsed:.1f}s ({elapsed / 60:.1f}min)")
    print(f"")
    print(f"  最优凸轮角速度 (相位鲁棒):")
    print(f"    omega* = {omega_opt:.6f} rad/ms")
    print(f"           = {omega_opt * 1000:.4f} rad/s")
    print(f"           = {omega_opt * 1000 / (2 * np.pi) * 60:.2f} rpm")
    print(f"    worst_RMS = {rms_opt:.4f} MPa (最差相位)")
    print(f"")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
