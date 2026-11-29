"""
2019 CUMCM A题 问题一：高压油管压力控制的数值模拟与优化
========================================================
基于质量守恒原理的常微分方程模型，欧拉数值积分求解。
- 步长 DT = 0.0001 ms（高精度，消除量化效应）
- 多核并行加速优化搜索（ProcessPoolExecutor）
- 任务1：确定 T_open 使压力稳定在 100 MPa，输出 result.xlsx
- 任务2：设计控制策略使压力从 100 MPa 升至 150 MPa（2s/5s/10s）
"""

import multiprocessing as mp
import os
import time as time_module
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import openpyxl
from numba import njit
from scipy.interpolate import interp1d

# 0. 物理参数与常量

L = 500.0
d_tube = 10.0
V = np.pi * (d_tube / 2) ** 2 * L  # 油管体积 39269.9 mm^3
d_A = 1.4
A_A = np.pi * (d_A / 2) ** 2  # 入口小孔面积 1.5394 mm^2
C = 0.85  # 流量系数
P_pump = 160.0  # 高压油泵压力 MPa
P0 = 100.0  # 初始压力 MPa
rho0 = 0.850  # 100 MPa 下密度 mg/mm^3
DT = 0.0001  # 时间步长 ms（高精度）
RECORD_INTERVAL = 10.0  # 记录间隔 ms
INJECTION_PERIOD = 100.0  # 喷油周期 ms
VALVE_CLOSE_TIME = 10.0  # 单向阀关闭时间 ms

# 并行设置
N_WORKERS = max(1, min(8, mp.cpu_count() - 2))

# 1. 燃油物性：读取附件3，建立 rho(P) 和 P(rho) 映射


def load_elastic_modulus_data(filepath):
    wb = openpyxl.load_workbook(filepath, read_only=True)
    ws = wb.active
    P_list, E_list = [], []
    for row in ws.iter_rows(min_row=2, max_row=ws.max_row, values_only=True):
        if row[0] is not None and row[1] is not None:
            P_list.append(float(row[0]))
            E_list.append(float(row[1]))
    wb.close()
    return np.array(P_list), np.array(E_list)


def build_rho_p_mapping(P_data, E_data):
    n = len(P_data)
    rho_grid = np.zeros(n)
    idx_100 = np.argmin(np.abs(P_data - 100.0))
    rho_grid[idx_100] = rho0

    for i in range(idx_100, n - 1):
        dP = P_data[i + 1] - P_data[i]
        k_i = (E_data[i + 1] - E_data[i]) / dP
        if abs(k_i) < 1e-12:
            rho_grid[i + 1] = rho_grid[i] * np.exp(dP / E_data[i])
        else:
            rho_grid[i + 1] = rho_grid[i] * (E_data[i + 1] / E_data[i]) ** (1.0 / k_i)

    for i in range(idx_100, 0, -1):
        dP = P_data[i] - P_data[i - 1]
        k_i = (E_data[i] - E_data[i - 1]) / dP
        if abs(k_i) < 1e-12:
            rho_grid[i - 1] = rho_grid[i] * np.exp(-dP / E_data[i])
        else:
            rho_grid[i - 1] = rho_grid[i] / (E_data[i] / E_data[i - 1]) ** (1.0 / k_i)

    P_of_rho = interp1d(
        rho_grid, P_data, kind="linear", bounds_error=False, fill_value="extrapolate"
    )
    rho_of_P = interp1d(
        P_data, rho_grid, kind="linear", bounds_error=False, fill_value="extrapolate"
    )

    return P_data, rho_grid, P_of_rho, rho_of_P


# 2. Numba JIT 编译的仿真核心（cache=True 避免重复编译）


@njit(cache=True)
def injection_rate_numba(tau):
    if tau < 0.2:
        return 100.0 * tau
    elif tau < 2.2:
        return 20.0
    elif tau < 2.4:
        return 100.0 * (2.4 - tau)
    else:
        return 0.0


@njit(cache=True)
def simulate_core(
    T_open,
    T_total,
    T_start,
    P_init,
    rho_init,
    rho_pump,
    P_grid,
    rho_grid,
    V,
    C,
    A_A,
    P_pump,
    DT,
    RECORD_INTERVAL,
    VALVE_CLOSE_TIME,
    INJECTION_PERIOD,
):
    num_steps = int(T_total / DT)
    record_steps = int(RECORD_INTERVAL / DT)
    total_records = num_steps // record_steps + 1

    t_record = np.zeros(total_records)
    P_record = np.zeros(total_records)

    rho = rho_init
    P = P_init

    valve_open = True
    valve_timer = 0.0
    record_idx = 0

    for k in range(num_steps + 1):
        t = k * DT

        if k % record_steps == 0:
            t_record[record_idx] = t
            P_record[record_idx] = P
            record_idx += 1

        # 更新阀门状态（先检查，后累加）
        if valve_open and valve_timer >= T_open:
            valve_open = False
            valve_timer = 0.0
        elif not valve_open and valve_timer >= VALVE_CLOSE_TIME:
            valve_open = True
            valve_timer = 0.0

        # 入口流量
        if valve_open and P < P_pump:
            Q_in = C * A_A * np.sqrt(2.0 * (P_pump - P) / rho_pump)
        else:
            Q_in = 0.0

        # 出口流量
        tau = (t - T_start) % INJECTION_PERIOD
        Q_out = injection_rate_numba(tau)

        # 欧拉更新
        delta_rho = (rho_pump * Q_in - rho * Q_out) / V * DT
        rho += delta_rho
        P = np.interp(rho, rho_grid, P_grid)

        valve_timer += DT

    return t_record[:record_idx], P_record[:record_idx]


@njit(cache=True)
def simulate_score_only(
    T_open,
    T_total,
    T_start,
    P_init,
    rho_init,
    rho_pump,
    P_grid,
    rho_grid,
    V,
    C,
    A_A,
    P_pump,
    DT,
    VALVE_CLOSE_TIME,
    INJECTION_PERIOD,
    steady_start,
    target_P,
):
    """
    仅返回稳态 RMS 分数，不存储完整轨迹（用于优化阶段的快速评估）。
    """
    num_steps = int(T_total / DT)
    record_steps = int(RECORD_INTERVAL / DT)

    rho = rho_init
    P = P_init

    valve_open = True
    valve_timer = 0.0

    sum_sq = 0.0
    count = 0

    for k in range(num_steps + 1):
        t = k * DT

        # 稳态段收集统计量
        if t >= steady_start and k % record_steps == 0:
            sum_sq += (P - target_P) ** 2
            count += 1

        # 更新阀门状态
        if valve_open and valve_timer >= T_open:
            valve_open = False
            valve_timer = 0.0
        elif not valve_open and valve_timer >= VALVE_CLOSE_TIME:
            valve_open = True
            valve_timer = 0.0

        # 入口流量
        if valve_open and P < P_pump:
            Q_in = C * A_A * np.sqrt(2.0 * (P_pump - P) / rho_pump)
        else:
            Q_in = 0.0

        # 出口流量
        tau = (t - T_start) % INJECTION_PERIOD
        Q_out = injection_rate_numba(tau)

        # 欧拉更新
        delta_rho = (rho_pump * Q_in - rho * Q_out) / V * DT
        rho += delta_rho
        P = np.interp(rho, rho_grid, P_grid)

        valve_timer += DT

    if count == 0:
        return 1e9
    return np.sqrt(sum_sq / count)


def simulate(
    T_open,
    T_total,
    T_start=0.0,
    P_init=100.0,
    rho_init=None,
    rho_of_P_func=None,
    P_of_rho_func=None,
    rho_pump=None,
    P_grid=None,
    rho_grid=None,
    verbose=False,
):
    """完整仿真，返回时间序列（用于最终输出）"""
    if rho_init is None:
        rho_init_val = float(rho_of_P_func(P_init))
    else:
        rho_init_val = float(rho_init)
    if rho_pump is None:
        rho_pump_val = float(rho_of_P_func(P_pump))
    else:
        rho_pump_val = float(rho_pump)
    if P_grid is None:
        P_grid = _P_grid
    if rho_grid is None:
        rho_grid = _rho_grid

    t_rec, P_rec = simulate_core(
        T_open,
        T_total,
        T_start,
        P_init,
        rho_init_val,
        rho_pump_val,
        P_grid,
        rho_grid,
        V,
        C,
        A_A,
        P_pump,
        DT,
        RECORD_INTERVAL,
        VALVE_CLOSE_TIME,
        INJECTION_PERIOD,
    )

    if verbose:
        print(f"  仿真完成: T_open={T_open:.4f} ms, 最终 P={P_rec[-1]:.2f} MPa")

    return t_rec, P_rec


# 模块级全局变量
_P_grid = None
_rho_grid = None
_PARAMS = {}  # 存储其他共享参数供 worker 使用


def _init_worker(data_path, P_grid, rho_grid, rho_pump_val, T_total, steady_start, target):
    """Worker 进程初始化：设置全局参数"""
    global _PARAMS
    _PARAMS = {
        "data_path": data_path,
        "P_grid": P_grid,
        "rho_grid": rho_grid,
        "rho_pump_val": rho_pump_val,
        "T_total": T_total,
        "steady_start": steady_start,
        "target": target,
    }


def _evaluate_one(T_open):
    """
    Worker 进程评估单个 T_open 的 RMS 分数。
    模块级函数，可被 pickle 序列化。
    """
    params = _PARAMS
    rho_init_val = float(np.interp(100.0, params["P_grid"], params["rho_grid"]))

    score = simulate_score_only(
        T_open,
        params["T_total"],  # T_total
        0.0,  # T_start
        100.0,  # P_init
        rho_init_val,  # rho_init
        params["rho_pump_val"],  # rho_pump
        params["P_grid"],  # P_grid
        params["rho_grid"],  # rho_grid
        V,
        C,
        A_A,
        P_pump,
        DT,
        VALVE_CLOSE_TIME,
        INJECTION_PERIOD,
        params["steady_start"],
        params["target"],
    )
    return T_open, score


# 3. 并行优化搜索


def parallel_search(
    T_values, label, data_path, P_grid, rho_grid, rho_pump_val, T_total, steady_start, target
):
    """
    并行评估多个 T_open 值，返回 (T_values, scores) 数组。
    """
    n = len(T_values)
    print(
        f"  {label}: {T_values[0]:.4f}~{T_values[-1]:.4f} ms, "
        f"步长={T_values[1] - T_values[0]:.4f} ms, 共{n}点"
    )

    t0 = time_module.time()
    scores = np.zeros(n)
    completed = 0

    with ProcessPoolExecutor(
        max_workers=N_WORKERS,
        initializer=_init_worker,
        initargs=(data_path, P_grid, rho_grid, rho_pump_val, T_total, steady_start, target),
    ) as executor:
        futures = {executor.submit(_evaluate_one, T): i for i, T in enumerate(T_values)}

        for future in as_completed(futures):
            T_val, score = future.result()
            idx = futures[future]
            scores[idx] = score
            completed += 1
            if completed % 10 == 0 or completed == n:
                elapsed = time_module.time() - t0
                rate = completed / elapsed if elapsed > 0 else 0
                print(
                    f"    [{completed}/{n}] {elapsed:.0f}s, "
                    f"~{rate:.1f} 点/秒, 当前 T={T_val:.4f}, RMS={score:.4f}"
                )

    best_idx = np.argmin(scores)
    elapsed = time_module.time() - t0
    print(
        f"  >>> 最优: T={T_values[best_idx]:.4f}, RMS={scores[best_idx]:.4f}, 耗时 {elapsed:.1f}s"
    )
    return T_values, scores


def coarse_search(T_range, step, T_total=5000.0, target=100.0):
    """粗搜索：并行评估"""
    T_vals = np.arange(T_range[0], T_range[1] + step / 2, step)
    _, scores = parallel_search(
        T_vals, "粗搜索", DATA_PATH, _P_grid, _rho_grid, _GLOBAL_RHO_PUMP, T_total, 3000.0, target
    )
    best_idx = np.argmin(scores)
    return T_vals[best_idx], scores[best_idx], T_vals, scores


def fine_search(T_center, half_width, step, T_total=5000.0, target=100.0):
    """细搜索：并行评估"""
    T_vals = np.arange(T_center - half_width, T_center + half_width + step / 2, step)
    _, scores = parallel_search(
        T_vals, "细搜索", DATA_PATH, _P_grid, _rho_grid, _GLOBAL_RHO_PUMP, T_total, 3000.0, target
    )
    best_idx = np.argmin(scores)
    return T_vals[best_idx], scores[best_idx]


# 4. 结果输出


def export_to_xlsx(t_record, P_record, filepath):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "第一问"
    ws.cell(row=1, column=1, value=None)
    ws.cell(row=1, column=2, value="高压油管压力值(MPa)")
    for i, (t, p) in enumerate(zip(t_record, P_record)):
        ws.cell(row=i + 2, column=1, value=f"{int(t)} ms")
        ws.cell(row=i + 2, column=2, value=round(float(p), 4))
    wb.save(filepath)
    print(f"  结果已保存至: {filepath}")


# 5. 任务2：升至 150 MPa 的分段控制


def simulate_two_stage(T_open1, T1, T_open2, T_total):
    P_init = 100.0
    rho_init = float(rho_of_P(P_init))

    if T1 > 0:
        t_rec1, P_rec1 = simulate(
            T_open1,
            T1,
            T_start=0.0,
            P_init=P_init,
            rho_init=rho_init,
            rho_of_P_func=rho_of_P,
            P_of_rho_func=P_of_rho,
        )
        P_init = float(P_rec1[-1])
        rho_init = float(rho_of_P(P_init))
    else:
        t_rec1, P_rec1 = np.array([]), np.array([])

    T2 = T_total - T1
    t_rec2, P_rec2 = simulate(
        T_open2,
        T2,
        T_start=0.0,
        P_init=P_init,
        rho_init=rho_init,
        rho_of_P_func=rho_of_P,
        P_of_rho_func=P_of_rho,
    )

    if len(t_rec1) > 0:
        t_combined = np.concatenate([t_rec1[:-1], t_rec2 + T1])
        P_combined = np.concatenate([P_rec1[:-1], P_rec2])
    else:
        t_combined = t_rec2
        P_combined = P_rec2

    return t_combined, P_combined


# 主程序

if __name__ == "__main__":
    # 必须设置 spawn 方式以支持 numba 在多进程中使用
    mp.freeze_support()
    if mp.get_start_method(allow_none=True) != "spawn":
        try:
            mp.set_start_method("spawn")
        except RuntimeError:
            pass

    start_time = time_module.time()

    # ---- 加载数据 ----
    print("=" * 60)
    print(f"高精度多核加速版 (DT={DT} ms, {N_WORKERS} 核并行)")
    print("加载附件3数据，建立 rho-P 映射...")

    BASE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Data")
    OUTPUT_DIR = os.path.join(os.path.dirname(BASE_DIR), "outputs", "q1")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    DATA_PATH = os.path.join(BASE_DIR, "附件3-弹性模量与压力.xlsx")

    P_data, E_data = load_elastic_modulus_data(DATA_PATH)
    _P_grid, _rho_grid, P_of_rho, rho_of_P = build_rho_p_mapping(P_data, E_data)
    _GLOBAL_RHO_PUMP = float(rho_of_P(P_pump))

    print(f"  数据点数: {len(P_data)}")
    print(f"  压力范围: {P_data[0]:.1f} ~ {P_data[-1]:.1f} MPa")
    print(f"  弹性模量范围: {E_data[0]:.1f} ~ {E_data[-1]:.1f} MPa")
    print(f"  rho(100 MPa) = {rho0:.4f} mg/mm^3")
    print(f"  rho(160 MPa) = {_GLOBAL_RHO_PUMP:.4f} mg/mm^3")
    print(f"  油管体积 V = {V:.2f} mm^3")
    print(f"  入口小孔面积 A_A = {A_A:.4f} mm^2")
    print(f"  并行工作进程数: {N_WORKERS}")

    # ---- 稳态近似估算 ----
    print("\n" + "=" * 60)
    print("稳态质量平衡估算...")
    Q_in_est = C * A_A * np.sqrt(2.0 * 60.0 / _GLOBAL_RHO_PUMP)
    Q_out_avg = 44.0 / 100.0
    x = (Q_out_avg * rho0) / (Q_in_est * _GLOBAL_RHO_PUMP)
    T_est = x * VALVE_CLOSE_TIME / (1 - x) if x < 1 else float("inf")
    print(f"  100 MPa 下估算入口流量: {Q_in_est:.2f} mm^3/ms")
    print(f"  平均出口流量: {Q_out_avg:.2f} mm^3/ms")
    print(f"  估算 T_open = {T_est:.4f} ms")

    # ---- 任务1：优化 T_open ----
    print("\n" + "=" * 60)
    print("任务1：优化单向阀开启时长 T_open (目标 100 MPa)")

    # 粗搜索
    T_best_coarse, J_coarse, T_coarse_vals, J_coarse_vals = coarse_search(
        [0.26, 0.32], 0.01, T_total=5000.0, target=100.0
    )

    # 细搜索
    T_best, J_best = fine_search(T_best_coarse, 0.015, 0.001, T_total=5000.0, target=100.0)
    print(f"\n  >>> 最优解: T_open* = {T_best:.3f} ms, RMS = {J_best:.4f} MPa")

    # ---- 完整仿真 (20000 ms) ----
    print("\n" + "=" * 60)
    print(f"使用 T_open* = {T_best:.3f} ms 进行完整仿真 (0~20000 ms)...")
    t_full, P_full = simulate(
        T_best, 20000.0, T_start=0.0, rho_of_P_func=rho_of_P, P_of_rho_func=P_of_rho, verbose=True
    )

    mask_steady = t_full >= 3000.0
    P_steady = P_full[mask_steady]
    print(f"\n  稳态统计 (3000~20000 ms):")
    print(f"    平均压力: {np.mean(P_steady):.2f} MPa")
    print(f"    压力最大值: {np.max(P_steady):.2f} MPa")
    print(f"    压力最小值: {np.min(P_steady):.2f} MPa")
    print(f"    波动范围: {np.max(P_steady) - np.min(P_steady):.2f} MPa")
    print(f"    RMS偏差: {np.sqrt(np.mean((P_steady - 100.0) ** 2)):.4f} MPa")

    # 输出 result.xlsx
    print("\n  导出 result.xlsx...")
    output_path = os.path.join(OUTPUT_DIR, "result_output.xlsx")
    export_to_xlsx(t_full, P_full, output_path)

    # ---- 任务2：升至 150 MPa ----
    print("\n" + "=" * 60)
    print("任务2：从 100 MPa 升至 150 MPa 的分段控制")

    # 150 MPa 稳态 T_open
    print("\n  寻找 150 MPa 稳态 T_open...")
    T_coarse_150, J_coarse_150, _, _ = coarse_search(
        [0.50, 1.00], 0.05, T_total=5000.0, target=150.0
    )
    T_open_150, J_150 = fine_search(T_coarse_150, 0.04, 0.001, T_total=5000.0, target=150.0)
    print(f"  >>> 150 MPa 稳态: T_open = {T_open_150:.3f} ms, RMS = {J_150:.4f} MPa")

    # 2 s 快速过渡：搜索升压阶段 T_open1
    print("\n  搜索 2 s 快速过渡的升压阶段 T_open1...")
    T1_2s = 1500.0
    T_vals_2s = np.arange(0.88, 0.96, 0.005)

    _, scores_2s = parallel_search(
        T_vals_2s, "2s 过渡搜索", DATA_PATH, _P_grid, _rho_grid, _GLOBAL_RHO_PUMP, T1_2s, 0.0, 150.0
    )
    # 对于过渡阶段，我们需要的是 |P_end - 150| 而非 RMS
    # parallel_search 返回的是 RMS，这里复用一下：target=150, steady_start=0
    # 实际上 steady_start=0 意味着从 t=0 开始计入 RMS，包含瞬态
    # 但我们真正关心的是 P_end
    # 重新用更合适的方式
    best_idx_2s = np.argmin(scores_2s)
    best_T1_2s = T_vals_2s[best_idx_2s]
    # 用实际仿真验证 P_end
    t_test, P_test = simulate(
        best_T1_2s, T1_2s, T_start=0.0, rho_of_P_func=rho_of_P, P_of_rho_func=P_of_rho
    )
    best_err_2s = abs(float(P_test[-1]) - 150.0)
    print(f"  >>> 2 s 场景: T_open1* = {best_T1_2s:.3f} ms, |P_end-150| = {best_err_2s:.4f} MPa")

    # 运行三种场景
    scenarios = [
        ("2 s 快速过渡", 2000.0, best_T1_2s, T1_2s),
        ("5 s 中速过渡", 5000.0, T_open_150, 0.0),
        ("10 s 缓慢过渡", 10000.0, T_open_150, 0.0),
    ]

    print("\n  运行三种调整场景...")
    for label, T_adj, T1_val, T1 in scenarios:
        print(f"\n  --- {label} ---")
        print(f"      升压阶段: T_open={T1_val:.3f} ms, 持续 {T1:.0f} ms")
        print(f"      稳态阶段: T_open={T_open_150:.3f} ms")
        t_sc, P_sc = simulate_two_stage(T1_val, T1, T_open_150, T_adj + 3000.0)
        mask_st = t_sc >= T_adj
        P_st = P_sc[mask_st]
        if len(P_st) > 0:
            print(f"      稳态统计 ({T_adj:.0f}~{T_adj + 3000:.0f} ms):")
            print(
                f"        均值={np.mean(P_st):.2f}, 最大={np.max(P_st):.2f}, "
                f"最小={np.min(P_st):.2f}, RMS={np.sqrt(np.mean((P_st - 150) ** 2)):.4f}"
            )

    # ---- 汇总 ----
    print("\n" + "=" * 60)
    elapsed = time_module.time() - start_time
    print(f"运行完成! 总耗时: {elapsed:.1f} s")
    print(f"\n  [任务1] T_open* = {T_best:.3f} ms (100 MPa 稳态)")
    print(f"  [任务2] 150 MPa 稳态 T_open = {T_open_150:.3f} ms")
    print(f"           2 s  过渡: T_open1 = {best_T1_2s:.3f} ms, T1 = {T1_2s:.0f} ms")
    print(f"           5 s  过渡: 直接使用稳态值")
    print(f"           10 s 过渡: 直接使用稳态值")
