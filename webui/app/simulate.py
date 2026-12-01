# -*- coding: utf-8 -*-
"""干预模拟：空调阈值滑杆 → 闭式瞬时计算节能量（无需重跑引擎）
原理：节能量 = Σ_人群 Σ_小时 w_空调 × (pen_old - pen_new)
其中 w_空调 在服务启动时已预计算（只依赖行为状态机，不依赖阈值）
"""
from __future__ import annotations
import numpy as np

from .state import Runtime


def _pen_cool(rt: Runtime, temp, thr):
    if temp < thr:
        return 0.0
    x = (temp - thr) * rt.cfg.ac_curve_steepness
    return rt.cfg.ac_max_penetration / (1 + np.exp(-x))


def _pen_heat(rt: Runtime, temp, thr):
    if temp > thr:
        return 0.0
    x = (thr - temp) * rt.cfg.ac_curve_steepness
    return rt.cfg.ac_max_penetration * 0.7 / (1 + np.exp(-x))


def simulate(rt: Runtime, delta: float = 1.0, window: str = 'annual',
             kind: str = 'cool', shutdown: bool = False):
    """delta: 空调阈值变化（°C，正=上调，负=下调）
    window: 'annual'=全年口径（主口径）| 'high'=高温季6-8月 | 'winter'=12-2月
            | 'summer'=兼容旧参数(同high)
            | 'forecast'=未来24h外推窗口
    kind: 'cool'=制冷阈值 | 'heat'=制热阈值
    shutdown: True 表示关闭全部空调负荷（独立明确操作，不伪装成阈值变化）
    【数据限制声明】气象使用巴拿马三城 ERA5 再分析剖面，仅用于数字孪生与干预端。
    数据剖面模拟结果，不代表真实城市节能结论。
    """
    if window == 'forecast':
        from .forecast import _future_dt_raw, _future_features
        hours = 24
        tss, _ = _future_features(rt, hours)
        # 干预实验与审计缓存使用 2015 静态人群基线；演化人群只用于 v3 预测特征。
        raw = _future_dt_raw(rt, hours, cohort_year=2015)
        times = np.array([t.strftime('%Y-%m-%d %H:%M') for t in tss])
        temps = rt.temp[rt.n_total - 24: rt.n_total][:hours]
        base_raw = raw
        w_c = rt.w_cool[:, rt.n_total - hours: rt.n_total]
        w_h = rt.w_heat[:, rt.n_total - hours: rt.n_total]
        label = '未来 24h 外推窗口（气象沿用最近 24h 观测）'
    elif window == 'high' or window == 'summer':
        mask = np.isin(rt.month, [6, 7, 8])
        times = rt.datetime[mask]
        temps = rt.temp[mask]
        base_raw = rt.sim_baseline_raw[mask]
        w_c = rt.w_cool[:, mask]
        w_h = rt.w_heat[:, mask]
        label = '高温季窗口（6-8月，数据剖面模拟）'
    elif window == 'winter':
        mask = np.isin(rt.month, [12, 1, 2])
        times = rt.datetime[mask]
        temps = rt.temp[mask]
        base_raw = rt.sim_baseline_raw[mask]
        w_c = rt.w_cool[:, mask]
        w_h = rt.w_heat[:, mask]
        label = '12-2月窗口（数据剖面模拟）'
    else:  # annual（主口径）
        times = rt.datetime
        temps = rt.temp
        base_raw = rt.sim_baseline_raw
        w_c = rt.w_cool
        w_h = rt.w_heat
        label = '全年口径（数据剖面模拟结果）'

    if shutdown:
        cool_pen = np.array([_pen_cool(rt, t, rt.cfg.ac_cool_temp_threshold) for t in temps])
        heat_pen = np.array([_pen_heat(rt, t, rt.cfg.ac_heat_temp_threshold) for t in temps])
        saving_matrix = w_c * cool_pen[None, :] + w_h * heat_pen[None, :]
        thr0 = rt.cfg.ac_cool_temp_threshold
    elif kind == 'cool':
        thr0 = rt.cfg.ac_cool_temp_threshold
        pen0 = np.array([_pen_cool(rt, t, thr0) for t in temps])
        pen1 = np.array([_pen_cool(rt, t, thr0 + delta) for t in temps])
        saving_matrix = w_c * (pen0 - pen1)[None, :]
    else:
        thr0 = rt.cfg.ac_heat_temp_threshold
        pen0 = np.array([_pen_heat(rt, t, thr0) for t in temps])
        pen1 = np.array([_pen_heat(rt, t, thr0 + delta) for t in temps])
        saving_matrix = w_h * (pen0 - pen1)[None, :]

    sav_hourly = np.sum(saving_matrix, axis=0)   # MW, 逐小时
    base_mean = float(np.mean(base_raw))
    sav_mean = float(np.mean(sav_hourly))
    pct = sav_mean / base_mean * 100 if base_mean > 0 else 0.0

    # 人群贡献占比
    cohort_sav = np.sum(saving_matrix, axis=1)
    cohort_sav = {c: round(float(v), 1) for c, v in zip(rt.cohorts, cohort_sav)}
    total_cs = sum(cohort_sav.values())
    cohort_share = {c: round(v / total_cs * 100, 1) if total_cs else 0
                    for c, v in cohort_sav.items()}

    # 24h 平均节能剖面（按小时）
    hours_of_day = [int(t.hour) if hasattr(t, 'hour') else int(t[11:13]) for t in times]
    hour_order = list(range(24))
    profile = []
    for h in hour_order:
        idx = [i for i, x in enumerate(hours_of_day) if x == h]
        profile.append({
            'hour': h,
            'savings': round(float(np.mean(sav_hourly[idx])), 2) if idx else 0,
        })

    # 代表性序列（前 240h 采样，与 notebook 展示一致）
    n_show = min(240, len(sav_hourly))
    seq = {
        'timestamps': [times[i] for i in range(n_show)],
        'baseline': [round(float(base_raw[i]), 1) for i in range(n_show)],
        'modified': [round(float(base_raw[i] - sav_hourly[i]), 1) for i in range(n_show)],
        'savings': [round(float(sav_hourly[i]), 1) for i in range(n_show)],
    }

    # 正值表示减负荷，负值表示增负荷；两种方向都报告绝对值最大的单小时变化。
    peak_i = int(np.argmax(np.abs(sav_hourly)))
    return {
        'delta': None if shutdown else delta,
        'kind': 'all_ac' if shutdown else kind,
        'shutdown': shutdown,
        'strategy_label': '关闭全部空调负荷' if shutdown else (
            '制冷阈值调整' if kind == 'cool' else '制热阈值调整'),
        'window': window, 'window_label': label,
        'threshold_base': thr0,
        'savings_mw': round(sav_mean, 1),
        'savings_pct': round(pct, 1),
        'peak_savings_mw': round(abs(float(sav_hourly[peak_i])), 1),
        'peak_change_mw': round(float(sav_hourly[peak_i]), 1),
        'peak_time': str(times[peak_i]),
        'cohort_savings': cohort_sav,
        'cohort_share': cohort_share,
        'profile': profile,
        'series': seq,
    }
