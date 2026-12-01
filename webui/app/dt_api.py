# -*- coding: utf-8 -*-
"""数字孪生分解 API：人群 × 设备 二维可解释分解（点击人群联动）"""
from __future__ import annotations
import numpy as np
import pandas as pd

from .state import Runtime
from .config import SEQ_LEN


def _window_weather(rt: Runtime, mode: str = 'next24', date: str | None = None):
    """返回 (weather_df, 时间标签数组, 是否未来窗口)"""
    if mode == 'date' and date:
        d0 = pd.to_datetime(date)
        d1 = d0 + pd.Timedelta(days=1)
        idx = np.where((rt.datetime >= d0) & (rt.datetime < d1))[0]
        if len(idx) == 0:
            raise ValueError(f'数据范围内无 {date}，可用范围 '
                             f'{rt.datetime[0].date()} ~ {rt.datetime[-1].date()}')
        idx = idx[:24]
        wdf = pd.DataFrame({
            'temp': rt.temp[idx], 'hour': rt.hour[idx],
            'month': rt.month[idx],
            'is_weekend': rt.is_weekend[idx].astype(int),
            'is_holiday': rt.is_holiday[idx].astype(int),
            'school': rt.school_period[idx].astype(int),
            'year': [value.year for value in rt.datetime[idx]],
        })
        labels = [rt.datetime[i].strftime('%Y-%m-%d %H:%M') for i in idx]
        return wdf, labels, idx

    # next24：与负荷预测页同一外推窗口
    from .forecast import _future_features
    tss, _ = _future_features(rt, 24)
    wdf = pd.DataFrame({
        'temp': rt.temp[rt.n_total - 24: rt.n_total],
        'hour': [t.hour for t in tss],
        'month': [t.month for t in tss],
        'is_weekend': [1 if t.dayofweek >= 5 else 0 for t in tss],
        'is_holiday': [0] * 24,
        'school': [rt.school_period[rt.n_total - 1]] * 24,
        'year': [t.year for t in tss],
    })
    labels = [t.strftime('%Y-%m-%d %H:%M') for t in tss]
    return wdf, labels, None


def decomposition(rt: Runtime, mode: str = 'next24', date: str | None = None):
    wdf, labels, idx = _window_weather(rt, mode, date)
    simulated_total, breakdown = rt.engine.simulate(wdf)
    # 历史窗口以新包 dt_evo.csv 为演化总量权威值；设备分解仍取状态机占比。
    raw_total = rt.dt_baseline_raw[idx] if idx is not None else simulated_total
    n = len(raw_total)

    # 量级标定：总基线线性标定到真实负荷量级，各人群×设备按占比分摊
    scaled_total = rt.dt_scale(raw_total)
    safe = np.where(simulated_total > 0, simulated_total, 1.0)
    ratio = scaled_total / safe

    years = wdf['year'].to_numpy(dtype=float)
    ratio_rows = [rt.cfg.cohort_ratios_for_year(year) for year in years]
    cohort_ratios = {
        cohort: float(np.mean([row[cohort] for row in ratio_rows]))
        for cohort in rt.cohorts
    }
    cohort_populations = {
        cohort: int(round(rt.cfg.total_population * value))
        for cohort, value in cohort_ratios.items()
    }

    devs = rt.devices
    matrix = {}                       # {cohort: {device: [24]}}
    cohort_series = {}                # {cohort: [24]}
    device_series = {d: np.zeros(n) for d in devs}
    for c in rt.cohorts:
        dc = breakdown[c]
        csum = np.zeros(n)
        matrix[c] = {}
        for d in devs:
            v = dc[d] * ratio
            matrix[c][d] = [round(float(x), 1) for x in v]
            csum += v
            device_series[d] += v
        cohort_series[c] = [round(float(x), 1) for x in csum]

    return {
        'mode': mode,
        'date': date,
        'timestamps': labels,
        'cohorts': rt.cohorts,
        'devices': devs,
        'cohort_ratios': cohort_ratios,
        'cohort_populations': cohort_populations,
        'device_power': rt.cfg.device_power,
        'cohort_series': cohort_series,
        'device_series': {d: [round(float(x), 1) for x in device_series[d]]
                          for d in devs},
        'breakdown': matrix,
        'total_scaled': [round(float(x), 1) for x in scaled_total],
        'total_raw': [round(float(x), 1) for x in raw_total],
        'peak_cohort': max(cohort_series, key=lambda c: max(cohort_series[c])),
        'note': ('历史总量来自 dt_evo.csv；人群比例按 2015—2020 模型端点随年份演化，'
                 '设备贡献由行为状态机分摊。该比例是模型参数，不代表真实人口统计。'),
    }
