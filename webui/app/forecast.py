# -*- coding: utf-8 -*-
"""预测数据服务。

主页使用材料包的 2020H1 预测 CSV；末端外推使用 v3 17 维演化孪生模型。
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd
import torch

from .config import PREDICTIONS_PATH, SEQ_LEN
from .state import Runtime


def predict_history(days: int = 14):
    """返回材料包中 2020H1 的真实值、纠偏中位数和校准区间。

    这是历史回放曲线，不调用在线模型，也不表示现实实时预测。
    """
    if not os.path.isfile(PREDICTIONS_PATH):
        raise FileNotFoundError(f'预测样例文件不存在: {PREDICTIONS_PATH}')
    frame = pd.read_csv(PREDICTIONS_PATH)
    frame['datetime'] = pd.to_datetime(frame['datetime'])
    hours = min(len(frame), max(24, int(days) * 24))
    frame = frame.tail(hours).reset_index(drop=True)
    actual = frame['y'].to_numpy(dtype=float)
    q50 = frame['q50_corr'].to_numpy(dtype=float)
    lo = frame['L_new'].to_numpy(dtype=float)
    hi = frame['U_new'].to_numpy(dtype=float)
    peak_i = int(np.argmax(q50))
    mape = float(np.mean(np.abs((actual - q50) / np.maximum(np.abs(actual), 1e-6))) * 100)
    coverage = float(np.mean((actual >= lo) & (actual <= hi)) * 100)
    return {
        'mode': 'history',
        'days': days,
        'timestamps': [value.strftime('%Y-%m-%d %H:%M') for value in frame['datetime']],
        'actual': [round(float(value), 1) for value in actual],
        'q10': [round(float(value), 1) for value in frame['q10_old']],
        'q50': [round(float(value), 1) for value in q50],
        'q90': [round(float(value), 1) for value in frame['q90_old']],
        'lo': [round(float(value), 1) for value in lo],
        'hi': [round(float(value), 1) for value in hi],
        'dt_baseline': [None] * len(frame),
        'peak': {
            'time': frame.loc[peak_i, 'datetime'].strftime('%Y-%m-%d %H:%M'),
            'value': round(float(q50[peak_i]), 1),
        },
        'metrics': {'mape': round(mape, 2), 'coverage': round(coverage, 1)},
        'half_width_mw': round(float(np.mean((hi - lo) / 2)), 1),
        'note': '历史数据末端外推演示，非现实实时预测。曲线来自 predictions_2020H1.csv；y + q50_corr + L_new/U_new。',
    }


def _cycle(hour, dow, month, weekend):
    return np.array([
        np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
        np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7),
        np.sin(2 * np.pi * month / 12), np.cos(2 * np.pi * month / 12),
        weekend,
    ])


def _feature_row(rt: Runtime, ts: pd.Timestamp, loads: list[float],
                 dt_values: list[float], is_holiday: float = 0.0) -> np.ndarray:
    """按权重包 feat_cols 顺序构造单小时 v3 特征，全部滞后量只读过去。"""
    if len(loads) < 168 or len(dt_values) < 24:
        raise ValueError('v3 推理至少需要 168 小时负荷与 24 小时孪生上下文')
    values = {
        'hour_sin': np.sin(2 * np.pi * ts.hour / 24),
        'hour_cos': np.cos(2 * np.pi * ts.hour / 24),
        'dow_sin': np.sin(2 * np.pi * ts.dayofweek / 7),
        'dow_cos': np.cos(2 * np.pi * ts.dayofweek / 7),
        'month_sin': np.sin(2 * np.pi * ts.month / 12),
        'month_cos': np.cos(2 * np.pi * ts.month / 12),
        'is_weekend': 1.0 if ts.dayofweek >= 5 else 0.0,
        'is_holiday': float(is_holiday),
        'lag_1': loads[-1], 'lag_2': loads[-2], 'lag_24': loads[-24],
        'lag_48': loads[-48], 'lag_168': loads[-168],
        'roll_mean_24': float(np.mean(loads[-24:])),
        'roll_max_24': float(np.max(loads[-24:])),
        'dt24': dt_values[-24],
    }
    return np.asarray([values[name] for name in rt.model_feat_cols], dtype=float)


def _future_features(rt: Runtime, n_steps: int):
    """保留给孪生/模拟接口的统一未来时间轴。"""
    base_ts = rt.datetime[-1]
    tss = [base_ts + pd.Timedelta(hours=k + 1) for k in range(n_steps)]
    return tss, None


def _recursive(rt: Runtime, start_ctx: int, n_steps: int,
               teacher_forcing: bool = False):
    """用 v3 的负荷动力学 + dt24 特征做滚动推理。"""
    loads = [float(v) for v in rt.load[:start_ctx]]
    dt_values = [float(v) for v in rt.dt_baseline_raw[:start_ctx]]
    if start_ctx == rt.n_total:
        target_times = [rt.datetime[-1] + pd.Timedelta(hours=k + 1)
                        for k in range(n_steps)]
        target_dt = list(_future_dt_raw(rt, n_steps))
        target_holiday = [0.0] * n_steps
    else:
        stop = min(start_ctx + n_steps, rt.n_total)
        target_times = list(rt.datetime[start_ctx:stop])
        target_dt = [float(v) for v in rt.dt_baseline_raw[start_ctx:stop]]
        target_holiday = [float(v) for v in rt.is_holiday[start_ctx:stop]]
        n_steps = len(target_times)

    raw_features = []
    for i in range(start_ctx - SEQ_LEN, start_ctx):
        history_loads = [float(v) for v in rt.load[:i]]
        history_dt = [float(v) for v in rt.dt_baseline_raw[:i]]
        raw_features.append(_feature_row(
            rt, rt.datetime[i], history_loads, history_dt, rt.is_holiday[i]))
    w_load = rt.scaler_load.transform(
        np.asarray(loads[-SEQ_LEN:], dtype=float).reshape(-1, 1))
    w_feat = rt.scaler_feat.transform(np.asarray(raw_features))
    out_norm = np.zeros((n_steps, 3))
    for k in range(n_steps):
        x = np.concatenate([w_load, w_feat], axis=1)[None]
        with torch.no_grad():
            pred = rt.model(torch.FloatTensor(x)).numpy()[0]
        out_norm[k] = pred
        if teacher_forcing and (start_ctx + k) < rt.n_total:
            next_load = float(rt.load[start_ctx + k])
        else:
            next_load = float(rt.scaler_load.inverse_transform(
                np.asarray([[pred[1]]]))[0, 0])
        next_feat = _feature_row(
            rt, target_times[k], loads, dt_values, target_holiday[k])
        loads.append(next_load)
        dt_values.append(float(target_dt[k]))
        w_load = np.vstack((w_load[1:], rt.scaler_load.transform([[next_load]])))
        w_feat = np.vstack((w_feat[1:], rt.scaler_feat.transform([next_feat])))
    return out_norm


def _norm_to_mw(rt: Runtime, arr2d: np.ndarray) -> np.ndarray:
    return rt.scaler_load.inverse_transform(arr2d)


def predict_next24(rt: Runtime, hours: int = 24):
    start_ctx = rt.n_total
    tss, _ = _future_features(rt, hours)
    out_norm = _recursive(rt, start_ctx, hours)
    q10 = _norm_to_mw(rt, out_norm[:, [0]]).flatten()
    q50 = _norm_to_mw(rt, out_norm[:, [1]]).flatten()
    q90 = _norm_to_mw(rt, out_norm[:, [2]]).flatten()
    lo, hi = np.minimum(q10, q90), np.maximum(q10, q90)

    peak_i = int(np.argmax(q50))
    # 历史上下文（最近 48h 真实值）
    h0 = rt.n_total - 48
    return {
        'mode': 'next24',
        'timestamps': [t.strftime('%Y-%m-%d %H:%M') for t in tss],
        'q10': [round(v, 1) for v in q10],
        'q50': [round(v, 1) for v in q50],
        'q90': [round(v, 1) for v in q90],
        'lo': [round(v, 1) for v in lo],
        'hi': [round(v, 1) for v in hi],
        'dt_baseline': [round(float(rt.dt_scale(v)), 1) for v in
                        _future_dt_raw(rt, hours)],
        'peak': {'time': tss[peak_i].strftime('%Y-%m-%d %H:%M'),
                 'value': round(float(q50[peak_i]), 1)},
        'half_width_mw': round(float(np.mean(hi - q50)), 1),
        'history': {
            'timestamps': [rt.datetime[i].strftime('%Y-%m-%d %H:%M')
                           for i in range(h0, rt.n_total)],
            'load': [round(float(rt.load[i]), 1) for i in range(h0, rt.n_total)],
            'dt_baseline': [round(float(rt.dt_baseline[i]), 1)
                            for i in range(h0, rt.n_total)],
        },
        'note': ('历史数据末端外推演示，非现实实时预测。v3 模型使用 17 维输入，'
                 '气象不进入 LSTM；dt24 来自演化孪生。'),
    }


def _future_dt_raw(rt: Runtime, hours: int, cohort_year: int | None = None) -> np.ndarray:
    last = rt.n_total - 1
    base_ts = rt.datetime[last]
    wdf = pd.DataFrame({
        'temp': [rt.temp[last - SEQ_LEN + 1 + (k % SEQ_LEN)] for k in range(hours)],
        'hum': [rt.hum[last - SEQ_LEN + 1 + (k % SEQ_LEN)] for k in range(hours)],
        'wind': [rt.wind[last - SEQ_LEN + 1 + (k % SEQ_LEN)] for k in range(hours)],
        'hour': [(base_ts + pd.Timedelta(hours=k + 1)).hour for k in range(hours)],
        'month': [(base_ts + pd.Timedelta(hours=k + 1)).month for k in range(hours)],
        'is_weekend': [1 if (base_ts + pd.Timedelta(hours=k + 1)).dayofweek >= 5 else 0
                       for k in range(hours)],
        'is_holiday': [0] * hours,
        'school': [rt.school_period[last]] * hours,
        'year': [(cohort_year if cohort_year is not None else
                  (base_ts + pd.Timedelta(hours=k + 1)).year) for k in range(hours)],
    })
    raw, _ = rt.engine.simulate(wdf)
    return raw


def predict_backtest(rt: Runtime, days: int = 7):
    """v3 模型滚动一步回测，仅供接口核查，不替代四窗口成绩单。"""
    n = min(days * 24, rt.n_total - SEQ_LEN)
    start = rt.n_total - n
    out_norm = _recursive(rt, start, n, teacher_forcing=True)

    q10 = _norm_to_mw(rt, out_norm[:, [0]]).flatten()
    q50 = _norm_to_mw(rt, out_norm[:, [1]]).flatten()
    q90 = _norm_to_mw(rt, out_norm[:, [2]]).flatten()
    lo, hi = np.minimum(q10, q90), np.maximum(q10, q90)
    y_true = rt.load[start: rt.n_total]

    mask = np.abs(y_true) > 1e-6
    mae = float(np.mean(np.abs(y_true - q50)))
    mape = float(np.mean(np.abs((y_true[mask] - q50[mask]) / y_true[mask])) * 100)
    coverage = float(np.mean((y_true >= lo) & (y_true <= hi)))
    peak_i = int(np.argmax(q50))
    return {
        'mode': 'backtest',
        'days': days,
        'timestamps': [rt.datetime[i].strftime('%Y-%m-%d %H:%M')
                       for i in range(start, rt.n_total)],
        'actual': [round(float(v), 1) for v in y_true],
        'q10': [round(float(v), 1) for v in q10],
        'q50': [round(float(v), 1) for v in q50],
        'q90': [round(float(v), 1) for v in q90],
        'lo': [round(float(v), 1) for v in lo],
        'hi': [round(float(v), 1) for v in hi],
        'dt_baseline': [round(float(rt.dt_baseline[i]), 1)
                        for i in range(start, rt.n_total)],
        'peak': {'time': rt.datetime[peak_i + start].strftime('%Y-%m-%d %H:%M'),
                 'value': round(float(q50[peak_i]), 1)},
        'metrics': {'mae': round(mae, 2), 'mape': round(mape, 2),
                    'coverage': round(coverage * 100, 1)},
        'half_width_mw': round(float(np.mean(hi - q50)), 1),
        'note': 'v3 滚动一步接口核查，非四窗口正式成绩单口径。',
    }
