# -*- coding: utf-8 -*-
"""特征工程 —— 与 notebook Cell 1/5 完全一致"""
from __future__ import annotations
import numpy as np
import pandas as pd

LEGACY_WEATHER_FEATURE_COLS = [
    'hour_sin', 'hour_cos',
    'dow_sin', 'dow_cos',
    'month_sin', 'month_cos',
    'is_weekend',
    'temperature', 'humidity', 'wind_speed',
]

V3_FEATURE_COLS = [
    'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos',
    'month_sin', 'month_cos', 'is_weekend', 'is_holiday',
    'lag_1', 'lag_2', 'lag_24', 'lag_48', 'lag_168',
    'roll_mean_24', 'roll_max_24', 'dt24',
]
# 兼容旧数据准备脚本；最终部署模型使用 V3_FEATURE_COLS。
FEATURE_COLS = LEGACY_WEATHER_FEATURE_COLS


def load_raw(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df['datetime'] = pd.to_datetime(df['datetime'])
    df = df[['datetime', 'nat_demand', 'T2M_toc', 'QV2M_toc', 'W2M_toc',
             'holiday', 'school']].copy()
    df.columns = ['datetime', 'load', 'temperature', 'humidity',
                  'wind_speed', 'is_holiday', 'school_period']
    df = df[df['load'] >= 300].reset_index(drop=True)
    return df


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df['hour'] = df['datetime'].dt.hour
    df['day_of_week'] = df['datetime'].dt.dayofweek
    df['month'] = df['datetime'].dt.month
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(float)
    return df


def create_sequences(data, features, seq_length=24):
    """滑窗拼接：每个样本 = (seq_length, 1+n_feat)"""
    X, y = [], []
    for i in range(len(data) - seq_length):
        seq_load = data[i:i + seq_length]
        seq_feat = features[i:i + seq_length]
        seq = np.concatenate([seq_load, seq_feat], axis=1)
        X.append(seq)
        y.append(data[i + seq_length])
    return np.array(X), np.array(y)


def build_weather_df(df: pd.DataFrame) -> pd.DataFrame:
    """数字孪生输入表（同 notebook Cell 15）"""
    wdf = pd.DataFrame(index=df.index)
    wdf['temp'] = df['temperature'].values
    wdf['hour'] = df['datetime'].dt.hour
    wdf['month'] = df['datetime'].dt.month
    wdf['is_weekend'] = (df['datetime'].dt.dayofweek >= 5).astype(int)
    wdf['is_holiday'] = df['is_holiday'].values
    wdf['school'] = df['school_period'].values
    wdf['year'] = df['datetime'].dt.year.values
    return wdf


def build_v3_features(df: pd.DataFrame, dt_raw) -> pd.DataFrame:
    """构造最终 v3 的 16 个无泄露特征列。"""
    out = add_time_features(df.copy())
    load = out['load'].astype(float)
    out['lag_1'] = load.shift(1)
    out['lag_2'] = load.shift(2)
    out['lag_24'] = load.shift(24)
    out['lag_48'] = load.shift(48)
    out['lag_168'] = load.shift(168)
    history = load.shift(1)
    out['roll_mean_24'] = history.rolling(24).mean()
    out['roll_max_24'] = history.rolling(24).max()
    out['dt24'] = pd.Series(np.asarray(dt_raw, dtype=float), index=out.index).shift(24)
    return out
