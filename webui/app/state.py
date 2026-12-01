# -*- coding: utf-8 -*-
"""运行时状态：加载缓存（启动一次，全局复用）"""
from __future__ import annotations
import json
import os
import numpy as np
import pandas as pd

from .config import CACHE_DIR, DT_EVO_PATH, MODEL_PATH
from .model import load_model_bundle
from .dt_engine import DTConfig, DigitalTwinEngine


class EmbeddedMinMaxScaler:
    """只实现推理所需的 sklearn MinMaxScaler 变换，参数来自 v3 权重包。"""
    def __init__(self, min_values, scale_values):
        self.min_ = np.asarray(min_values, dtype=float)
        self.scale_ = np.asarray(scale_values, dtype=float)

    def transform(self, values):
        arr = np.asarray(values, dtype=float)
        return arr * self.scale_ + self.min_

    def inverse_transform(self, values):
        arr = np.asarray(values, dtype=float)
        return (arr - self.min_) / self.scale_


class Runtime:
    """保存所有从 cache 加载的数组/对象与模型"""
    def __init__(self):
        d = np.load(os.path.join(CACHE_DIR, 'data.npz'))
        self.datetime = pd.to_datetime(d['datetime'].astype('datetime64[s]'))
        self.load = d['load']
        self.temp = d['temp']
        self.hum = d['hum']
        self.wind = d['wind']
        self.is_holiday = d['is_holiday']
        self.school_period = d['school_period']
        self.hour = d['hour']
        self.dow = d['dow']
        self.month = d['month']
        self.is_weekend = d['is_weekend']
        self.dt_baseline_raw = d['dt_baseline_raw']
        self.dt_baseline = d['dt_baseline']
        # 干预实验的分母与曲线沿用已审计的静态孪生缓存；v3 预测另用下方 dt_evo。
        self.sim_baseline_raw = d['dt_baseline_raw'].copy()
        self.w_cool = d['w_cool']          # (n_cohort, n_total)
        self.w_heat = d['w_heat']
        self.n_total = len(self.load)

        with open(os.path.join(CACHE_DIR, 'meta.json'), encoding='utf-8') as meta_file:
            self.meta = json.load(meta_file)
        self.cohorts = self.meta['cohorts']
        self.device_power = self.meta['device_power']
        self.devices = list(self.device_power.keys())
        self.lr_coef = self.meta['lr_coef']
        self.lr_intercept = self.meta['lr_intercept']
        self.ablation = self.meta.get('ablation', {})
        self.savings = self.meta.get('savings', {})

        # 最终 v3 部署模型；特征与缩放参数均从同一权重包读取，避免版本漂移。
        self.model, bundle = load_model_bundle(MODEL_PATH)
        self.model_input_size = int(bundle['input_size'])
        self.model_hidden_size = int(bundle['hidden'])
        self.model_feat_cols = list(bundle['feat_cols'])
        self.scaler_load = EmbeddedMinMaxScaler(bundle['scL_min'], bundle['scL_scale'])
        self.scaler_feat = EmbeddedMinMaxScaler(bundle['scF_min'], bundle['scF_scale'])

        # 演化孪生与主数据按时间戳对齐；三个低负荷异常小时已在主数据缓存中过滤。
        evo = pd.read_csv(DT_EVO_PATH)
        evo['datetime'] = pd.to_datetime(evo['datetime'])
        evo_map = evo.set_index('datetime')['dt_raw']
        aligned = evo_map.reindex(self.datetime)
        if aligned.isna().any():
            raise ValueError('dt_evo.csv 与主数据时间戳不完整对齐')
        self.dt_baseline_raw = aligned.to_numpy(dtype=float)
        split_idx = int(len(self.load) * 0.8)
        self.lr_coef, self.lr_intercept = np.polyfit(
            self.dt_baseline_raw[:split_idx], self.load[:split_idx], 1)
        self.dt_baseline = self.dt_scale(self.dt_baseline_raw)

        # 数字孪生引擎（演示尺度标定）
        cfg = DTConfig()
        self.cfg = cfg
        self.engine = DigitalTwinEngine(cfg)

        # 干预权重及基线沿用已经过审计的缓存，保持申报书、UI 与验收题的模拟口径。
        # 人群年度演化只作用于 dt_evo 预测特征和孪生分解，不二次缩放干预缓存。

    # ---------- 便捷函数 ----------
    def dt_scale(self, raw: np.ndarray) -> np.ndarray:
        """数字孪生原始 MW → 线性标定到真实负荷量级（训练集拟合，同 notebook）"""
        return self.lr_coef * raw + self.lr_intercept


RUNTIME = None


def get_runtime() -> Runtime:
    global RUNTIME
    if RUNTIME is None:
        RUNTIME = Runtime()
    return RUNTIME
